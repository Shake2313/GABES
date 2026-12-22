"""
Cluster A -- Rydberg-EIT electrometry.

The optical core is a compact 85Rb cascade model:
    5S1/2 F=3 -> 5P3/2 F'=4 -> 40D5/2, with a 37 GHz microwave leg
    40D5/2 -> 39F7/2.

Around the LO-dressed steady state, a first-order finite-IF Liouvillian solve
now provides the weak-SIG superheterodyne response.  It is combined with an
explicit RF dipole convention and a balanced-photodetector noise budget to
report conditional absolute field sensitivity.  This is frequency-domain
linear response, not a full time-domain lock-in simulation.  Full Zeeman /
polarization manifolds and spatial microwave standing waves remain out of
scope; the scalar RF angular factor exposes that missing calibration instead
of hiding it.
"""
import dataclasses
import functools
import threading
from collections import OrderedDict

import numpy as np
from scipy.signal import find_peaks, peak_prominences

from .. import affine_doppler, atoms, beam, constants, core, detection, kernels, observables, species
from .. import rydberg_electrometry as electrometry
from .. import rydberg_experiment as rydberg_experiment
from .. import rydberg_opacity as opacity
from ..lineshape import (MIN_SUBDOPPLER_EDGE_CLEARANCE_FWHM,
                         MIN_SUBDOPPLER_SAMPLES_PER_FWHM, level_crossing)
from ..report import derived_table
from ..transit import gaussian_transit_rate_s
from .base import ExtraView, ParamSpec, Scheme, beam_conditions

MHZ = 2 * np.pi * 1e6
PROBE_RABI = 1e-3
BOHR_RADIUS_M = 5.291_772_109_03e-11
# ARC 3.10.2 result for the stretched-state sigma+ matrix element
# 85Rb 40D5/2,mJ=5/2 -> 39F7/2,mJ=7/2.  The actual warm-vapor ensemble can have
# a smaller effective coupling; `rf_angular_factor` is therefore kept explicit.
RF_DIPOLE_STRETCHED_EA0 = 1326.257_243_451_434_3
# 5P3/2 -> 40D5/2 "blue" Rydberg coupling-laser wavelength (Ju et al. Fig. 1a).
# Sets the residual two-photon Doppler ratio (k_probe - k_coupling)/k_probe for
# the counter-propagating geometry the static model assumes.
COUPLING_WAVELENGTH_NM = 481.0

# Ω_P/2π [MHz] at 6 µW / 0.15 mm. Assumed effective GABES reference input:
# Ju Fig. 2(b)'s ~1.6 MHz point occurs at low probe power, not at 6 µW.
# No claim that this default reproduces the full measured power dependence.
PROBE_RABI_REF_MHZ = 2.0
STATIC_ATOMIC_CACHE_SIZE = 64
SUPERHET_ATOMIC_CACHE_SIZE = 32
SWEEP_PROPAGATION_CACHE_SIZE = 160
SUPERHET_CLASS_CHUNK = 16384     # velocity classes per finite-IF batch solve
FINITE_IF_COARSE_STRIDE = 8      # 101 global solves on the nominal 801-point grid
FINITE_IF_ADAPTIVE_SCOPE = "global optical-detuning search + local refinement (coherent Doppler average)"
FINITE_IF_REUSED_SCOPE = "nominal finite-IF sample grid (opacity scenario)"
MIRROR_TIE_RTOL = 1e-5           # mirror slope maxima of a symmetric line are one tie
READOUT_REFINEMENT_RTOL = 0.05
DOPPLER_PARTIAL = "PARTIALLY_AVAILABLE_DOPPLER_UNCONVERGED"
DOPPLER_UNAVAILABLE = "UNAVAILABLE_DOPPLER_UNCONVERGED"
FINITE_IF_SCAN_EDGE = "PROVISIONAL_SCAN_EDGE_LIMITED"


def _finite_scenario_envelope(curves):
    """Finite scenario envelope and sample counts, retaining all-invalid gaps."""
    values = np.asarray(curves, dtype=float)
    finite = np.isfinite(values)
    counts = np.sum(finite, axis=0)
    lower = np.min(np.where(finite, values, np.inf), axis=0)
    upper = np.max(np.where(finite, values, -np.inf), axis=0)
    return (np.where(counts > 0, lower, np.nan),
            np.where(counts > 0, upper, np.nan), counts)


@functools.lru_cache(maxsize=1)
def _probe_line():
    """Invariant 85Rb D2 probe-line constants (species-only), computed once."""
    rb85 = species.RB85
    Je, nu0, gamma_mhz, _, _ = rb85.line("D2")
    gamma_e = gamma_mhz * MHZ
    lam = constants.C_LIGHT / nu0
    k_vec = 2 * np.pi / lam
    dipole = np.sqrt(species.reduced_dipole_sq(gamma_e, lam, rb85.Jg, Je))
    return dict(nu0=nu0, gamma_mhz=gamma_mhz, gamma_e=gamma_e,
                lam=lam, k_vec=k_vec, dipole=dipole)


@functools.lru_cache(maxsize=1)
def _cascade_skeleton():
    """Constant 4-level cascade topology (decay + per-level Doppler ratios).

    Only the dephasing rates vary per call, so the topology is assembled once and
    `_atom` injects dephasing. The 40D / 39F two-photon levels carry the residual
    Doppler ratio (k_probe - k_coupling)/k_probe; the 5P intermediate level keeps
    the full probe-k ratio of 1.
    """
    line = _probe_line()
    gamma_r = 0.02 * MHZ
    kp = line["k_vec"]
    kc = beam.wavevector_from_wavelength_nm(COUPLING_WAVELENGTH_NM)
    ratio = beam.collinear_residual_k_ratio(kp, kc)
    return dict(
        labels=("5S F=3", "5P F'=4", "40D", "39F"),
        decay=((1, 0, line["gamma_e"]), (2, 1, gamma_r), (3, 2, gamma_r)),
        doppler_levels=(1, 2, 3),
        doppler_ratios=((2, ratio), (3, ratio)),
    )


class RydbergEITScheme(Scheme):
    name = "rydberg_eit"
    cluster = "A — Absorption"
    title = "Rydberg-EIT electrometry"
    caption = ("85Rb cascade EIT / microwave Autler-Townes electrometry. "
               "The static optical spectrum follows the 5S-5P-40D ladder; "
               "the 37 GHz RF leg dresses 40D-39F.")
    cache_version = "rydberg-eit-v12-readout-search"
    defaults_version = "rydberg-eit-v7-optical-detunings"
    supports_headless_observables = True
    model_comparison_parameter = "lo_rabi_mhz"
    workspace_inputs = ("probe_power_uw", "coupling_power_mw", "lo_rabi_mhz")
    model_comparison_controls = ("eit_compare", "at_compare", "temperature_compare")
    _sweep_cache_lock = threading.RLock()

    REFERENCE_SENSITIVITY_NV_CM_SQRT_HZ = 12.5
    REFERENCE_PSN_LIMIT_NV_CM_SQRT_HZ = 11.2
    REFERENCE_UNCERTAINTY_NV_CM_SQRT_HZ = 0.8

    _REF = dict(
        probe_power_uw=6.0,
        coupling_power_mw=30.0,
        beam_diameter_mm=0.15,
        cell_mm=50.0,
        temp_c=20.0,
        temperature_model="Linked",
        heater_setpoint_c=20.0,
        effective_temp_c=20.0,
        cold_spot_temp_c=20.0,
        coupling_rabi_mhz=3.0,
        probe_rabi_ref_mhz=PROBE_RABI_REF_MHZ,
        scan_axis="Probe detuning",
        probe_detuning_mhz=0.0,
        coupling_detuning_mhz=0.0,
        lo_rabi_mhz=3.7,
        mw_detuning_mhz=0.0,
        mw_frequency_ghz=37.0,
        if_khz=40.0,
        rydberg_dephasing_mhz=0.10,
        temp_dephasing_mhz_per_c=0.0,
        density_dephasing_mhz_per_1e16_m3=0.0,
        rf_dephasing_mhz=1.00,
        residual_zeeman_mhz=1.50,
        doppler="off",
        rf_transition_dipole_ea0=RF_DIPOLE_STRETCHED_EA0,
        rf_angular_factor=1.0,
        rf_field_convention="RMS",
        detector_quantum_efficiency=0.95,
        detector_path_efficiency=0.50,
        detector_reference_power_ratio=1.0,
        detector_electronic_noise_pa_sqrt_hz=0.0,
        detector_rin_per_sqrt_hz=0.0,
        detector_rin_correlation=1.0,
        measurement_enbw_hz=1.0,
        effective_opacity_participation=0.001,
        effective_opacity_relative_uncertainty=0.5,
        atom_participation_fraction=1.0,
        beam_overlap_efficiency=1.0,
        sam_enabled="Off",
        sam_source_power_dbm=-40.0,
        sam_antenna_gain_dbi=10.0,
        sam_distance_m=0.30,
        sam_cable_loss_db=0.0,
        sam_additional_loss_db=0.0,
        sam_field_correction=1.0,
        sam_source_power_std_db=0.0,
        sam_antenna_gain_std_db=0.0,
        sam_cable_loss_std_db=0.0,
        sam_additional_loss_std_db=0.0,
        sam_distance_std_m=0.0,
        sam_field_correction_std=0.0,
        sam_antenna_max_dimension_m=0.10,
    )

    def atom_conditions(self, params):
        fields = ("cell_mm", "temperature_model", "temp_c", "heater_setpoint_c",
                  "effective_temp_c", "cold_spot_temp_c")
        return dict(fields=tuple(name for name in fields if name not in self.comparison_input_names(params)),
                    fixed={"Atom": "Rb", "Isotope": "85", "Transition line": "D2"})

    def comparison_input_names(self, params):
        return tuple(dict.fromkeys((*self.workspace_inputs, *self.inline_condition_names(params))))

    def comparison_control_names(self, params):
        selector = "eit_compare" if params.get("view", "EIT") == "EIT" else "at_compare"
        return (selector,) + (("temperature_compare",) if params.get(selector) == "Temperature"
                             and params.get("temperature_model") == "Separated" else ())

    def inline_condition_names(self, params):
        from .rydberg_comparison import comparison_key
        return (comparison_key(params),)

    def inactive_controls(self, params):
        # Correlation enters only the cross term of the two-arm RIN variance.
        if params["detector_rin_per_sqrt_hz"] == 0 or params["detector_reference_power_ratio"] == 0:
            return {"detector_rin_correlation"}
        return set()

    def condition_groups(self, params):
        """Keep the two optical powers on one shared beam diameter."""
        at = params["view"] == "AT electrometry"
        participation = params["atom_participation_fraction"] * params["beam_overlap_efficiency"]
        # The optional cell-heating sweep evaluates a dressed RF response even
        # from EIT. Keep its settings accessible without dressing the EIT scan.
        return (
            beam_conditions("Beams", "probe_power_uw", "coupling_power_mw",
                            diameter="beam_diameter_mm",
                            labels={"beam_diameter_mm": "Shared beam diameter (mm)"}),
            dict(title="Scan", fields=("scan_axis", "probe_detuning_mhz", "coupling_detuning_mhz"),
                 summary=("scan_axis",)),
            dict(title="RF" if at else "RF · cell-heating sweep", advanced=not at,
                 fields=("lo_rabi_mhz", "mw_detuning_mhz", "if_khz", "rf_dephasing_mhz"),
                 summary=("lo_rabi_mhz", "mw_detuning_mhz") if at else (),
                 summary_labels={"lo_rabi_mhz": "Ω/2π ", "mw_detuning_mhz": "Δ "}),
            dict(title="Detector" if at else "Detector · cell-heating sweep", advanced=not at,
                 fields=("detector_quantum_efficiency", "detector_path_efficiency",
                         "detector_reference_power_ratio", "detector_electronic_noise_pa_sqrt_hz",
                         "detector_rin_per_sqrt_hz", "detector_rin_correlation", "measurement_enbw_hz"),
                 summary=("measurement_enbw_hz",) if at else (),
                 summary_labels={"measurement_enbw_hz": "ENBW "}),
            dict(title="Atomic response", advanced=True,
                 fields=("doppler", "residual_zeeman_mhz", "rydberg_dephasing_mhz",
                         "temp_dephasing_mhz_per_c", "density_dephasing_mhz_per_1e16_m3")),
            dict(title="Model assumptions", advanced=True,
                 fields=("probe_rabi_ref_mhz", "coupling_rabi_mhz", "effective_opacity_participation",
                         "effective_opacity_relative_uncertainty")),
            dict(title="Effective atom number", advanced=True,
                 fields=("atom_participation_fraction", "beam_overlap_efficiency"),
                 note=f"Participation × overlap = {participation:.4g} for atom counting only."),
            dict(title="RF calibration", advanced=True,
                 fields=("rf_transition_dipole_ea0", "rf_angular_factor", "rf_field_convention",
                         "mw_frequency_ghz", "sam_enabled")),
            dict(title="Standard antenna", advanced=True,
                 fields=("sam_source_power_dbm", "sam_antenna_gain_dbi", "sam_distance_m",
                         "sam_antenna_max_dimension_m", "sam_cable_loss_db", "sam_additional_loss_db",
                         "sam_field_correction")),
            dict(title="Antenna calibration uncertainties", advanced=True,
                 fields=("sam_source_power_std_db", "sam_antenna_gain_std_db", "sam_distance_std_m",
                         "sam_cable_loss_std_db", "sam_additional_loss_std_db",
                         "sam_field_correction_std")),
        )

    def param_schema(self):
        r = self._REF
        return [
            ParamSpec("eit_compare", "Compare", "Comparison", "Probe power",
                      choices=("Probe power", "Coupling power", "Temperature", "Residual width", "Optical detuning"),
                      recompute=False, visible_if={"view": "EIT"}),
            ParamSpec("at_compare", "Compare", "Comparison", "RF Rabi",
                      choices=("RF Rabi", "RF detuning", "Probe power", "Coupling power", "Temperature", "IF frequency"),
                      recompute=False, visible_if={"view": "AT electrometry"}),
            ParamSpec("temperature_compare", "Temperature scan", "Comparison", "Effective vapor temperature",
                      choices=("Effective vapor temperature", "Cold-spot temperature"), recompute=False,
                      visible_if={"temperature_model": "Separated"},
                      help="In Separated mode these are distinct physical temperatures. Heater setpoint stays fixed."),
            ParamSpec("view", "Regime", "Regime", "EIT",
                      choices=("EIT", "AT electrometry"), control="segmented",
                      applies_defaults=True, preserve_conditional_defaults=True,
                      help="EIT: no microwave dressing (Ju et al. Fig. 2a). "
                           "AT: the Rydberg RF leg is dressed."),
            ParamSpec("probe_power_uw", "Probe power", "Cell & beams",
                      r["probe_power_uw"], 0.1, 20.0, 0.1, "µW",
                      help="780 nm probe power. Drives a weak-probe Ω_P via √(P)/d "
                           "(anchored), so raising it power-broadens the EIT line "
                           "(Ju et al. Fig. 2b). Reference 6 µW."),
            ParamSpec("coupling_power_mw", "Coupling power", "Cell & beams",
                      r["coupling_power_mw"], 1.0, 80.0, 0.5, "mW",
                      help="481 nm 5P→40D coupling-beam power. Drives Ω_c via the "
                           "√(P/P_ref) intensity scaling at fixed waist, anchored so "
                           "the reference power reproduces Coupling Rabi."),
            ParamSpec("beam_diameter_mm", "Beam diameter", "Cell & beams",
                      r["beam_diameter_mm"], 0.05, 1.0, 0.01, "mm",
                      help="Model 1/e² intensity diameter. Sets Ω_c, Ω_P ∝ 1/d and the "
                           "Gaussian transit rate. The Gold source leaves the diameter "
                           "convention unspecified."),
            ParamSpec("cell_mm", "Cell length", "Cell & beams", r["cell_mm"],
                      1.0, 100.0, 0.5, "mm", recompute=False),
            ParamSpec(
                "temperature_model", "Temperature definition", "Cell & beams",
                r["temperature_model"], choices=("Linked", "Separated"),
                control="segmented",
                help="Linked uses one temperature for the heater metadata, atomic "
                     "motion, and vapor pressure. Separated exposes heater setpoint, "
                     "effective vapor temperature, and cold-spot temperature as "
                     "different measured/modelled quantities."),
            ParamSpec(
                "temp_c", "Linked cell temperature", "Cell & beams", r["temp_c"],
                15.0, 80.0, 1.0, "°C",
                visible_if={"temperature_model": "Linked"},
                help="Used for both the atomic velocity/dephasing calculation and "
                     "the saturated vapor pressure in Linked mode."),
            ParamSpec(
                "heater_setpoint_c", "Heater setpoint", "Cell & beams",
                r["heater_setpoint_c"], 15.0, 100.0, 0.5, "°C",
                visible_if={"temperature_model": "Separated"},
                help="Controller setting recorded as metadata; it is not assumed to "
                     "be the vapor temperature."),
            ParamSpec(
                "effective_temp_c", "Effective vapor temperature", "Cell & beams",
                r["effective_temp_c"], 15.0, 100.0, 0.5, "°C",
                visible_if={"temperature_model": "Separated"},
                help="Temperature used for thermal velocity, Doppler averaging, "
                     "transit broadening, and the temperature-dephasing term."),
            ParamSpec(
                "cold_spot_temp_c", "Cold-spot temperature", "Cell & beams",
                r["cold_spot_temp_c"], 15.0, 100.0, 0.5, "°C",
                visible_if={"temperature_model": "Separated"},
                help="Coldest reservoir temperature that fixes the sealed-cell vapor "
                     "pressure. Local density is P_cold/(k_B T_effective). It must not "
                     "exceed the effective vapor temperature."),
            ParamSpec("coupling_rabi_mhz", "Coupling Rabi (reference model)", "Fields",
                      r["coupling_rabi_mhz"], 0.1, 20.0, 0.1, "MHz", advanced=True,
                      help="Effective Ω_c/2π at 30 mW and 0.15 mm. The default "
                           "3.0 MHz is an input to the Maxwell model of Ju et al. "
                           "Coupling power and beam diameter scale it as √(P)/d."),
            ParamSpec("probe_rabi_ref_mhz", "Probe Rabi (assumed)", "Fields",
                      r["probe_rabi_ref_mhz"], 0.01, 30.0, 0.01, "MHz", advanced=True,
                      help="Effective Ω_P/2π at 6 µW and 0.15 mm. The default "
                           "2.0 MHz is a GABES model assumption. Probe power and "
                           "beam diameter scale it as √(P)/d."),
            ParamSpec("lo_rabi_mhz", "Microwave Rabi Ω_RF", "Fields",
                      r["lo_rabi_mhz"], 0.0, 20.0, 0.1, "MHz",
                      visible_if={"view": "AT electrometry"},
                      help="Rydberg 40D -> 39F dressing Rabi frequency Ω_RF/2π."),
            ParamSpec("mw_detuning_mhz", "Microwave detuning", "Detunings",
                      r["mw_detuning_mhz"], -20.0, 20.0, 0.1, "MHz"),
            ParamSpec("scan_axis", "Optical scan", "Detunings", r["scan_axis"],
                      choices=("Probe detuning", "Coupling detuning"), control="segmented",
                      help="Selects the scanned laser frequency. The other laser's "
                           "detuning is held fixed. The Gold source does not establish "
                           "which optical frequency was scanned."),
            ParamSpec("probe_detuning_mhz", "Fixed probe detuning", "Detunings",
                      r["probe_detuning_mhz"], -100.0, 100.0, 0.1, "MHz",
                      visible_if={"scan_axis": "Coupling detuning"},
                      help="Δp held fixed during a coupling-frequency scan; ignored "
                           "as a fixed value when the probe itself is scanned."),
            ParamSpec("coupling_detuning_mhz", "Fixed coupling detuning", "Detunings",
                      r["coupling_detuning_mhz"], -100.0, 100.0, 0.1, "MHz",
                      visible_if={"scan_axis": "Probe detuning"},
                      help="Δc held fixed during a probe-frequency scan. The bare "
                           "two-photon resonance is Δp + Δc = 0."),
            ParamSpec("mw_frequency_ghz", "Microwave frequency", "Fields",
                      r["mw_frequency_ghz"], 1.0, 100.0, 0.1, "GHz", recompute=False,
                      advanced=True,
                      help="Frequency recorded for the RF leg. The standard-antenna calibration "
                           "uses it for the far-field check. Microwave detuning controls the atomic response."),
            ParamSpec("rydberg_dephasing_mhz", "Excess dephasing (5S–40D)", "Atomic",
                      r["rydberg_dephasing_mhz"], 0.0, 5.0, 0.01, "MHz", advanced=True,
                      help="Assumed baseline pure-dephasing rate γ/2π for 5S–40D "
                           "coherence, for effects such as laser linewidth. It "
                           "adds to the transit and any temperature or density "
                           "dephasing rates. EIT FWHM is extracted from the spectrum."),
            ParamSpec("temp_dephasing_mhz_per_c", "Temperature dephasing slope", "Atomic",
                      r["temp_dephasing_mhz_per_c"], 0.0, 0.2, 0.001, "MHz/°C",
                      advanced=True,
                      help="Optional phenomenological 5S–40D broadening added above "
                           "the reference temperature. Default 0 preserves the "
                           "Ju et al. reference line shape."),
            ParamSpec(
                "density_dephasing_mhz_per_1e16_m3", "Density dephasing slope",
                "Atomic", r["density_dephasing_mhz_per_1e16_m3"],
                0.0, 2.0, 0.001, "MHz/(10¹⁶ m⁻³)", advanced=True,
                help="Optional phenomenological 5S–40D broadening above the "
                     "20 °C reference density. Temperature and density slopes are "
                     "kept separate; a heating sweep alone may not identify both."),
            ParamSpec("residual_zeeman_mhz", "Residual Zeeman FWHM", "Atomic",
                      r["residual_zeeman_mhz"], 0.0, 3.0, 0.01, "MHz", advanced=True,
                      help="Assumed Gaussian FWHM on the scanned laser's detuning "
                           "axis. This convolution applies to the uncompensated "
                           "EIT curve (Ju et al. Fig. 2a)."),
            ParamSpec("rf_dephasing_mhz", "Excess RF dephasing (40D–39F)", "Atomic",
                      r["rf_dephasing_mhz"], 0.0, 5.0, 0.01, "MHz", advanced=True,
                      help="Assumed pure-dephasing rate γ/2π for the 40D–39F "
                           "coherence on the RF-dressed leg."),
            ParamSpec("if_khz", "IF offset", "Detection & scaling", r["if_khz"],
                      1.0, 500.0, 1.0, "kHz", advanced=True, recompute=False,
                      help="LO–SIG beat frequency used by the finite-IF linear-response "
                           "solve. It is not a full time-domain lock-in model."),
            ParamSpec(
                "rf_transition_dipole_ea0", "RF transition dipole", "Detection & scaling",
                r["rf_transition_dipole_ea0"], 1.0, 5000.0, 1.0, "e a₀",
                advanced=True, recompute=False,
                help="40D5/2→39F7/2 matrix element. Default is the ARC 3.10.2 "
                     "stretched-state σ+ value (1326.257 e a0), not an unresolved "
                     "warm-vapor Zeeman average."),
            ParamSpec(
                "rf_angular_factor", "RF angular/polarization factor",
                "Detection & scaling", r["rf_angular_factor"],
                0.01, 1.0, 0.01, "×", advanced=True, recompute=False,
                help="Explicit scalar multiplier for the selected m-state and RF "
                     "polarization. Unity uses the stretched-state dipole; this does "
                     "not replace a full Zeeman/polarization solve."),
            ParamSpec(
                "rf_field_convention", "RF field amplitude", "Detection & scaling",
                r["rf_field_convention"], choices=("RMS", "Peak"),
                advanced=True, recompute=False,
                help="AT splitting is a peak Rabi amplitude. GABES applies the "
                     "sqrt(2) conversion explicitly when reporting an RMS field."),
            ParamSpec(
                "detector_quantum_efficiency", "Detector quantum efficiency",
                "Detection & scaling", r["detector_quantum_efficiency"],
                0.01, 1.0, 0.01, "", advanced=True, recompute=False),
            ParamSpec(
                "detector_path_efficiency", "Signal optical path efficiency",
                "Detection & scaling", r["detector_path_efficiency"],
                0.01, 1.0, 0.01, "×", advanced=True, recompute=False,
                help="Probe fraction delivered to the signal photodiode, including "
                     "the balanced-readout split and post-cell loss. Default 0.5 "
                     "represents an ideal 50:50 split."),
            ParamSpec(
                "detector_reference_power_ratio", "Reference/signal DC power",
                "Detection & scaling", r["detector_reference_power_ratio"],
                0.0, 5.0, 0.05, "×", advanced=True, recompute=False,
                help="Reference/signal power ratio at the bare two-photon resonance. "
                     "Reference power and the DC balance weight are fixed across the scan."),
            ParamSpec(
                "detector_electronic_noise_pa_sqrt_hz", "Electronics current ASD",
                "Detection & scaling", r["detector_electronic_noise_pa_sqrt_hz"],
                0.0, 100.0, 0.1, "pA/√Hz", advanced=True, recompute=False),
            ParamSpec(
                "detector_rin_per_sqrt_hz", "Optical RIN ASD",
                "Detection & scaling", r["detector_rin_per_sqrt_hz"],
                0.0, 1.0e-3, 1.0e-6, "1/√Hz", advanced=True, recompute=False),
            ParamSpec(
                "detector_rin_correlation", "Signal/reference RIN correlation",
                "Detection & scaling", r["detector_rin_correlation"],
                -1.0, 1.0, 0.01, "", advanced=True, recompute=False),
            ParamSpec(
                "measurement_enbw_hz", "Equivalent noise bandwidth",
                "Detection & scaling", r["measurement_enbw_hz"],
                0.01, 1.0e4, 0.01, "Hz", advanced=True, recompute=False,
                help="Used only to convert the field ASD to an RMS noise floor; "
                     "the displayed sensitivity remains per sqrt(Hz)."),
            ParamSpec(
                "effective_opacity_participation", "Effective opacity participation (assumed)",
                "Detection & scaling", r["effective_opacity_participation"],
                0.0, 1.0, 0.0001, "×", advanced=True, recompute=False,
                format="%.4f",
                help="Uncalibrated optical-response multiplier. The default "
                     "0.001 comes from the legacy compact model. Atom-number "
                     "participation is set independently."),
            ParamSpec(
                "effective_opacity_relative_uncertainty", "Opacity scenario half-width",
                "Detection & scaling", r["effective_opacity_relative_uncertainty"],
                0.0, 1.0, 0.05, "relative", advanced=True, recompute=False,
                help="Assumed lower/nominal/upper opacity scenarios in the power "
                     "and temperature panels. This is not a measured standard "
                     "uncertainty or a confidence interval."),
            ParamSpec(
                "atom_participation_fraction", "Participating atom fraction",
                "Detection & scaling", r["atom_participation_fraction"],
                0.0, 1.0, 0.01, "×", advanced=True, recompute=False,
                help="Explicit isotope/velocity/Zeeman participation factor used "
                     "only for the reported effective atom number."),
            ParamSpec(
                "beam_overlap_efficiency", "Beam-overlap efficiency",
                "Detection & scaling", r["beam_overlap_efficiency"],
                0.0, 1.0, 0.01, "×", advanced=True, recompute=False,
                help="One-sided geometry factor used only for effective atom number; "
                     "the current lumped OBE already assumes perfect optical overlap."),
            ParamSpec(
                "sam_enabled", "Standard-antenna calibration", "RF source calibration",
                r["sam_enabled"], choices=("Off", "On"), control="segmented",
                recompute=False, advanced=True,
                help="Convert source power to a far-field RF amplitude with an "
                     "explicit uncertainty budget. This does not model horn near fields."),
            ParamSpec(
                "sam_source_power_dbm", "Source power", "RF source calibration",
                r["sam_source_power_dbm"], -120.0, 30.0, 0.1, "dBm",
                recompute=False, advanced=True, visible_if={"sam_enabled": "On"}),
            ParamSpec(
                "sam_antenna_gain_dbi", "Antenna gain", "RF source calibration",
                r["sam_antenna_gain_dbi"], -20.0, 50.0, 0.1, "dBi",
                recompute=False, advanced=True, visible_if={"sam_enabled": "On"}),
            ParamSpec(
                "sam_distance_m", "Antenna distance", "RF source calibration",
                r["sam_distance_m"], 0.001, 20.0, 0.001, "m",
                recompute=False, advanced=True, visible_if={"sam_enabled": "On"}),
            ParamSpec(
                "sam_cable_loss_db", "Cable loss", "RF source calibration",
                r["sam_cable_loss_db"], 0.0, 100.0, 0.1, "dB",
                recompute=False, advanced=True, visible_if={"sam_enabled": "On"}),
            ParamSpec(
                "sam_additional_loss_db", "Additional loss", "RF source calibration",
                r["sam_additional_loss_db"], 0.0, 100.0, 0.1, "dB",
                recompute=False, advanced=True, visible_if={"sam_enabled": "On"}),
            ParamSpec(
                "sam_field_correction", "Field correction", "RF source calibration",
                r["sam_field_correction"], 0.001, 10.0, 0.001, "×",
                recompute=False, advanced=True, visible_if={"sam_enabled": "On"}),
            ParamSpec(
                "sam_source_power_std_db", "Source-power standard uncertainty",
                "RF source calibration", r["sam_source_power_std_db"],
                0.0, 20.0, 0.01, "dB", recompute=False, advanced=True,
                visible_if={"sam_enabled": "On"}),
            ParamSpec(
                "sam_antenna_gain_std_db", "Gain standard uncertainty",
                "RF source calibration", r["sam_antenna_gain_std_db"],
                0.0, 20.0, 0.01, "dB", recompute=False, advanced=True,
                visible_if={"sam_enabled": "On"}),
            ParamSpec(
                "sam_cable_loss_std_db", "Cable-loss standard uncertainty",
                "RF source calibration", r["sam_cable_loss_std_db"],
                0.0, 20.0, 0.01, "dB", recompute=False, advanced=True,
                visible_if={"sam_enabled": "On"}),
            ParamSpec(
                "sam_additional_loss_std_db", "Additional-loss standard uncertainty",
                "RF source calibration", r["sam_additional_loss_std_db"],
                0.0, 20.0, 0.01, "dB", recompute=False, advanced=True,
                visible_if={"sam_enabled": "On"}),
            ParamSpec(
                "sam_distance_std_m", "Distance standard uncertainty",
                "RF source calibration", r["sam_distance_std_m"],
                0.0, 5.0, 0.001, "m", recompute=False, advanced=True,
                visible_if={"sam_enabled": "On"}),
            ParamSpec(
                "sam_field_correction_std", "Field-correction standard uncertainty",
                "RF source calibration", r["sam_field_correction_std"],
                0.0, 5.0, 0.001, "×", recompute=False, advanced=True,
                visible_if={"sam_enabled": "On"}),
            ParamSpec(
                "sam_antenna_max_dimension_m", "Antenna maximum dimension",
                "RF source calibration", r["sam_antenna_max_dimension_m"],
                0.001, 5.0, 0.001, "m", recompute=False, advanced=True,
                visible_if={"sam_enabled": "On"},
                help="Used with the microwave frequency to report r/(2D²/lambda)."),
            ParamSpec("doppler", "Doppler treatment", "Numerics", r["doppler"],
                      choices=("off", "on"), advanced=True,
                      help="off: a single velocity-class approximation. on: exact "
                           "Maxwell average with the counter-propagating optical "
                           "wave vectors. Neither mode is independently calibrated "
                           "to the Gold experiment by selecting this control."),
        ]

    def _defaults(self, view):
        vals = dict(self._REF)
        vals["view"] = view
        if view == "EIT":
            vals["lo_rabi_mhz"] = 0.0
        return vals

    def map_quantities(self, params, varied_key):
        from .rydberg_comparison import map_quantities
        return map_quantities(self, params, varied_key)

    def map_plane(self, params, *, varied_key, observable, x, y, current_raw=None):
        from .rydberg_comparison import map_plane
        return map_plane(self, params, varied_key=varied_key, observable=observable,
                         x=x, y=y, current_raw=current_raw)

    def model_comparison(self, params, *, resolve_raw, current_raw=None, current_view=None):
        from .rydberg_comparison import spectral_comparison

        return spectral_comparison(self, params, resolve_raw=resolve_raw,
                                   current_raw=current_raw, current_view=current_view)

    def recommended_defaults(self, params):
        return {
            "EIT": self._defaults("EIT"),
            "AT electrometry": self._defaults("AT electrometry"),
        }

    def _atom(self, ground_deph, rf_deph):
        """Cascade with completely positive nested diagonal dephasing.

        The optical-Rydberg projector gives gamma_02=ground_deph and the
        additional RF projector gives gamma_23=rf_deph. Consequently the
        0--3 coherence has their sum; independent pairwise damping would not
        in general generate a completely positive map.
        """
        sk = _cascade_skeleton()
        ground_deph, rf_deph = float(ground_deph), float(rf_deph)
        if not all(np.isfinite(rate) and rate >= 0 for rate in (ground_deph, rf_deph)):
            raise ValueError("Dephasing rates must be finite and nonnegative")
        optical = np.sqrt(2.0 * ground_deph) * np.diag([0., 0., 1., 1.])
        rf = np.sqrt(2.0 * rf_deph) * np.diag([0., 0., 0., 1.])
        return atoms.AtomModel(
            name="rydberg_eit_85rb",
            n_levels=4,
            labels=sk["labels"],
            ground=(0,),
            excited=(1, 2, 3),
            decay=sk["decay"],
            dephasing=(),
            collapse_ops=(optical, rf),
            doppler_levels=sk["doppler_levels"],
            doppler_ratios=sk["doppler_ratios"],
        )

    def _coupling_rabi(self, params):
        """Effective coupling Rabi Ω_c/2π [MHz] from the 481 nm beam power and
        waist, FWM-style (fwm.py `_fields_from_params`): Ω ∝ E ∝ √(intensity) =
        √(P / area), area ∝ d². Anchored to the reference operating point, so at
        (P_ref, d_ref) it reproduces the effective Coupling Rabi anchor exactly."""
        oc_ref = float(params.get("coupling_rabi_mhz", self._REF["coupling_rabi_mhz"]))
        p = float(params.get("coupling_power_mw", self._REF["coupling_power_mw"]))
        d = float(params.get("beam_diameter_mm", self._REF["beam_diameter_mm"]))
        p_ref = self._REF["coupling_power_mw"]
        d_ref = self._REF["beam_diameter_mm"]
        return beam.anchored_rabi_mhz(
            oc_ref, p, p_ref, diameter=d, ref_diameter=d_ref)

    def _probe_rabi(self, params):
        """Weak-probe drive Ω_P/2π [MHz] from probe power & waist, anchored at the
        reference like the coupling: Ω_P ∝ √(P)/d. Finite Ω_P makes the OBE
        saturate, so raising probe power broadens the EIT line (Ju et al. Fig 2b)."""
        p = float(params.get("probe_power_uw", self._REF["probe_power_uw"]))
        d = float(params.get("beam_diameter_mm", self._REF["beam_diameter_mm"]))
        p_ref = self._REF["probe_power_uw"]
        d_ref = self._REF["beam_diameter_mm"]
        return beam.anchored_rabi_mhz(
            float(params.get("probe_rabi_ref_mhz", self._REF["probe_rabi_ref_mhz"])),
            p, p_ref, diameter=d, ref_diameter=d_ref)

    @classmethod
    def _scan_axis(cls, params):
        axis = str(params.get("scan_axis", cls._REF["scan_axis"]))
        if axis not in ("Probe detuning", "Coupling detuning"):
            raise ValueError("scan_axis must select Probe detuning or Coupling detuning")
        return axis

    @classmethod
    def _optical_detunings_at_scan(cls, params, scan_rad_s):
        """Physical (Delta_p, Delta_c) in rad/s for one optical scan coordinate."""
        dp = float(params.get("probe_detuning_mhz", cls._REF["probe_detuning_mhz"])) * MHZ
        dc = float(params.get("coupling_detuning_mhz", cls._REF["coupling_detuning_mhz"])) * MHZ
        if cls._scan_axis(params) == "Probe detuning":
            dp = float(scan_rad_s)
        else:
            dc = float(scan_rad_s)
        if not np.isfinite(dp) or not np.isfinite(dc):
            raise ValueError("Optical detunings must be finite")
        return dp, dc

    @classmethod
    def _resonance_scan_mhz(cls, params):
        fixed_key = ("coupling_detuning_mhz" if cls._scan_axis(params) == "Probe detuning"
                     else "probe_detuning_mhz")
        center = -float(params.get(fixed_key, cls._REF[fixed_key]))
        if not np.isfinite(center):
            raise ValueError("Fixed optical detuning must be finite")
        return center

    @classmethod
    def _feature_scan_reference_mhz(cls, params):
        """Optical scan coordinate of the simultaneously resonant velocity class."""
        bare = cls._resonance_scan_mhz(params)
        if params.get("doppler", cls._REF["doppler"]) != "on" or bare == 0.0:
            return bare
        kp = _probe_line()["k_vec"]
        kc = beam.wavevector_from_wavelength_nm(COUPLING_WAVELENGTH_NM)
        # Counter-propagating beams give Δp = kp v and Δc = −kc v at that class.
        ratio = kp / kc if cls._scan_axis(params) == "Probe detuning" else kc / kp
        return bare * ratio

    @classmethod
    def _scan_label(cls, params):
        return cls._scan_axis(params) + " [MHz]"

    def _temperature_state(self, params):
        """Return heater/effective/cold-spot temperatures without conflating them.

        The legacy/landing configuration remains ``Linked`` so existing callers
        that only pass ``temp_c`` reproduce the old density and linewidth.  The
        separated path is the one intended for heated-cell analysis.
        """
        mode = str(params.get(
            "temperature_model", self._REF["temperature_model"]))
        if mode == "Separated":
            return rydberg_experiment.resolve_cell_temperature(
                float(params.get(
                    "heater_setpoint_c", self._REF["heater_setpoint_c"])),
                effective_vapor_temp_c=float(params.get(
                    "effective_temp_c", self._REF["effective_temp_c"])),
                cold_spot_temp_c=float(params.get(
                    "cold_spot_temp_c", self._REF["cold_spot_temp_c"])),
            )
        linked = float(params.get("temp_c", self._REF["temp_c"]))
        return rydberg_experiment.resolve_cell_temperature(
            linked, effective_vapor_temp_c=linked, cold_spot_temp_c=linked)

    @staticmethod
    def _local_density_from_temperature_state(state):
        """Sealed-cell density at the illuminated effective temperature.

        The cold spot fixes the saturated pressure, so at the beam the ideal gas
        has n = n_cold*T_cold/T_effective (vapor_cell.cold_spot_limited_density).
        Linked mode reduces to the saturated density.
        """
        return state.beam_path_density_m3()

    def _transit_rate_mhz(self, params):
        """Gaussian transit contribution to 5S–40D dephasing, γₜ/(2π) in MHz."""
        temperature_k = self._temperature_state(params).effective_vapor_temp_c + 273.15
        diameter_mm = float(params.get("beam_diameter_mm", self._REF["beam_diameter_mm"]))
        return gaussian_transit_rate_s(diameter_mm * 5e-4, temperature_k, constants.MASS_85RB) / MHZ

    def _scan_chi(self, atom, h_of, scan, probe, vapor, *, fallback_rows=None):
        """χ̄(scan) for one dephasing configuration: the v = 0 class when `vapor` is
        None, else the exact Maxwell average for vapor = (T, mass, k_vec). The probe
        detuning lives in H. Shared by the compensated / uncompensated solves and the
        Fig. 2(b) probe-power sweep."""
        affine = affine_doppler.AffineScan(atom, h_of, (1, 0), probe)
        if vapor is None:
            return affine.stationary(scan)
        return affine.maxwell_mean(scan, *vapor, fallback_rows=fallback_rows)

    @staticmethod
    def _inhomogeneous(chi, scan, fwhm_mhz):
        """Gaussian inhomogeneous broadening of χ̄ over the probe detuning axis:
        a spread of resonance shifts (residual Zeeman) of FWHM `fwhm_mhz` averages
        χ(Δ − δ) over a Gaussian δ-distribution. Returns χ̄ unchanged for ~0 FWHM."""
        if fwhm_mhz <= 1e-6:
            return chi
        dscan = (scan[1] - scan[0]) / MHZ          # MHz per sample (uniform grid)
        sigma = fwhm_mhz / (2 * np.sqrt(2 * np.log(2)))
        half = int(np.ceil(4 * sigma / dscan))
        offs = np.arange(-half, half + 1) * dscan
        g = np.exp(-0.5 * (offs / sigma) ** 2)
        g /= g.sum()
        return np.convolve(chi, g, mode="same")

    def _scan(self, params):
        view = params.get("view", "AT electrometry")
        lo = float(params.get("lo_rabi_mhz", self._REF["lo_rabi_mhz"]))
        # Size the window off the EFFECTIVE Ω_c (the same power/waist-scaled value
        # that enters h_of), not the raw anchor — otherwise raising coupling power
        # or shrinking the beam widens the real feature past a pinned window and
        # the spectrum (and its slope/linewidth metrics) get clipped.
        oc = self._coupling_rabi(params)
        if view == "AT electrometry" and lo > 0:
            half = max(10.0, 3.0 * max(lo, oc))
        else:
            half = max(8.0, 3.0 * oc)
        center = self._resonance_scan_mhz(params)
        scan = np.linspace(-half, half, 801) + center
        displacement = self._feature_scan_reference_mhz(params) - center
        if displacement:
            # Keep the original samples and add enough room for a full window
            # about the Doppler-selected branch. Groups of eight keep the
            # endpoints on the nested coarse finite-IF grid.
            step = half / 400.0
            count = 8 * int(np.ceil(abs(displacement) / (8 * step)))
            extension = step * np.arange(1, count + 1)
            if displacement > 0:
                scan = np.concatenate((scan, scan[-1] + extension))
            else:
                scan = np.concatenate((scan[0] - extension[::-1], scan))
        return scan * MHZ

    @staticmethod
    def _array_key(array):
        return array.dtype, array.shape, array.tobytes()

    @staticmethod
    def _cache_array(array):
        # An immutable backing store also prevents setflags(write=True).
        return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)

    def _cached_sweep_value(self, cache_name, capacity, key, build):
        # NumPy preview and precision can round differently. Only the caller's
        # preview cache may retain the former, even for identical optical inputs.
        if kernels.numpy_only_active():
            return build()
        with self._sweep_cache_lock:
            cache = getattr(self, cache_name, None)
            if cache is None:
                cache = OrderedDict()
                setattr(self, cache_name, cache)
            if key in cache:
                cache.move_to_end(key)
                return cache[key]
        result = build()
        with self._sweep_cache_lock:
            result = cache.setdefault(key, result)
            cache.move_to_end(key)
            if len(cache) > capacity:
                cache.popitem(last=False)
        return result

    def _atomic_scan_key(self, fields, params, scan, ground_dephasing,
                         rf_dephasing, vapor):
        # Only the other laser is fixed. Store actual inputs to the solve,
        # independent of UI visibility and without rounding the grid or controls.
        return (self._scan_axis(params), self._resonance_scan_mhz(params),
                float(params.get("mw_detuning_mhz", 0.0)),
                fields["probe_rabi_mhz"], fields["coupling_rabi_mhz"],
                fields["lo_rabi_mhz"], ground_dephasing, rf_dephasing, vapor,
                self._array_key(scan))

    def preview_profile(self, params):
        from ..preview import Profile, transmission
        return Profile(transmission("rydberg_spectrum", unit="MHz", label=self._scan_label(params)),
                       numpy_only=True)

    def compute(self, params):
        return self._solve(params)

    def _solve(self, params, scan=None):
        """Native solve; an explicit optical `scan` [rad/s] replaces the default grid.

        Every scan point is solved independently (stationary class or the
        guarded per-row Maxwell mean). A supplied grid bypasses the sweep cache
        and has no residual-width convolution, which is defined on the uniform
        native grid only (chi_bar_uncomp is None).
        """
        line = _probe_line()
        k_vec = line["k_vec"]
        dipole = line["dipole"]
        nu0 = line["nu0"]
        temperature_state = self._temperature_state(params)
        effective_temp_c = temperature_state.effective_vapor_temp_c
        cold_spot_temp_c = temperature_state.cold_spot_temp_c
        T = effective_temp_c + 273.15
        N = self._local_density_from_temperature_state(temperature_state)

        # Homogeneous 5S-40D dephasing sums the assumed excess terms and transit.
        # The uncompensated curve applies the residual Zeeman convolution separately.
        intrinsic_base = float(params.get(
            "rydberg_dephasing_mhz", self._REF["rydberg_dephasing_mhz"]))
        temp_slope = float(params.get(
            "temp_dephasing_mhz_per_c", self._REF["temp_dephasing_mhz_per_c"]))
        density_slope = float(params.get(
            "density_dephasing_mhz_per_1e16_m3",
            self._REF["density_dephasing_mhz_per_1e16_m3"]))
        temp_extra = max(effective_temp_c - self._REF["temp_c"], 0.0) * max(
            temp_slope, 0.0)
        reference_density = species.number_density(
            species.RB85, self._REF["temp_c"] + 273.15)
        density_extra = max(N - reference_density, 0.0) / 1.0e16 * max(
            density_slope, 0.0)
        intrinsic = intrinsic_base + temp_extra + density_extra
        transit = self._transit_rate_mhz(params)
        zeeman = float(params.get(
            "residual_zeeman_mhz", self._REF["residual_zeeman_mhz"]))
        rf_deph = float(params.get(
            "rf_dephasing_mhz", self._REF["rf_dephasing_mhz"])) * MHZ
        gd = (intrinsic + transit) * MHZ

        probe = self._probe_rabi(params) * MHZ
        Oc = self._coupling_rabi(params) * MHZ
        Olo = float(params.get("lo_rabi_mhz", self._REF["lo_rabi_mhz"])) * MHZ
        if params.get("view", "EIT") == "EIT":
            Olo = 0.0
        h_fields = dict(probe_rabi_mhz=probe / MHZ, coupling_rabi_mhz=Oc / MHZ,
                        lo_rabi_mhz=Olo / MHZ)

        def h_of(s):
            return self._hamiltonian_at_scan_detuning(h_fields, params, s)

        supplied = scan is not None
        if not supplied:
            scan = self._scan(params)
        # Doppler off (default): single static class (kv = 0) — the suppressed-
        # residual, transit-limited regime. Doppler on: Maxwell-average the
        # residual two-photon shift carried by atom.S_v (per-level k ratios).
        vapor = (T, constants.MASS_85RB, k_vec) if params.get("doppler", "off") == "on" else None

        # Approximate uncompensated Zeeman shifts by a Gaussian convolution of
        # the compensated susceptibility along the scan axis.
        key = (probe, self._atomic_scan_key(h_fields, params, scan, gd, rf_deph, vapor))

        def solve():
            fallback_rows = []
            chi = self._scan_chi(self._atom(gd, rf_deph), h_of, scan, probe, vapor,
                                 fallback_rows=fallback_rows)
            return self._cache_array(chi), fallback_rows

        if supplied:
            chi, fallback_rows = solve()
            chi, chi_uncomp = chi.copy(), None
        else:
            # Raw callers can modify their own arrays without poisoning later sweeps.
            cached_chi, fallback_rows = self._cached_sweep_value(
                "_static_atomic_cache", STATIC_ATOMIC_CACHE_SIZE, key, solve)
            chi = cached_chi.copy()
            chi_uncomp = self._inhomogeneous(chi, scan, zeeman)

        return dict(
            scan=scan,
            scan_axis=self._scan_axis(params),
            scan_axis_label=self._scan_label(params),
            fixed_probe_detuning_mhz=float(params.get("probe_detuning_mhz", self._REF["probe_detuning_mhz"])),
            fixed_coupling_detuning_mhz=float(params.get("coupling_detuning_mhz", self._REF["coupling_detuning_mhz"])),
            two_photon_resonance_scan_mhz=self._resonance_scan_mhz(params),
            scan_axis_source="model control; Gold scanned-laser identity not established",
            dephasing_model="correlated_phase_lindblad",
            chi_bar=chi,
            chi_bar_uncomp=chi_uncomp,
            **({"doppler_fallback_rows": [row.copy() for row in fallback_rows]}
               if fallback_rows else {}),
            N=N,
            T=T,
            heater_setpoint_c=temperature_state.heater_setpoint_c,
            effective_temp_c=effective_temp_c,
            cold_spot_temp_c=cold_spot_temp_c,
            temperature_model=str(params.get(
                "temperature_model", self._REF["temperature_model"])),
            temperature_effective_source=temperature_state.effective_source,
            temperature_cold_spot_source=temperature_state.cold_spot_source,
            L=float(params.get("cell_mm", self._REF["cell_mm"])) * 1e-3,
            ls=0.001,
            # Compatibility alias only; live propagation uses the named factor.
            ls_status="deprecated legacy nominal combined opacity alias",
            atomic_line_strength=1.0,
            k_vec=k_vec,
            omega0=2 * np.pi * nu0,
            dipole=dipole,
            gamma_mhz=line["gamma_mhz"],
            coupling_rabi_mhz=Oc / MHZ,
            probe_rabi_mhz=probe / MHZ,
            probe_rabi_ref_mhz=float(params.get("probe_rabi_ref_mhz", self._REF["probe_rabi_ref_mhz"])),
            lo_rabi_mhz=Olo / MHZ,
            rydberg_dephasing_mhz=intrinsic_base,
            temperature_dephasing_mhz=temp_extra,
            density_dephasing_mhz=density_extra,
            reference_density_m3=reference_density,
            transit_mhz=transit,
            residual_zeeman_mhz=zeeman,
            rf_dephasing_mhz=rf_deph / MHZ,
            mw_frequency_ghz=float(params.get(
                "mw_frequency_ghz", self._REF["mw_frequency_ghz"])),
            probe_power_uw=float(params.get("probe_power_uw", self._REF["probe_power_uw"])),
            beam_diameter_mm=float(params.get(
                "beam_diameter_mm", self._REF["beam_diameter_mm"])),
        )

    @staticmethod
    def _parabolic_offset(y, index):
        """Peak location relative to its center sample, in sample intervals."""
        if not 0 < index < y.size - 1:
            return 0.0
        left, center, right = map(float, y[index - 1:index + 2])
        curvature = left - 2 * center + right
        if not np.isfinite(curvature) or curvature >= 0.0:
            return 0.0
        return float(np.clip(0.5 * (left - right) / curvature, -0.5, 0.5))

    @classmethod
    def _transparency_peaks(cls, x, y, window_mhz, center_mhz):
        indices = np.flatnonzero(
            (y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:])
            & (np.abs(x[1:-1] - center_mhz) <= window_mhz)) + 1
        prominences = peak_prominences(y, indices)[0]
        peaks = []
        for index, contrast in zip(indices, prominences):
            offset = cls._parabolic_offset(y, index)
            position = float(x[index] + offset * (x[index + 1] - x[index]))
            height = float(y[index] - 0.25 * offset * (y[index - 1] - y[index + 1]))
            peaks.append((position, height, cls._feature_support(x, y, index, contrast)))
        return peaks

    @classmethod
    def _transparency_maxima(cls, x, y, window_mhz, center_mhz=0.0):
        return [(pos, height) for pos, height, _ in
                cls._transparency_peaks(x, y, window_mhz, center_mhz)]

    @staticmethod
    def _feature_support(x, y, index, contrast):
        """Half-height support and numerical resolution on the sampled grid."""
        result = dict(
            status="unresolved", contrast=float(contrast), fwhm_mhz=None,
            left_half_height_mhz=None, right_half_height_mhz=None,
            samples_per_fwhm=None, scan_edge_distance_mhz=None,
        )
        if not np.isfinite(contrast) or contrast <= 0.0:
            return result
        half = y[index] - 0.5 * contrast
        left, _ = level_crossing(x, y, index, -1, half)
        right, _ = level_crossing(x, y, index, +1, half)
        result["left_half_height_mhz"] = left if np.isfinite(left) else None
        result["right_half_height_mhz"] = right if np.isfinite(right) else None
        if not np.isfinite(left) or not np.isfinite(right):
            result["status"] = "scan-edge-limited"
            result["scan_edge_distance_mhz"] = 0.0
            return result
        fwhm = right - left
        intervals = fwhm / float(np.max(np.diff(x)))
        edge = min(left - x[0], x[-1] - right)
        result.update(fwhm_mhz=fwhm, samples_per_fwhm=intervals,
                      scan_edge_distance_mhz=edge)
        if edge < MIN_SUBDOPPLER_EDGE_CLEARANCE_FWHM * fwhm:
            result["status"] = "scan-edge-limited"
        elif intervals < MIN_SUBDOPPLER_SAMPLES_PER_FWHM:
            result["status"] = "resolution-limited"
        else:
            result["status"] = "resolved"
        return result

    @staticmethod
    def _refinement_status(estimates, scales):
        if any(not np.isfinite(value) for value in estimates):
            return "not-assessed", None
        movement = max(
            abs(right - left) / max(abs(scale), np.finfo(float).tiny)
            for left, right, scale in zip(estimates, estimates[1:], scales))
        return ("converged" if movement <= READOUT_REFINEMENT_RTOL
                else "not-converged"), float(movement)

    @classmethod
    def _finite_if_validity(cls, axis, total_asd):
        support = dict(status="provisional-sparse-sampling", contrast=None,
                       fwhm_mhz=None, left_half_height_mhz=None,
                       right_half_height_mhz=None, samples_per_fwhm=None,
                       scan_edge_distance_mhz=None, numerical_convergence="not-assessed",
                       refinement_max_relative_change=None,
                       refinement_sample_counts=None)
        best = int(np.argmin(total_asd))
        if axis.size < 9 or not np.allclose(np.diff(axis), axis[1] - axis[0]):
            return support, 0.0
        response = np.divide(1.0, total_asd, out=np.zeros_like(total_asd),
                             where=np.isfinite(total_asd) & (total_asd > 0))
        support.update(cls._feature_support(axis, response, best, response[best]))
        if not 0 < best < axis.size - 1:
            support["status"] = "scan-edge-limited"
            return support, 0.0

        # Constrain all refinements to the same physical basin so tied mirror
        # optima cannot masquerade as a failure to converge.
        region = 2.0 * (support["fwhm_mhz"] or (axis[1] - axis[0]) * 4)
        origin = axis[best]
        detunings, minima = [], []
        counts = []
        offset = 0.0
        for stride in (4, 2, 1):
            grid, asd = axis[::stride], total_asd[::stride]
            eligible = (np.abs(grid - origin) <= region) & np.isfinite(asd)
            if not eligible.any():
                return support, 0.0
            index = int(np.argmin(np.where(eligible, asd, np.inf)))
            offset = cls._parabolic_offset(-asd, index)
            detunings.append(float(grid[index] + offset * (grid[1] - grid[0])))
            minima.append(float(cls._interpolate_sample(asd, index, offset)))
            counts.append(grid.size)
        width = support["fwhm_mhz"] or 0.0
        if width:
            value_result = cls._refinement_status(minima, minima[1:])
            position_result = cls._refinement_status(detunings, (width, width))
            movement = max(value_result[1], position_result[1])
            convergence = ("converged" if movement <= READOUT_REFINEMENT_RTOL
                           else "not-converged")
            support.update(numerical_convergence=convergence,
                           refinement_max_relative_change=movement,
                           refinement_sample_counts=counts)
            if support["status"] == "resolved" and convergence != "converged":
                support["status"] = convergence
        return support, offset

    @staticmethod
    def _finite_if_coarse_indices(axis):
        indices = np.arange(0, axis.size, FINITE_IF_COARSE_STRIDE)
        return indices if indices[-1] == axis.size - 1 else np.r_[indices, axis.size - 1]

    @staticmethod
    def _finite_if_refinement_indices(indices, total_asd):
        # Padding considers a descending edge and find_peaks merges flat minima.
        minima = find_peaks(np.r_[-np.inf, -total_asd, -np.inf])[0] - 1
        brackets = [np.arange(indices[max(0, i - 1)],
                              indices[min(indices.size - 1, i + 1)] + 1)
                    for i in minima]
        if not brackets:
            return np.empty(0, dtype=int)
        return np.setdiff1d(np.concatenate(brackets), indices)

    @classmethod
    def _adaptive_finite_if_validity(cls, x, indices, total_asd):
        axis = x[indices]
        best = int(np.argmin(total_asd))
        response = np.divide(1.0, total_asd, out=np.zeros_like(total_asd),
                             where=np.isfinite(total_asd) & (total_asd > 0))
        support = cls._feature_support(axis, response, best, response[best])
        support.update(numerical_convergence="not-assessed",
                       refinement_max_relative_change=None, refinement_sample_counts=None)
        if best in (0, indices.size - 1):
            support.update(status="scan-edge-limited", scan_edge_distance_mhz=0.0)
            return support
        width = support["fwhm_mhz"]
        if width is None or support["status"] != "resolved":
            return support

        # Global samples establish half-height support. Compare the resolved
        # local bracket to its every-second sample inside the same optimum basin.
        if (indices[best] - indices[best - 1] != 1
                or indices[best + 1] - indices[best] != 1):
            support.update(status="provisional-sparse-sampling")
            return support
        neighborhood = np.flatnonzero(np.abs(indices - indices[best]) <= FINITE_IF_COARSE_STRIDE)
        brackets = np.split(neighborhood, np.flatnonzero(np.diff(indices[neighborhood]) > 1) + 1)
        local = next(bracket for bracket in brackets if bracket[0] <= best <= bracket[-1])
        half_step = local[(indices[local] % 2 == 0) & np.isfinite(total_asd[local])]
        if half_step.size < 3:
            support.update(status="provisional-sparse-sampling")
            return support
        coarse_best = int(half_step[np.argmin(total_asd[half_step])])
        movement = max(abs(axis[coarse_best] - axis[best]) / width,
                       abs(total_asd[coarse_best] / total_asd[best] - 1.0))
        convergence = "converged" if movement <= READOUT_REFINEMENT_RTOL else "not-converged"
        support.update(numerical_convergence=convergence,
                       refinement_max_relative_change=float(movement),
                       refinement_sample_counts=[half_step.size, local.size])
        if convergence != "converged":
            support["status"] = convergence
        return support

    @staticmethod
    def _interpolate_sample(values, index, offset):
        if offset == 0.0:
            return values[index]
        left, middle, right = values[index - 1:index + 2]
        return middle + 0.5 * offset * (
            right - left + offset * (left - 2.0 * middle + right))

    @staticmethod
    def _opacity_scale(raw, params):
        """Apply the atomic strength and effective participation exactly once."""
        return (float(raw.get("atomic_line_strength", 1.0))
                * opacity.opacity_spec(params)["value"])

    def _transmission(self, chi, raw, params):
        """(x [MHz], Beer-Lambert transmission, χ_phys) for one coherence array."""
        x = raw["scan"] / MHZ
        alpha, xphys = observables.absorption_coefficient(
            chi, raw["k_vec"], raw["N"], dipole=raw["dipole"],
            line_strength=self._opacity_scale(raw, params))
        # Cell length only scales αL here (recompute=False navigate-only knob), so
        # read it from the live params, not the cached raw, or a cell-length change
        # would not update the transmission.
        L = float(params.get("cell_mm", self._REF["cell_mm"])) * 1e-3
        return x, observables.transmission(alpha, L), xphys

    def _cached_sweep_transmission(self, chi, raw, params):
        key = (self._array_key(chi), self._array_key(raw["scan"]),
               raw["k_vec"], raw["N"], raw["dipole"],
               self._opacity_scale(raw, params),
               float(params.get("cell_mm", self._REF["cell_mm"])))

        def propagate():
            return tuple(self._cache_array(array)
                         for array in self._transmission(chi, raw, params))

        return self._cached_sweep_value("_sweep_propagation_cache",
                                        SWEEP_PROPAGATION_CACHE_SIZE, key, propagate)

    def _rf_coupling(self, params):
        """Explicit 40D--39F field/Rabi calibration used by AT and SIG paths."""
        dipole_ea0 = float(params.get(
            "rf_transition_dipole_ea0", self._REF["rf_transition_dipole_ea0"]))
        angular_factor = float(params.get(
            "rf_angular_factor", self._REF["rf_angular_factor"]))
        convention = str(params.get(
            "rf_field_convention", self._REF["rf_field_convention"])).lower()
        return electrometry.RFDipoleCoupling(
            dipole_ea0 * constants.ELEMENTARY_CHARGE * BOHR_RADIUS_M,
            angular_factor=angular_factor,
            field_amplitude_convention=convention,
        )

    def _rf_dipole_provenance(self, params):
        dipole = float(params.get("rf_transition_dipole_ea0", RF_DIPOLE_STRETCHED_EA0))
        return dict(
            matrix_element_ea0=dipole,
            source=("ARC 3.10.2 getDipoleMatrixElement" if dipole == RF_DIPOLE_STRETCHED_EA0
                    else "user input"),
            isotope="85Rb",
            lower_state=dict(n=40, l=2, j=2.5, mj=2.5),
            upper_state=dict(n=39, l=3, j=3.5, mj=3.5),
            spherical_polarization_q=1,
            angular_factor=float(params.get("rf_angular_factor", self._REF["rf_angular_factor"])),
            field_amplitude_convention=str(params.get(
                "rf_field_convention", self._REF["rf_field_convention"])),
        )

    def _sam_calibration(self, params):
        """Optional standard-antenna field and first-order uncertainty budget."""
        if str(params.get("sam_enabled", self._REF["sam_enabled"])) != "On":
            return None
        convention = str(params.get(
            "rf_field_convention", self._REF["rf_field_convention"])).lower()
        return rydberg_experiment.sam_field_calibration(
            float(params.get(
                "sam_source_power_dbm", self._REF["sam_source_power_dbm"])),
            float(params.get(
                "sam_antenna_gain_dbi", self._REF["sam_antenna_gain_dbi"])),
            float(params.get("sam_distance_m", self._REF["sam_distance_m"])),
            cable_loss_db=float(params.get(
                "sam_cable_loss_db", self._REF["sam_cable_loss_db"])),
            additional_loss_db=float(params.get(
                "sam_additional_loss_db", self._REF["sam_additional_loss_db"])),
            field_correction=float(params.get(
                "sam_field_correction", self._REF["sam_field_correction"])),
            source_power_std_db=float(params.get(
                "sam_source_power_std_db", self._REF["sam_source_power_std_db"])),
            antenna_gain_std_db=float(params.get(
                "sam_antenna_gain_std_db", self._REF["sam_antenna_gain_std_db"])),
            cable_loss_std_db=float(params.get(
                "sam_cable_loss_std_db", self._REF["sam_cable_loss_std_db"])),
            additional_loss_std_db=float(params.get(
                "sam_additional_loss_std_db",
                self._REF["sam_additional_loss_std_db"])),
            distance_std_m=float(params.get(
                "sam_distance_std_m", self._REF["sam_distance_std_m"])),
            field_correction_std=float(params.get(
                "sam_field_correction_std", self._REF["sam_field_correction_std"])),
            amplitude_convention=convention,
            frequency_hz=float(params.get(
                "mw_frequency_ghz", self._REF["mw_frequency_ghz"])) * 1.0e9,
            antenna_max_dimension_m=float(params.get(
                "sam_antenna_max_dimension_m",
                self._REF["sam_antenna_max_dimension_m"])),
        )

    def _effective_atom_number(self, raw, params):
        """Gaussian probe/coupling overlap estimate for the illuminated atoms."""
        radius_m = float(raw["beam_diameter_mm"]) * 0.5e-3
        return rydberg_experiment.effective_atom_number(
            raw["N"],
            length_m=float(params.get("cell_mm", self._REF["cell_mm"])) * 1e-3,
            probe_radius_m=radius_m,
            coupling_radius_m=radius_m,
            participation_fraction=float(params.get(
                "atom_participation_fraction",
                self._REF["atom_participation_fraction"])),
            overlap_efficiency=float(params.get(
                "beam_overlap_efficiency",
                self._REF["beam_overlap_efficiency"])),
        )

    @staticmethod
    def _absorption_quadrature_operator():
        """Hermitian O with Tr(O rho) = Im(rho_10) for the probe coherence."""
        operator = np.zeros((4, 4), dtype=complex)
        operator[0, 1] = -0.5j
        operator[1, 0] = +0.5j
        return operator

    @classmethod
    def _hamiltonian_at_scan_detuning(cls, raw, params, detuning_rad_s):
        """One shared optical/RF Hamiltonian for stationary and finite-IF paths."""
        dp, dc = cls._optical_detunings_at_scan(params, detuning_rad_s)
        H = np.zeros((4, 4), dtype=complex)
        H[1, 1] = -dp
        H[2, 2] = -(dp + dc)
        H[3, 3] = -(dp + dc) - float(params.get(
            "mw_detuning_mhz", 0.0)) * MHZ
        H[0, 1] = H[1, 0] = raw["probe_rabi_mhz"] * MHZ / 2.0
        H[1, 2] = H[2, 1] = raw["coupling_rabi_mhz"] * MHZ / 2.0
        H[2, 3] = H[3, 2] = raw["lo_rabi_mhz"] * MHZ / 2.0
        return H

    @classmethod
    def _hamiltonian_at_probe_detuning(cls, raw, params, detuning_rad_s):
        """Compatibility alias: argument follows the selected optical scan axis."""
        return cls._hamiltonian_at_scan_detuning(raw, params, detuning_rad_s)

    def _finite_if_liouvillians(self, atom, raw, params, scan):
        """Build the exact affine detuning dependence in one broadcast."""
        reference = self._hamiltonian_at_scan_detuning(raw, params, 0.0)
        probe_scan = self._scan_axis(params) == "Probe detuning"
        fixed_key = "coupling_detuning_mhz" if probe_scan else "probe_detuning_mhz"
        fixed = float(params.get(fixed_key, self._REF[fixed_key])) * MHZ
        two_photon = scan + fixed if probe_scan else fixed + scan
        microwave = float(params.get("mw_detuning_mhz", 0.0)) * MHZ
        energies = np.column_stack((np.zeros_like(scan),
                                    -scan if probe_scan else np.full_like(scan, -fixed),
                                    -two_photon, -two_photon - microwave))
        # Preserve the subtraction order in core.comm_super. Subtracting
        # affine Liouvillian coefficients directly loses exact cancellation
        # when both levels share the scan shift and the microwave is detuned.
        for i in range(4):
            reference[i, i] = 0.0
        coherent = np.broadcast_to(core.comm_super(reference), (scan.size, 16, 16)).copy()
        diagonal = np.arange(16)
        coherent[:, diagonal, diagonal] = (
            -1j * (energies[:, :, None] - energies[:, None, :])).reshape(-1, 16)
        return coherent + atom.lindblad

    @staticmethod
    def _finite_if_dephasing(raw):
        # Keep the finite-IF sum in its existing floating-point order.
        ground = (raw["rydberg_dephasing_mhz"] + raw["temperature_dephasing_mhz"]
                  + raw["density_dephasing_mhz"] + raw["transit_mhz"]) * MHZ
        return ground, raw["rf_dephasing_mhz"] * MHZ

    @staticmethod
    def _velocity_averaged_if_phasor(base, atom, kv, weights, omega_if, operator):
        """Coherently average the complex finite-IF observable on one velocity grid."""
        class_phasors = np.empty(kv.size, dtype=complex)
        for first in range(0, kv.size, SUPERHET_CLASS_CHUNK):
            part = slice(first, first + SUPERHET_CLASS_CHUNK)
            liouvillian = (base[None, :, :]
                           + kv[part, None, None] * atom.S_v[None, :, :])
            class_phasors[part] = electrometry.weak_signal_response_from_liouvillian(
                liouvillian, 4, omega_if, signal_transition=(2, 3)
            ).real_observable_phasor_per_angular_rabi(operator)
        return electrometry.coherent_weighted_average(class_phasors, weights)

    def _superheterodyne_atomic_phasors(
            self, raw, params, x, transmission, static_indices=None):
        """Finite-IF atomic response before RF and detector calibration."""
        atom = self._atom(*self._finite_if_dephasing(raw))
        omega_if = max(float(params.get(
            "if_khz", self._REF["if_khz"])), 1.0e-12) * 1.0e3 * 2.0 * np.pi
        operator = self._absorption_quadrature_operator()

        if params.get("doppler", self._REF["doppler"]) == "on":
            if static_indices is None:
                static_indices = self._finite_if_coarse_indices(x)
            indices = np.asarray(static_indices, dtype=int)
            affine = affine_doppler.AffineScan(
                atom, lambda s: self._hamiltonian_at_scan_detuning(raw, params, s),
                (1, 0), raw["probe_rabi_mhz"] * MHZ)

            def coherent_phasor(slot, velocity, weights):
                index = indices[slot]
                kv = raw["k_vec"] * velocity
                H = self._hamiltonian_at_scan_detuning(
                    raw, params, raw["scan"][index])
                base = core.build_liouvillian(H, atom)
                return self._velocity_averaged_if_phasor(
                    base, atom, kv, weights, omega_if, operator)

            fallback_rows = []
            absorption_phasors = affine.quadrature_mean(
                raw["scan"][indices], raw["T"], constants.MASS_85RB, raw["k_vec"],
                coherent_phasor, fallback_rows=fallback_rows)
            optimization_scope = "sampled optical-detuning grid (coherent Doppler average)"
            if fallback_rows:
                # Store scan indices rather than positions in the sampled subset.
                rows = tuple(dict(row, row=int(indices[row["row"]])) for row in fallback_rows)
                return indices, absorption_phasors, optimization_scope, rows
        else:
            indices = np.arange(raw["scan"].size, dtype=int)
            liouvillian = self._finite_if_liouvillians(
                atom, raw, params, raw["scan"])
            response = electrometry.weak_signal_response_from_liouvillian(
                liouvillian, 4, omega_if, signal_transition=(2, 3))
            absorption_phasors = (
                response.real_observable_phasor_per_angular_rabi(operator))
            optimization_scope = "full optical-detuning scan"
        return indices, absorption_phasors, optimization_scope

    @staticmethod
    def _mirror_maxima(values):
        """Indices of the largest `values`, ascending. A symmetric line has two mirror
        maxima that only rounding separates; keeping both stops rounding from picking
        a side of the line."""
        top = int(np.nanargmax(values))
        if values[top] <= 0.0:
            return np.array([top])
        return np.flatnonzero(values >= (1.0 - MIRROR_TIE_RTOL) * values[top])

    @classmethod
    def _static_slope_indices(cls, x, transmission):
        """Steepest static slope points, for reproducing historical IF comparisons."""
        return cls._mirror_maxima(np.abs(np.gradient(transmission, x)))

    def _cached_superheterodyne_atomic_phasors(
            self, raw, params, x, transmission, *, static_indices=None):
        doppler_on = params.get("doppler", self._REF["doppler"]) == "on"
        # Coarse samples do not depend on detector or propagation settings. A
        # local solve also reuses phasors when its exact optical points agree.
        if doppler_on and static_indices is None:
            static_indices = self._finite_if_coarse_indices(x)
        vapor = (raw["T"], constants.MASS_85RB, raw["k_vec"]) if doppler_on else None
        ground_dephasing, rf_dephasing = self._finite_if_dephasing(raw)
        key = (self._atomic_scan_key(raw, params, raw["scan"], ground_dephasing,
                                     rf_dephasing, vapor),
               None if static_indices is None else tuple(static_indices),
               float(params.get("if_khz", self._REF["if_khz"])))

        def solve():
            indices, phasors, scope, *diagnostics = self._superheterodyne_atomic_phasors(
                raw, params, x, transmission, static_indices=static_indices)
            return self._cache_array(indices), self._cache_array(phasors), scope, *diagnostics

        response = self._cached_sweep_value("_superhet_atomic_cache",
                                            SUPERHET_ATOMIC_CACHE_SIZE, key, solve)
        if len(response) > 3:
            # The caller can export or edit diagnostics without mutating the cache.
            return (*response[:3], tuple(row.copy() for row in response[3]))
        return response

    def _superheterodyne_readout(
            self, raw, params, x, transmission, atomic_response=None, *, fallback_rows=None):
        """Optimize the detector ASD on the solved finite-IF optical grid."""
        if raw["lo_rabi_mhz"] <= 0.0 or self._opacity_scale(raw, params) == 0.0:
            return None

        if atomic_response is not None:
            return self._scaled_superheterodyne_readout(
                raw, params, x, transmission, atomic_response, fallback_rows=fallback_rows,
                response_reused=True)

        coarse = self._cached_superheterodyne_atomic_phasors(raw, params, x, transmission)
        result = self._scaled_superheterodyne_readout(
            raw, params, x, transmission, coarse, fallback_rows=fallback_rows)
        if (result is None or params.get("doppler", self._REF["doppler"]) != "on"
                or coarse[0].size < 9):
            return result

        extra_indices = self._finite_if_refinement_indices(
            coarse[0], result["total_field_asd_v_m_per_sqrt_hz"])
        response = (coarse[0], coarse[1], FINITE_IF_ADAPTIVE_SCOPE, *coarse[3:])
        if extra_indices.size:
            extra = self._cached_superheterodyne_atomic_phasors(
                raw, params, x, transmission, static_indices=extra_indices)
            indices = np.r_[coarse[0], extra[0]]
            order = np.argsort(indices)
            phasors = np.r_[coarse[1], extra[1]]
            rows = (coarse[3] if len(coarse) > 3 else ()) + (extra[3] if len(extra) > 3 else ())
            response = (self._cache_array(indices[order]), self._cache_array(phasors[order]),
                        FINITE_IF_ADAPTIVE_SCOPE)
            if rows:
                response += (tuple(sorted(rows, key=lambda row: row["row"])),)
            if fallback_rows is not None and len(extra) > 3:
                fallback_rows.extend(row.copy() for row in extra[3])
        return self._scaled_superheterodyne_readout(raw, params, x, transmission, response)

    def _scaled_superheterodyne_readout(
            self, raw, params, x, transmission, atomic_response, *,
            fallback_rows=None, response_reused=False, balance_transmission=None):
        """Apply optical propagation, RF conversion and detector noise at sampled points."""
        indices, absorption_phasors, optimization_scope = atomic_response[:3]
        adaptive = optimization_scope == FINITE_IF_ADAPTIVE_SCOPE
        if len(atomic_response) > 3:
            rows = atomic_response[3]
            if fallback_rows is not None:
                fallback_rows.extend(row.copy() for row in rows)
            # A missing candidate prevents selecting the optimum over the sampled set.
            if any(row["status"] == "unresolved" for row in rows):
                return None
        if response_reused and str(params.get("doppler", self._REF["doppler"])) == "on":
            optimization_scope = FINITE_IF_REUSED_SCOPE

        # chi_bar = rho_10 / Omega_probe.  Linearizing
        # T=exp[-k Im(chi_phys)L] gives the complex transmission phasor below.
        chi_scale = observables.chi_phys(
            1.0, raw["N"], dipole=raw["dipole"],
            line_strength=self._opacity_scale(raw, params))
        cell_length_m = float(params.get(
            "cell_mm", self._REF["cell_mm"])) * 1.0e-3
        transmission_phasor_per_rabi = (
            -cell_length_m
            * transmission[indices]
            * raw["k_vec"]
            * chi_scale
            * absorption_phasors
            / (raw["probe_rabi_mhz"] * MHZ)
        )
        wavelength_m = 2.0 * np.pi * constants.C_LIGHT / raw["omega0"]
        quantum_efficiency = float(params.get(
            "detector_quantum_efficiency",
            self._REF["detector_quantum_efficiency"]))
        detector_responsivity = electrometry.photodiode_responsivity_a_per_w(
            quantum_efficiency, wavelength_m)
        path_efficiency = float(params.get(
            "detector_path_efficiency",
            self._REF["detector_path_efficiency"]))
        incident_power_w = raw["probe_power_uw"] * 1.0e-6
        current_scale = detector_responsivity * incident_power_w * path_efficiency
        rf_coupling = self._rf_coupling(params)
        reference_ratio = float(params.get(
            "detector_reference_power_ratio",
            self._REF["detector_reference_power_ratio"]))
        reference_weight = 1.0 / reference_ratio if reference_ratio > 0.0 else 0.0
        balance_detuning = self._resonance_scan_mhz(params)
        if balance_transmission is None:
            balance_transmission = float(np.interp(balance_detuning, x, transmission))
        reference_channel = (
            electrometry.PhotodiodeChannel(
                incident_power_w * path_efficiency * balance_transmission * reference_ratio,
                detector_responsivity) if reference_ratio > 0.0 else None)
        detector_inputs = dict(
            reference=reference_channel, reference_weight=reference_weight,
            electronic_noise_current_asd_a_per_sqrt_hz=float(params.get(
                "detector_electronic_noise_pa_sqrt_hz",
                self._REF["detector_electronic_noise_pa_sqrt_hz"])) * 1.0e-12,
            relative_intensity_noise_per_sqrt_hz=float(params.get(
                "detector_rin_per_sqrt_hz", self._REF["detector_rin_per_sqrt_hz"])),
            rin_correlation=float(params.get(
                "detector_rin_correlation", self._REF["detector_rin_correlation"])),
        )

        def at_detector(transmitted_fraction, current_phasor):
            signal_power = incident_power_w * path_efficiency * transmitted_fraction
            detector = electrometry.BalancedDetector(
                signal=electrometry.PhotodiodeChannel(signal_power, detector_responsivity),
                **detector_inputs)
            noise = electrometry.balanced_detector_noise(detector)
            return signal_power, noise, electrometry.electrometry_sensitivity(
                noise, float(abs(current_phasor)))
        current_phasors = electrometry.current_responsivity_from_atomic_phasor(
            transmission_phasor_per_rabi, current_scale, rf_coupling)
        # Match scalar complex abs so refinement diagnostics also retain precision.
        responsivity = np.hypot(current_phasors.real, current_phasors.imag)
        valid = np.isfinite(responsivity) & (responsivity > 0.0)
        if not valid.any():
            return None
        current = (incident_power_w * path_efficiency * transmission[indices][valid]
                   * detector_responsivity)
        reference_current = reference_channel.photocurrent_a if reference_channel is not None else 0.0
        shot, _, technical, total = detection.balanced_current_noise_asd(
            current, reference_current, reference_weight,
            detector_inputs["relative_intensity_noise_per_sqrt_hz"],
            detector_inputs["rin_correlation"], detector_inputs["electronic_noise_current_asd_a_per_sqrt_hz"])
        psn_field_asd = np.full(indices.size, np.inf, dtype=float)
        technical_field_asd = np.full(indices.size, np.inf, dtype=float)
        total_field_asd = np.full(indices.size, np.inf, dtype=float)
        psn_field_asd[valid] = shot / responsivity[valid]
        technical_field_asd[valid] = technical / responsivity[valid]
        total_field_asd[valid] = total / responsivity[valid]
        local_best = int(np.argmin(total_field_asd))
        best_index = int(indices[local_best])
        if not valid[local_best]:
            return None
        current_phasor = current_phasors[local_best]
        response_axis = x[indices]
        if adaptive:
            validity = self._adaptive_finite_if_validity(x, indices, total_field_asd)
            offset = 0.0  # the adaptive optimum is an actual computed response
        else:
            validity, offset = self._finite_if_validity(response_axis, total_field_asd)
        optimum_detuning = float(self._interpolate_sample(response_axis, local_best, offset))
        optimum_transmission = float(self._interpolate_sample(
            transmission[indices], local_best, offset))
        if offset:
            optimum_transmission = max(0.0, optimum_transmission)
            current_phasor = self._interpolate_sample(current_phasors, local_best, offset)
        signal_power_w, noise, sensitivity = at_detector(optimum_transmission, current_phasor)
        enbw_hz = float(params.get(
            "measurement_enbw_hz", self._REF["measurement_enbw_hz"]))
        optimum_dp, optimum_dc = self._optical_detunings_at_scan(
            params, optimum_detuning * MHZ)
        return dict(
            response_detuning_mhz=x[indices],
            current_phasors_a_per_v_m=current_phasors,
            psn_field_asd_v_m_per_sqrt_hz=psn_field_asd,
            technical_field_asd_v_m_per_sqrt_hz=technical_field_asd,
            scan_axis=self._scan_axis(params),
            transmission_phasor_per_angular_rabi=transmission_phasor_per_rabi,
            optimum_index=best_index,
            optimum_detuning_mhz=optimum_detuning,
            optimum_scan_detuning_mhz=optimum_detuning,
            optimum_probe_detuning_mhz=optimum_dp / MHZ,
            optimum_coupling_detuning_mhz=optimum_dc / MHZ,
            optimum_two_photon_detuning_mhz=(optimum_dp + optimum_dc) / MHZ,
            optimum_transmission=optimum_transmission,
            reference_balance_detuning_mhz=balance_detuning if reference_channel is not None else None,
            reference_balance_weight=reference_weight,
            validity=validity,
            optimum_interpolated=bool(offset != 0.0),
            evaluated_samples=int(indices.size),
            static_grid_samples=int(x.size),
            response_phase_deg=float(np.angle(current_phasor, deg=True)),
            current_responsivity_a_per_v_m=float(abs(current_phasor)),
            detector_responsivity_a_per_w=float(detector_responsivity),
            signal_detector_power_w=float(signal_power_w),
            reference_detector_power_w=(
                0.0 if reference_channel is None
                else float(reference_channel.optical_power_w)),
            noise=noise,
            sensitivity=sensitivity,
            total_field_asd_v_m_per_sqrt_hz=total_field_asd,
            rms_field_noise_v_m=float(electrometry.asd_to_rms(
                sensitivity.total_field_asd_v_m_per_sqrt_hz, enbw_hz)),
            enbw_hz=enbw_hz,
            rf_coupling=rf_coupling,
            optimization_scope=optimization_scope,
            atomic_response=atomic_response,
        )

    @classmethod
    def _eit_validity(cls, x, transmission, center_mhz):
        reference_in_scan = x[0] < center_mhz < x[-1]
        window_mhz = 5.0
        peaks = np.flatnonzero(
            (transmission[1:-1] > transmission[:-2])
            & (transmission[1:-1] >= transmission[2:])
            & (np.abs(x[1:-1] - center_mhz) <= window_mhz)) + 1
        if not reference_in_scan or not peaks.size:
            feature = cls._feature_support(x, transmission, 0, 0.0)
            if not reference_in_scan:
                feature["status"] = "scan-edge-limited"
            return dict(feature, search_reference_mhz=center_mhz,
                        peak_mhz=None, peak_transmission=None)

        index = int(peaks[np.argmin(np.abs(x[peaks] - center_mhz))])
        offset = cls._parabolic_offset(transmission, index)
        peak_mhz = float(x[index] + offset * (x[index + 1] - x[index]))
        floor = np.min(transmission[np.abs(x - peak_mhz) <= window_mhz])
        # In a detuned single-class scan a tilted background can leave only one
        # crossing. The same absolute half-height criterion rejects that case.
        feature = cls._feature_support(x, transmission, index, transmission[index] - floor)
        return dict(feature, search_reference_mhz=center_mhz, peak_mhz=peak_mhz,
                    peak_transmission=float(cls._interpolate_sample(transmission, index, offset)))

    @classmethod
    def _eit_features(cls, x, T_trans, center_mhz=0.0):
        """Compatibility FWHM and contrast for the probe-power and heating sweeps."""
        if not np.all(np.isfinite(T_trans)):
            return float("nan"), float("nan")
        feature = cls._eit_validity(x, T_trans, center_mhz)
        width = feature["fwhm_mhz"]
        return (float("nan") if width is None else width, feature["contrast"])

    def _static_readout_validity(self, x, transmission, center, window=None):
        """Compare nested grids over the same measured scan extent."""
        if not np.all(np.isfinite(transmission)):
            return dict(status="unavailable-nonfinite-scan", numerical_convergence="unresolved",
                        fwhm_mhz=None, peaks=[], measured_peaks=[], peak_mhz=None,
                        peak_transmission=None,
                        search_reference_mhz=center if window is None else None)

        def features(stride):
            offset = int(np.argmin(np.abs(x - center))) % stride
            # Preserve the original endpoints so the half-height gate is checked
            # against the same physical scan span on every refinement.
            grid = np.unique(np.r_[0, np.arange(offset, x.size, stride), x.size - 1])
            if window is None:
                feature = self._eit_validity(x[grid], transmission[grid], center)
                return feature, feature["fwhm_mhz"], grid.size
            peaks = self._transparency_peaks(x[grid], transmission[grid], window, center)
            chosen = sorted(sorted(peaks, key=lambda peak: peak[1])[-2:], key=lambda peak: peak[0])
            if len(chosen) < 2:
                return dict(status="unresolved", peaks=[], measured_peaks=peaks), None, grid.size
            support = [peak[2] for peak in chosen]
            statuses = [feature["status"] for feature in support]
            status = next((item for item in ("scan-edge-limited", "resolution-limited",
                                             "unresolved") if item in statuses), "resolved")
            detail = dict(status=status, measured_peaks=peaks,
                          peaks=[dict(position_mhz=peak[0], transmission=peak[1], **peak[2])
                                 for peak in chosen])
            return detail, chosen[1][0] - chosen[0][0], grid.size

        samples = [features(stride) for stride in (4, 2, 1)]
        detail = samples[-1][0]
        values = [value if value is not None else np.nan for _, value, _ in samples]
        convergence, movement = self._refinement_status(values, values[1:])
        detail.update(numerical_convergence=convergence,
                      refinement_max_relative_change=movement,
                      refinement_sample_counts=[count for _, _, count in samples])
        if detail["status"] == "resolved" and convergence != "converged":
            detail["status"] = convergence
        return detail

    # The cascade model propagates collinear counter-propagating probe and
    # coupling beams (see _cascade_skeleton), so the geometry is known here.
    AT_BEAM_GEOMETRY = "counterpropagating"

    def _at_field_inference(self, params, coupling, split_mhz, rf_detuning_mhz,
                            peak_status):
        """Shared AT field inference with the scan axis and regime recorded."""
        axis = "probe" if self._scan_axis(params) == "Probe detuning" else "coupling"
        return electrometry.at_split_field_estimate(
            coupling, split_mhz, rf_detuning_mhz=rf_detuning_mhz,
            scan_axis=axis,
            doppler=params.get("doppler", self._REF["doppler"]) == "on",
            geometry=self.AT_BEAM_GEOMETRY, peak_status=peak_status,
            probe_wavelength_m=self._at_probe_wavelength_m(),
            coupling_wavelength_m=COUPLING_WAVELENGTH_NM * 1e-9)

    @staticmethod
    def _at_probe_wavelength_m():
        return float(_probe_line()["lam"])

    def _temperature_sweep_lo(self, params):
        """Requested and applied LO Rabi values of the cell-heating sweep.

        The sweep's EIT spectra run without LO.  Its AT/finite-IF companion
        needs a resolvable doublet, so it uses at least the reference LO; the
        result reports both values instead of showing the requested one.
        """
        requested = float(params.get("lo_rabi_mhz", self._REF["lo_rabi_mhz"]))
        reference = float(self._REF["lo_rabi_mhz"])
        effective = max(requested, reference)
        return dict(
            requested_mhz=requested, at_effective_mhz=effective,
            at_reference_mhz=reference, eit_mhz=0.0,
            at_raised_to_reference=effective != requested,
            note=("AT/finite-IF companion LO raised to the "
                  f"{reference:g} MHz reference" if effective != requested
                  else "AT/finite-IF companion uses the requested LO"))

    def _readout(self, raw, params, atomic_response=None, *, sweep=False):
        """Cheap transmission/dispersion arrays + scalar metrics, with no
        matplotlib — the headless path tests and scans reuse without paying the
        figure-build cost. `observables` wraps this and draws the figure."""
        propagate = self._cached_sweep_transmission if sweep else self._transmission
        x, T_trans, xphys = propagate(raw["chi_bar"], raw, params)
        center_mhz = float(raw.get("two_photon_resonance_scan_mhz", self._resonance_scan_mhz(params)))
        ic = int(np.argmin(np.abs(x - center_mhz)))
        eit_validity = None
        if raw["lo_rabi_mhz"] <= 0:
            feature_center = self._feature_scan_reference_mhz(params)
            eit_validity = self._static_readout_validity(x, T_trans, feature_center)
        width = (eit_validity["fwhm_mhz"]
                 if eit_validity is not None and eit_validity["status"] == "resolved" else None)
        width = float("nan") if width is None else width
        static_rows = raw.get("doppler_fallback_rows", ())
        static_unresolved = any(row["status"] == "unresolved" for row in static_rows)
        finite_if_rows = []
        slope = (np.nanmax(np.abs(np.gradient(T_trans, x)))
                 if np.ptp(T_trans) > 0.0 else 0.0)
        if static_unresolved:
            slope = float("nan")
        if_delta = max(float(params.get("if_khz", self._REF["if_khz"])) / 1000.0,
                       1e-9)
        if_valid = (x >= x[0] + if_delta) & (x <= x[-1] - if_delta)
        if if_valid.any() and not static_unresolved:
            t_hi = np.interp(x[if_valid] + if_delta, x, T_trans)
            t_lo = np.interp(x[if_valid] - if_delta, x, T_trans)
            if_readout = (t_hi - t_lo) / (2.0 * if_delta)
            finite_response = np.isfinite(if_readout)
            if finite_response.any():
                i_if = int(self._mirror_maxima(np.where(
                    finite_response, np.abs(if_readout), -np.inf))[0])
                if_disc = float(abs(if_readout[i_if]))
                if_detuning = (float(x[if_valid][i_if]) if if_disc > 0.0
                               else float("nan"))
            else:
                if_disc = float("nan")
                if_detuning = float("nan")
        else:
            if_disc = float("nan")
            if_detuning = float("nan")

        metrics = []
        at_resolved = None
        at_split_mhz = None
        at_field_v_m = None
        at_split_field_estimate_v_m = None
        at_peak_positions_mhz = []
        at_validity = None
        at_field_inference = None
        superhet = None
        sam = self._sam_calibration(params)
        if raw["lo_rabi_mhz"] > 0:
            dmw = abs(float(params.get("mw_detuning_mhz", self._REF["mw_detuning_mhz"])))
            rf_coupling = self._rf_coupling(params)
            at_field_v_m = rf_coupling.field_from_cyclic_rabi_hz(
                raw["lo_rabi_mhz"] * 1.0e6)
            convention = str(params.get(
                "rf_field_convention", self._REF["rf_field_convention"]))
            metrics.append(dict(
                label="RF field from fitted Ω_RF",
                value=f"{at_field_v_m * 1.0e3:.3f} mV/m {convention}",
                help="Absolute field converted from the RF Rabi parameter used in "
                     "the full optical-spectrum model. For experimental data, fit "
                     "Ω_RF to the spectrum before using this value."))
            window = max(8.0, 2.0 * raw["lo_rabi_mhz"] + dmw)
            at_validity = self._static_readout_validity(x, T_trans, center_mhz, window)
            peaks = at_validity.pop("measured_peaks")
            at_resolved = at_validity["status"] == "resolved"
            if at_validity["peaks"]:
                xs = [peak["position_mhz"] for peak in at_validity["peaks"]]
                at_peak_positions_mhz = list(xs)
                at_split_mhz = xs[1] - xs[0]
                metrics.append(dict(label="RF AT splitting", value=f"{at_split_mhz:.2f} MHz",
                                    help="Separation of the two tallest dressed peaks."))
                at_field_inference = self._at_field_inference(
                    params, rf_coupling, at_split_mhz, dmw, at_validity["status"])
                at_split_field_estimate_v_m = at_field_inference.field_v_m
                metrics.append(dict(
                    label="AT split field estimate",
                    value=(
                        f"{at_split_field_estimate_v_m * 1.0e3:.3f} mV/m {convention}"
                        if at_split_field_estimate_v_m is not None else "—"),
                    help="Ideal two-level sqrt(split²-detuning²) estimate. Optical "
                         "line pulling and multilevel effects are not corrected; the "
                         "full-spectrum fitted Ω_RF field is preferred."
                         + (f" Not inferred: {at_field_inference.reason}"
                            if at_field_inference.reason else "")))
            if peaks:
                # Height-weighted centre of the transparency peaks: the symmetric
                # doublet sits near the bare two-photon resonance; a detuned microwave pulls it toward the stronger
                # dressed state, so the shift is readable even when one peak fades.
                wsum = sum(h for _, h, _ in peaks)
                center = sum(px * h for px, h, _ in peaks) / wsum - center_mhz
                metrics.append(dict(label="AT center shift", value=f"{center:+.2f} MHz",
                                    help="Height-weighted centre of the dressed "
                                         "transparency peaks relative to the bare "
                                         "two-photon resonance. Optical line pulling "
                                         "and RF detuning can both shift it."))
            if not at_resolved:
                metrics.append(dict(
                    label="AT status",
                    value=("doublet unresolved" if at_validity["status"] == "unresolved"
                           else at_validity["status"]), kind="status",
                    help="A splitting needs two separated peaks with sampled half-height "
                         "edges and a converged estimate."))
        else:
            width_valid = np.isfinite(width) and width > 0
            metrics.append(dict(
                label="EIT linewidth",
                value=(f"{width:.2f} MHz" if width_valid else "—"),
                help=("FWHM of the sampled transparency peak near the resonance branch."
                      if width_valid else
                      "Withheld when the peak or its half-height support is unresolved.")))
            if eit_validity["status"] != "resolved":
                metrics.append(dict(
                    label="EIT status",
                    value=("window unresolved" if eit_validity["status"] == "unresolved"
                           else eit_validity["status"]), kind="status",
                    attach_to="EIT linewidth", evidence="eit_window_validity",
                    help="The EIT window must pass numerical width, scan-edge and "
                         "refinement checks before the linewidth becomes a headline value."))
        metrics.extend([
            dict(label="Max spectral slope", value="—" if static_unresolved else f"{slope:.3f} /MHz",
                 tier="key",
                 help="Largest static dT/dnu; used internally for electrometry tests."),
            dict(label="IF discriminator", value="—" if static_unresolved else f"{if_disc:.3f} /MHz",
                 tier="key",
                 help="Finite-difference transmission discriminator at the selected "
                      "IF offset; a static proxy for a lock-in/superhet readout."),
            dict(label="IF optimum detuning",
                 value=(f"{if_detuning:+.2f} MHz" if np.isfinite(if_detuning) else "—"),
                 tier="key",
                 help="Selected optical scan coordinate where the finite-IF discriminator is largest."),
            dict(label="Transmission at resonance",
                 value=f"{T_trans[ic]:.3f}" if np.isfinite(T_trans[ic]) else "—",
                 help="Transmission at the bare two-photon resonance Δp + Δc = 0."),
            dict(label="Coupling Rabi Ω_c/2π",
                 value=f"{float(raw['coupling_rabi_mhz']):.3g} MHz",
                 tier="detail", evidence="anchored_beam_rabi",
                 help="Effective coupling Rabi frequency from the anchored beam scaling."),
        ])
        if sam is not None:
            metrics.append(dict(
                label="SAM RF field",
                value=(f"{sam.field_v_m * 1.0e3:.3f} ± "
                       f"{sam.standard_uncertainty_v_m * 1.0e3:.3f} mV/m "
                       f"{sam.amplitude_convention.upper()}"),
                help="Standard-antenna-method far-field calibration with the "
                     "declared one-standard-deviation uncertainty budget."))
            if sam.far_field_ratio is not None:
                metrics.append(dict(
                    label="SAM far-field ratio",
                    value=f"{sam.far_field_ratio:.3f}",
                    kind="status" if sam.warning else "secondary",
                    help=(sam.warning or
                          "Ratio r/(2D²/lambda); values >= 1 satisfy the declared "
                          "far-field distance criterion.")))
            if at_field_v_m is not None and sam.field_v_m > 0.0:
                metrics.append(dict(
                    label="Fitted-RF/SAM field ratio",
                    value=f"{at_field_v_m / sam.field_v_m:.3f}",
                    help="Optically inferred AT field divided by the independent "
                         "standard-antenna-method field."))
        if static_unresolved:
            metrics.append(dict(label="Static Doppler integration", kind="status",
                                value="unconverged",
                                help="A rejected velocity integral reached its class cap."))
        if raw["lo_rabi_mhz"] > 0 and not static_unresolved:
            superhet = self._superheterodyne_readout(
                raw, params, x, T_trans, atomic_response=atomic_response,
                fallback_rows=finite_if_rows)
        doppler_unresolved = static_unresolved or any(
            row["status"] == "unresolved" for row in finite_if_rows)
        if superhet is not None:
            sensitivity = superhet["sensitivity"]
            noise = superhet["noise"]
            metrics.extend([
                dict(
                    label="Total sensitivity",
                    value=(f"{sensitivity.total_field_asd_nv_cm_per_sqrt_hz:.2f} "
                           "nV/cm/√Hz"),
                    help="Finite-IF weak-SIG OBE response divided into the total "
                         "balanced-detector ASD (PSN + RIN + electronics). This is "
                         "a conditional model prediction, not the paper's 12.5 value "
                         "injected as an anchor."),
                dict(
                    label="PSN-limited sensitivity",
                    value=(f"{sensitivity.psn_field_asd_nv_cm_per_sqrt_hz:.2f} "
                           "nV/cm/√Hz"),
                    help="Probe photon-shot-noise contribution only, using the "
                         "declared detector QE, optical path, reference arm, RF "
                         "dipole, and RMS/peak convention."),
                dict(
                    label="Technical field noise",
                    value=(f"{sensitivity.technical_field_asd_nv_cm_per_sqrt_hz:.2f} "
                           "nV/cm/√Hz"),
                    help="Quadrature sum of residual RIN and detector electronics, "
                         "referred back to the RF field."),
                dict(
                    label="Superhet optimum detuning",
                    value=f"{superhet['optimum_detuning_mhz']:+.2f} MHz",
                    help="Selected optical scan coordinate minimizing total noise-equivalent field, "
                         "including transmission-dependent shot noise "
                         f"({superhet['optimization_scope']})."),
                dict(
                    label="Superhet response phase",
                    value=f"{superhet['response_phase_deg']:+.1f}°",
                    help="Photocurrent phasor phase relative to exp(-i omega_IF t)."),
                dict(
                    label="RMS noise in ENBW",
                    value=f"{superhet['rms_field_noise_v_m'] * 1.0e7:.2f} nV/cm",
                    help=f"Total white-noise ASD integrated over {superhet['enbw_hz']:.3g} Hz ENBW."),
                dict(
                    label="Detector shot-current ASD",
                    value=(f"{noise.shot_noise_current_asd_a_per_sqrt_hz * 1.0e12:.3f} "
                           "pA/√Hz"),
                    help="One-sided Schottky ASD of the signal and weighted "
                         "reference photodiodes, including dark current if supplied."),
            ])
            mw_detuning = abs(float(params.get(
                "mw_detuning_mhz", self._REF["mw_detuning_mhz"])))
            # A centre shift is only informative once the microwave detuning
            # exceeds both a visible control step and the finite-IF probe span.
            materially_detuned = mw_detuning >= max(0.1, 2.0 * if_delta)
            if at_resolved:
                preferred_heroes = (
                    ("Total sensitivity", "AT center shift", "RF field from fitted Ω_RF",
                     "Transmission at resonance")
                    if materially_detuned else
                    ("Total sensitivity", "PSN-limited sensitivity",
                     "RF field from fitted Ω_RF", "RF AT splitting")
                )
            else:
                preferred_heroes = (
                    "Total sensitivity", "AT status", "PSN-limited sensitivity")
        elif raw["lo_rabi_mhz"] > 0:
            metrics.append(dict(
                label="Sensitivity status",
                value="Doppler integral unconverged" if doppler_unresolved else "no finite optical response",
                kind="status", help=("A velocity integral reached its class cap before convergence."
                                     if doppler_unresolved else "No field sensitivity is available at zero "
                                     "effective opacity or without a finite detector response.")))
            preferred_heroes = (
                "Sensitivity status", "RF field from fitted Ω_RF", "AT status")
        else:
            preferred_heroes = (
                ("EIT linewidth", "Transmission at resonance", "IF discriminator")
                if eit_validity["status"] == "resolved" else
                ("Transmission at resonance", "EIT status", "IF discriminator")
            )
        finite_if_validity = superhet["validity"] if superhet is not None else None
        if raw["lo_rabi_mhz"] > 0 and doppler_unresolved:
            finite_if_validity = dict(status="doppler-unconverged", numerical_convergence="unresolved")
        elif finite_if_validity is not None and finite_if_validity["status"] != "resolved":
            metrics.append(dict(
                label="Sensitivity status", value=finite_if_validity["status"], kind="status",
                help="The numeric sensitivity is retained as a provisional model estimate."))
            preferred_heroes = ("Sensitivity status",) + tuple(
                label for label in preferred_heroes
                if label not in {"Total sensitivity", "PSN-limited sensitivity"})
        by_label = {metric["label"]: metric for metric in metrics}
        hero_labels = [
            label for label in preferred_heroes if label in by_label
        ][:2]
        for label in hero_labels:
            by_label[label]["tier"] = "hero"
        # `partition_metrics` preserves source order, so put the chosen heroes in
        # the scientific priority order above rather than merely tagging them.
        selected = set(hero_labels)
        metrics = ([by_label[label] for label in hero_labels]
                   + [metric for metric in metrics
                      if metric["label"] not in selected])
        prediction_status = DOPPLER_PARTIAL if doppler_unresolved else "PREDICTED"
        metrics.append(dict(
            label="Prediction scope", value=f"{prediction_status} · opacity uncalibrated",
            kind="status", evidence="opacity_calibration",
            help="The opacity and its scenario range are assumed; "
                 "absolute sensitivity and sweep optima lack held-out validation."))
        opacity_spec = opacity.opacity_spec(params)
        sensitivity_readout = dict(
            status=("NOT_APPLICABLE_NO_LO" if raw["lo_rabi_mhz"] <= 0 else
                    DOPPLER_UNAVAILABLE if doppler_unresolved else
                    "UNAVAILABLE_ZERO_OPACITY" if opacity_spec["value"] == 0 else
                    "UNAVAILABLE_NO_FINITE_RESPONSE"),
            total_field_asd_nv_cm_per_sqrt_hz=None,
            psn_field_asd_nv_cm_per_sqrt_hz=None,
            optimum_detuning_mhz=None,
            optimum_scan_detuning_mhz=None,
            optimum_probe_detuning_mhz=None,
            optimum_coupling_detuning_mhz=None,
            optimum_two_photon_detuning_mhz=None,
            scan_axis=self._scan_axis(params),
            optimization_scope=None,
            validity=finite_if_validity,
            optimum_interpolated=None,
            evaluated_samples=None,
            static_grid_samples=int(x.size),
            reference_balance_detuning_mhz=None,
            reference_detector_power_w=None,
        )
        if superhet is not None:
            sensitivity_readout.update(
                status=(FINITE_IF_SCAN_EDGE
                        if finite_if_validity["status"] == "scan-edge-limited" else "PREDICTED"),
                total_field_asd_nv_cm_per_sqrt_hz=float(
                    superhet["sensitivity"].total_field_asd_nv_cm_per_sqrt_hz),
                psn_field_asd_nv_cm_per_sqrt_hz=float(
                    superhet["sensitivity"].psn_field_asd_nv_cm_per_sqrt_hz),
                optimum_detuning_mhz=superhet["optimum_detuning_mhz"],
                optimum_scan_detuning_mhz=superhet["optimum_scan_detuning_mhz"],
                optimum_probe_detuning_mhz=superhet["optimum_probe_detuning_mhz"],
                optimum_coupling_detuning_mhz=superhet["optimum_coupling_detuning_mhz"],
                optimum_two_photon_detuning_mhz=superhet["optimum_two_photon_detuning_mhz"],
                optimization_scope=superhet["optimization_scope"],
                optimum_interpolated=superhet["optimum_interpolated"],
                evaluated_samples=superhet["evaluated_samples"],
                static_grid_samples=superhet["static_grid_samples"],
                reference_balance_detuning_mhz=superhet["reference_balance_detuning_mhz"],
                reference_detector_power_w=superhet["reference_detector_power_w"],
            )
        if finite_if_rows:
            sensitivity_readout["doppler_fallback_rows"] = finite_if_rows
        trust_readout = dict(
            prediction_status=prediction_status,
            calibration_status="UNCALIBRATED",
            experimental_visibility="NOT_ASSESSED",
            numerical_convergence={
                name: detail["numerical_convergence"] if detail is not None else "not-applicable"
                for name, detail in (("eit", eit_validity), ("at", at_validity),
                                     ("finite_if", finite_if_validity))},
            eit_validity=eit_validity,
            at_validity=at_validity,
            transmitted_probe_power_w=(float(raw["probe_power_uw"] * 1.0e-6 * T_trans[ic])
                                       if np.isfinite(T_trans[ic]) else None),
            rf_dipole_provenance=self._rf_dipole_provenance(params),
            effective_opacity=opacity_spec,
            atomic_line_strength=float(raw.get("atomic_line_strength", 1.0)),
            atom_number_participation_fraction=float(params.get(
                "atom_participation_fraction", self._REF["atom_participation_fraction"])),
            atom_number_scope="reporting only; independent of optical opacity",
            model_scope=("scalar four-level cascade with anchored optical Rabi and Gaussian transit; "
                         "reference balanced at the bare two-photon resonance; no held-out "
                         "experimental validation"),
            doppler_mode=str(params.get("doppler", self._REF["doppler"])),
            scan_axis=self._scan_axis(params),
            fixed_probe_detuning_mhz=float(params.get("probe_detuning_mhz", self._REF["probe_detuning_mhz"])),
            fixed_coupling_detuning_mhz=float(params.get("coupling_detuning_mhz", self._REF["coupling_detuning_mhz"])),
            two_photon_resonance_scan_mhz=center_mhz,
            dephasing_model=raw.get("dephasing_model", "correlated_phase_lindblad"),
            eit_width_mhz=(float(width) if raw["lo_rabi_mhz"] <= 0
                           and np.isfinite(width) else None),
            at_split_mhz=at_split_mhz,
            at_field_inference=(dataclasses.asdict(at_field_inference)
                                if at_field_inference is not None else None),
            max_slope_per_mhz=None if static_unresolved else float(slope),
            if_discriminator_per_mhz=(float(if_disc) if np.isfinite(if_disc) else None),
            if_optimum_detuning_mhz=(float(if_detuning)
                                    if np.isfinite(if_detuning) else None),
            resonance_transmission=float(T_trans[ic]) if np.isfinite(T_trans[ic]) else None,
            finite_if=sensitivity_readout,
        )
        if static_rows:
            trust_readout["doppler_fallback_rows"] = [row.copy() for row in static_rows]
        return dict(
            x=x, T_trans=T_trans, xphys=xphys, width=width, metrics=metrics,
            resonance_scan_mhz=center_mhz,
            max_slope_per_mhz=float(slope), if_discriminator_per_mhz=float(if_disc),
            rydberg_readout=trust_readout, effective_opacity=opacity_spec,
            prediction_status=prediction_status,
            superhet=superhet, effective_atoms=self._effective_atom_number(raw, params),
            at_split_mhz=at_split_mhz, at_field_v_m=at_field_v_m,
            at_peak_positions_mhz=at_peak_positions_mhz,
            at_split_field_estimate_v_m=at_split_field_estimate_v_m, sam=sam)

    def observables(self, raw, params, include_figures=True):
        ro = self._readout(raw, params)
        x, T_trans, xphys, width = ro["x"], ro["T_trans"], ro["xphys"], ro["width"]
        superhet = ro["superhet"]
        effective_atoms = ro["effective_atoms"]
        sam = ro["sam"]
        view = params.get("view", "EIT")
        center_mhz = ro["resonance_scan_mhz"]

        fig = None
        if include_figures:
            import matplotlib.pyplot as plt

            if view == "EIT":
                # Ju et al. Fig. 2(a): EIT transmission with / without B-field
                # compensation, zoomed onto the transparency feature.
                _, T_uncomp, _ = self._transmission(
                    raw["chi_bar_uncomp"], raw, params)
                fig, axT = plt.subplots(figsize=(8.5, 4.8))
                axT.plot(x, T_uncomp, color="#1f77b4", lw=1.6,
                         label="without B-field compensation")
                axT.plot(x, T_trans, color="#d62728", lw=2.0,
                         label="with compensation")
                axT.set_xlabel(self._scan_label(params))
                axT.set_ylabel("Transmission")
                feature = ro["rydberg_readout"]["eit_validity"]
                peak = feature["peak_mhz"]
                focus = feature["search_reference_mhz"] if peak is None else peak
                separate_peak = peak is not None and abs(peak - center_mhz) > 0.5 * (x[1] - x[0])
                axT.axvline(center_mhz, color="gray", ls=":", lw=0.8,
                            label="Bare two-photon resonance" if separate_peak else None)
                if separate_peak:
                    axT.axvline(peak, color="#d62728", ls="--", lw=0.8, label="EIT peak")
                axT.legend(fontsize=9, loc="upper right")
                margin = max(2.5, 2.5 * width) if np.isfinite(width) else 2.5
                axT.set_xlim(max(x[0], min(center_mhz, focus) - margin),
                             min(x[-1], max(center_mhz, focus) + margin))
            else:
                fig, (axT, axR, axD) = plt.subplots(
                    3, 1, figsize=(8.5, 8.0), sharex=True)
                axT.plot(x, T_trans, color="#0f766e", lw=1.8)
                axT.set_ylabel("Transmission")
                axT.set_ylim(-0.02, 1.04)
                response_x = (superhet["response_detuning_mhz"]
                              if superhet is not None else np.array([]))
                response_per_khz = (
                    np.abs(superhet["transmission_phasor_per_angular_rabi"])
                    * 2.0 * np.pi * 1.0e3
                    if superhet is not None else np.array([]))
                if params.get("doppler", self._REF["doppler"]) == "on":
                    axR.plot(response_x, response_per_khz, "o",
                             color="#dc2626")
                else:
                    axR.plot(response_x, response_per_khz,
                             color="#dc2626", lw=1.6)
                if superhet is not None:
                    if superhet["validity"]["status"] == "scan-edge-limited":
                        axR.text(0.02, 0.95, "Scan-edge-limited sensitivity",
                                 transform=axR.transAxes, va="top")
                    else:
                        axR.axvline(superhet["optimum_detuning_mhz"], color="gray",
                                    ls=":", lw=0.8)
                else:
                    status = ro["rydberg_readout"]["finite_if"]["status"]
                    message = ("Doppler integral unconverged" if status == DOPPLER_UNAVAILABLE
                               else "No finite optical response")
                    axR.text(0.5, 0.5, message, transform=axR.transAxes, ha="center")
                axR.set_ylabel("|dT| per 1 kHz SIG")
                axR.set_title(
                    f"Finite-IF linear response ({float(params.get('if_khz', self._REF['if_khz'])):.0f} kHz IF)")
                axD.plot(x, np.real(xphys), color="#7c3aed", lw=1.5)
                axD.set_ylabel("Re chi")
                axD.set_xlabel(self._scan_label(params))
                for a in (axT, axR, axD):
                    a.axvline(center_mhz, color="gray", ls=":", lw=0.8)
            fig.tight_layout()

        derived = derived_table([
            ("Ladder", "85Rb 5S1/2 F=3 → 5P3/2 F'=4 → 40D5/2"),
            ("RF leg", "40D5/2 → 39F7/2"),
            ("Experimental visibility", "Not assessed (measured detector noise required)"),
            ("Microwave frequency",
             f"{float(params.get('mw_frequency_ghz', self._REF['mw_frequency_ghz'])):.1f} GHz"),
            ("Coupling Rabi Ω_c / 2π", f"{raw['coupling_rabi_mhz']:.3f} MHz"),
            ("Probe Rabi Ω_P / 2π", f"{raw['probe_rabi_mhz']:.3f} MHz"),
            ("Probe Rabi anchor Ω_P / 2π (assumed)", f"{raw['probe_rabi_ref_mhz']:.3f} MHz at 6 µW, 0.15 mm"),
            ("Optical scan axis", self._scan_axis(params)),
            ("Fixed probe detuning", f"{raw['fixed_probe_detuning_mhz']:+.3f} MHz (used for coupling scan)"),
            ("Fixed coupling detuning", f"{raw['fixed_coupling_detuning_mhz']:+.3f} MHz (used for probe scan)"),
            ("Bare two-photon resonance scan coordinate", f"{center_mhz:+.3f} MHz"),
            ("Dephasing", "CP nested diagonal optical/RF projectors"),
            ("Beam diameter", f"{raw['beam_diameter_mm']:.3f} mm"),
            ("Probe power", f"{raw['probe_power_uw']:.2f} µW"),
            ("Temperature definition", raw["temperature_model"]),
            ("Heater setpoint", f"{raw['heater_setpoint_c']:.2f} °C"),
            ("Effective vapor temperature", f"{raw['effective_temp_c']:.2f} °C"),
            ("Cold-spot temperature", f"{raw['cold_spot_temp_c']:.2f} °C"),
            ("Transit broadening / 2π", f"{raw['transit_mhz']:.3f} MHz"),
            ("Residual Zeeman FWHM (uncompensated)", f"{raw['residual_zeeman_mhz']:.3f} MHz"),
            ("Excess 5S–40D dephasing γ / 2π (assumed)", f"{raw['rydberg_dephasing_mhz']:.3f} MHz"),
            ("Temperature dephasing / 2π", f"{raw['temperature_dephasing_mhz']:.3f} MHz"),
            ("Density dephasing / 2π", f"{raw['density_dephasing_mhz']:.3f} MHz"),
            ("N(85Rb)", f"{raw['N']:.3e} /m³"),
            ("Effective Gaussian-overlap atoms", f"{effective_atoms.atoms:.3e}"),
            ("Effective overlap area", f"{effective_atoms.effective_area_m2:.3e} m²"),
            ("Prediction status", "PREDICTED; opacity UNCALIBRATED"),
            ("Atomic line strength", f"{float(raw.get('atomic_line_strength', 1.0)):g}"),
            ("Effective opacity participation (assumed)", f"{ro['effective_opacity']['value']:.6g}"),
            ("Opacity source", ro["effective_opacity"]["source"]),
            ("Opacity scenario half-width",
             f"{ro['effective_opacity']['relative_uncertainty']:.0%} assumed; "
             "not a standard uncertainty or confidence interval"),
            ("Atom-number participation", "Reporting only; separate from opacity"),
        ])
        tables = [derived]
        if sam is not None:
            tables.append(derived_table([
                ("SAM field", f"{sam.field_v_m:.6e} V/m {sam.amplitude_convention.upper()}"),
                ("SAM standard uncertainty", f"{sam.standard_uncertainty_v_m:.6e} V/m"),
                ("SAM relative standard uncertainty", f"{sam.relative_standard_uncertainty:.3%}"),
                ("Power delivered to antenna", f"{sam.power_at_antenna_w:.6e} W"),
                ("Net antenna gain", f"{sam.net_gain_dbi:.3f} dBi"),
                ("Far-field ratio r/(2D²/λ)", (
                    "not evaluated" if sam.far_field_ratio is None
                    else f"{sam.far_field_ratio:.4f}")),
                ("SAM warning", sam.warning or "none"),
            ]))
        if superhet is not None:
            sensitivity = superhet["sensitivity"]
            noise = superhet["noise"]
            rf_coupling = superhet["rf_coupling"]
            convention = rf_coupling.field_amplitude_convention.upper()
            tables.append(derived_table([
                ("Response model", "first-order finite-IF Liouvillian response"),
                ("Optimization scope", superhet["optimization_scope"]),
                ("RF dipole", f"{float(params.get('rf_transition_dipole_ea0', self._REF['rf_transition_dipole_ea0'])):.3f} e a₀"),
                ("RF angular/polarization factor", f"{rf_coupling.angular_factor:.4f}"),
                ("Field convention", convention),
                ("Optimum scan detuning", f"{superhet['optimum_scan_detuning_mhz']:+.4f} MHz"),
                ("Optimum physical probe detuning", f"{superhet['optimum_probe_detuning_mhz']:+.4f} MHz"),
                ("Optimum physical coupling detuning", f"{superhet['optimum_coupling_detuning_mhz']:+.4f} MHz"),
                ("Detector responsivity", f"{superhet['detector_responsivity_a_per_w']:.6f} A/W"),
                ("Signal detector power", f"{superhet['signal_detector_power_w'] * 1e6:.4f} µW"),
                ("Reference detector power", f"{superhet['reference_detector_power_w'] * 1e6:.4f} µW"),
                ("Reference balance detuning", (
                    f"{superhet['reference_balance_detuning_mhz']:+.4f} MHz"
                    if superhet["reference_balance_detuning_mhz"] is not None else "reference off")),
                ("Current responsivity", f"{superhet['current_responsivity_a_per_v_m']:.6e} A/(V/m)"),
                ("PSN current ASD", f"{noise.shot_noise_current_asd_a_per_sqrt_hz:.6e} A/√Hz"),
                ("RIN current ASD", f"{noise.rin_noise_current_asd_a_per_sqrt_hz:.6e} A/√Hz"),
                ("Electronics current ASD", f"{noise.electronic_noise_current_asd_a_per_sqrt_hz:.6e} A/√Hz"),
                ("PSN field sensitivity", f"{sensitivity.psn_field_asd_nv_cm_per_sqrt_hz:.4f} nV/cm/√Hz"),
                ("Total field sensitivity", f"{sensitivity.total_field_asd_nv_cm_per_sqrt_hz:.4f} nV/cm/√Hz"),
            ]))
        comparison = dict(
            axis_index=0,
            x_unit="MHz",
            raw_x_unit="instrument unit",
            raw_y_unit="detector unit",
            label="Rydberg experimental CSV",
        )
        return dict(
            metrics=ro["metrics"], figure=fig, tables=tables,
            rydberg_readout=ro["rydberg_readout"],
            rydberg_spectrum=dict(x=ro["x"], transmission=ro["T_trans"],
                                  dispersion=np.real(ro["xphys"]),
                                  at_peak_positions_mhz=ro["at_peak_positions_mhz"],
                                  finite_if=ro["superhet"]),
            effective_opacity=ro["effective_opacity"],
            prediction_status=ro["prediction_status"],
            comparison=comparison)

    def extra_views(self):
        """Ju et al. Fig. 2(b): EIT peak amplitude and linewidth vs probe power,
        with / without B-field compensation, plus the cell-heating sweep used
        to diagnose the temperature-dependent RF operating point."""
        def _compute_sweep(params):
            powers = np.linspace(0.5, 10.0, 16)
            spec = opacity.opacity_spec(params)
            scenarios = [dict(sample, comp={"width": [], "amp": []},
                              uncomp={"width": [], "amp": []},
                              prediction_status="PREDICTED")
                         for sample in opacity.opacity_samples(params)]
            for p_uw in powers:
                pr = dict(params, probe_power_uw=float(p_uw), view="EIT")
                raw = self.compute(pr)
                for scenario in scenarios:
                    scenario_params = dict(
                        pr, effective_opacity_participation=scenario["value"])
                    if any(row["status"] == "unresolved" for row in raw.get("doppler_fallback_rows", ())):
                        scenario["prediction_status"] = DOPPLER_PARTIAL
                        scenario.setdefault("unresolved_probe_power_uw", []).append(float(p_uw))
                    for key, chi_key in (("comp", "chi_bar"),
                                         ("uncomp", "chi_bar_uncomp")):
                        x, transmission, _ = self._cached_sweep_transmission(
                            raw[chi_key], raw, scenario_params)
                        width, contrast = self._eit_features(
                            x, transmission, center_mhz=self._feature_scan_reference_mhz(pr))
                        scenario[key]["width"].append(float(width))
                        scenario[key]["amp"].append(float(p_uw * contrast))
            for scenario in scenarios:
                scenario["optima"] = {}
                for key in ("comp", "uncomp"):
                    amplitudes = np.asarray(scenario[key]["amp"])
                    widths = np.asarray(scenario[key]["width"])
                    valid = np.isfinite(widths)
                    complete = scenario["prediction_status"] != DOPPLER_PARTIAL
                    scenario["optima"][key] = dict(
                        peak_amplitude_power_uw=(
                            float(powers[int(np.argmax(amplitudes))])
                            if complete and np.any(amplitudes > 0) else None),
                        minimum_linewidth_power_uw=(
                            float(powers[int(np.argmin(
                                np.where(valid, widths, np.inf)))])
                            if complete and valid.any() else None),
                    )
            nominal = next(s for s in scenarios if s["value"] == spec["value"])
            return dict(
                powers=powers.tolist(), comp=nominal["comp"],
                scan_axis=self._scan_axis(params),
                two_photon_resonance_scan_mhz=self._resonance_scan_mhz(params),
                uncomp=nominal["uncomp"], opacity_scenarios=scenarios,
                effective_opacity=spec, prediction_status=nominal["prediction_status"],
                calibration_status="UNCALIBRATED",
                uncertainty_scope="assumed opacity scenarios; not a confidence interval",
                optimum_scope="sampled model optimum; not an experimental recommendation",
            )

        def _render_sweep(s):
            import matplotlib.pyplot as plt
            powers = np.array(s["powers"])
            figF, (aA, aW) = plt.subplots(2, 1, figsize=(8.0, 6.4), sharex=True)
            for ax in (aA, aW):
                ax.grid(alpha=0.3)
            aA.plot(powers, s["uncomp"]["amp"], "s-", color="#1f77b4",
                    label="without compensation")
            aA.plot(powers, s["comp"]["amp"], "o-", color="#d62728",
                    label="with compensation")
            aA.set_ylabel("EIT peak amplitude [arb.]")
            aA.legend(fontsize=9)
            aW.plot(powers, s["uncomp"]["width"], "s-", color="#1f77b4")
            aW.plot(powers, s["comp"]["width"], "o-", color="#d62728")
            labelled_incomplete = set()
            for key, color in (("comp", "#d62728"), ("uncomp", "#1f77b4")):
                for ax, field in ((aA, "amp"), (aW, "width")):
                    curves = np.asarray([v[key][field] for v in s["opacity_scenarios"]])
                    lower, upper, counts = _finite_scenario_envelope(curves)
                    ax.fill_between(powers, lower, upper, color=color, alpha=0.12)
                    if np.any(counts < curves.shape[0]) and ax not in labelled_incomplete:
                        ax.text(0.02, 0.03,
                                "Unavailable scenarios excluded; band covers finite cases only",
                                transform=ax.transAxes, fontsize=7)
                        labelled_incomplete.add(ax)
            aW.set_ylabel("EIT linewidth [MHz]")
            aW.set_xlabel("Probe power [uW]")
            figF.suptitle(f"{s['prediction_status']}: assumed opacity scenarios (not a confidence interval)",
                          fontsize=10)
            figF.tight_layout()
            return figF

        def _compute_temperature_sweep(params):
            # Include the exact nominal values used in the cell-heating deck.
            # This generic panel deliberately treats them as linked simulation
            # temperatures.  The analysis CLI accepts a separate heater ->
            # effective/cold-spot calibration for experimental overlays.
            temperatures = np.array(
                [20.0, 30.0, 35.0, 40.0, 42.0, 45.0, 47.0, 50.0, 53.0, 55.0])
            spec = opacity.opacity_spec(params)
            scenario_fields = (
                "spectra", "widths_mhz", "contrasts", "resonance_transmission",
                "max_slope_per_mhz", "if_discriminator_per_mhz",
                "psn_sensitivity_nv_cm_sqrt_hz", "total_sensitivity_nv_cm_sqrt_hz",
                "superhet_optimum_detuning_mhz", "finite_if_status",
            )
            doppler_on = str(params.get("doppler", self._REF["doppler"])) == "on"
            scenario_scope = (
                "nominal finite-IF sample grid at each temperature"
                if doppler_on else "full optical-detuning scan at each temperature")
            scenarios = [dict(
                sample, **{key: [] for key in scenario_fields},
                prediction_status="PREDICTED", optimization_scope=scenario_scope,
            ) for sample in opacity.opacity_samples(params)]
            densities = []
            transit = []
            effective_atoms = []
            lo_reference = self._temperature_sweep_lo(params)
            at_lo = lo_reference["at_effective_mhz"]
            for temp_c in temperatures:
                pr = dict(
                    params, temperature_model="Linked", temp_c=float(temp_c),
                    view="EIT", lo_rabi_mhz=0.0)
                raw = self.compute(pr)
                densities.append(float(raw["N"]))
                transit.append(float(raw["transit_mhz"]))
                effective_atoms.append(float(self._effective_atom_number(raw, pr).atoms))

                at_params = dict(
                    params, temperature_model="Linked", temp_c=float(temp_c),
                    view="AT electrometry", lo_rabi_mhz=at_lo)
                at_raw = self.compute(at_params)
                atomic_response = None
                for scenario in scenarios:
                    scenario_params = dict(
                        pr, effective_opacity_participation=scenario["value"])
                    ro = self._readout(raw, scenario_params, sweep=True)
                    x, transmission = ro["x"], ro["T_trans"]
                    center_mhz = self._resonance_scan_mhz(pr)
                    width, contrast = self._eit_features(
                        x, transmission, center_mhz=self._feature_scan_reference_mhz(pr))
                    ic = int(np.argmin(np.abs(x - center_mhz)))
                    scenario["spectra"].append(transmission.tolist())
                    scenario["widths_mhz"].append(float(width))
                    scenario["contrasts"].append(float(contrast))
                    scenario["resonance_transmission"].append(float(transmission[ic]))
                    # Preserve the three-decimal sweep values from numeric readouts.
                    for key in ("max_slope_per_mhz", "if_discriminator_per_mhz"):
                        scenario[key].append(round(ro[key], 3))
                    at_scenario_params = dict(
                        at_params, effective_opacity_participation=scenario["value"])
                    at_ro = self._readout(
                        at_raw, at_scenario_params, atomic_response=atomic_response,
                        sweep=True)
                    if at_ro["superhet"] is not None and atomic_response is None:
                        atomic_response = at_ro["superhet"]["atomic_response"]
                    sensitivity = at_ro["rydberg_readout"]["finite_if"]
                    if DOPPLER_PARTIAL in (ro["prediction_status"], at_ro["prediction_status"]):
                        scenario["prediction_status"] = DOPPLER_PARTIAL
                    for field, source in (
                        ("psn_sensitivity_nv_cm_sqrt_hz", "psn_field_asd_nv_cm_per_sqrt_hz"),
                        ("total_sensitivity_nv_cm_sqrt_hz", "total_field_asd_nv_cm_per_sqrt_hz"),
                    ):
                        value = sensitivity[source]
                        scenario[field].append(float("nan") if value is None else value)
                    scenario["superhet_optimum_detuning_mhz"].append(
                        sensitivity["optimum_detuning_mhz"])
                    scenario["finite_if_status"].append(sensitivity["status"])
            for scenario in scenarios:
                values = np.asarray(scenario["total_sensitivity_nv_cm_sqrt_hz"])
                scan_edge = np.asarray(scenario["finite_if_status"]) == FINITE_IF_SCAN_EDGE
                valid = np.isfinite(values) & ~scan_edge
                best_index = int(np.argmin(np.where(valid, values, np.inf)))
                has_optimum = valid.any() and DOPPLER_UNAVAILABLE not in scenario["finite_if_status"]
                scenario["best_sensitivity_temperature_c"] = (
                    float(temperatures[best_index]) if has_optimum else None)
                scenario["best_total_sensitivity_nv_cm_sqrt_hz"] = (
                    float(values[best_index]) if has_optimum else None)
            nominal = next(s for s in scenarios if s["value"] == spec["value"])
            return dict(
                temperatures_c=temperatures.tolist(),
                temperature_semantics="linked effective/cold-spot simulation temperature",
                frequency_mhz=x.tolist(),
                scan_axis=self._scan_axis(params),
                two_photon_resonance_scan_mhz=self._resonance_scan_mhz(params),
                density_m3=densities,
                transit_mhz=transit,
                effective_atoms=effective_atoms,
                **{key: nominal[key] for key in scenario_fields},
                best_sensitivity_temperature_c=nominal["best_sensitivity_temperature_c"],
                best_total_sensitivity_nv_cm_sqrt_hz=nominal["best_total_sensitivity_nv_cm_sqrt_hz"],
                opacity_scenarios=scenarios, effective_opacity=spec,
                lo_reference=lo_reference,
                prediction_status=nominal["prediction_status"], calibration_status="UNCALIBRATED",
                optimization_scope=scenario_scope,
                uncertainty_scope="assumed opacity scenarios; not a confidence interval",
                optimum_scope="sampled model optimum; not an experimental recommendation",
            )

        def _render_temperature_sweep(sweep):
            import matplotlib.pyplot as plt

            temperatures = np.asarray(sweep["temperatures_c"], dtype=float)
            x = np.asarray(sweep["frequency_mhz"], dtype=float)
            spectra = np.asarray(sweep["spectra"], dtype=float)
            fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.4))
            ax_spectrum, ax_feature, ax_sensitivity, ax_density = axes.ravel()
            colors = plt.cm.viridis(np.linspace(0.05, 0.95, temperatures.size))
            for temp_c, transmission, color in zip(
                    temperatures, spectra, colors):
                ax_spectrum.plot(x, transmission, color=color, lw=1.1,
                                 label=f"{temp_c:g} C")
            ax_spectrum.set_xlabel(sweep["scan_axis"] + " [MHz]")
            ax_spectrum.set_ylabel("Transmission")
            ax_spectrum.set_title("Temperature-dependent EIT spectra")
            ax_spectrum.legend(ncol=2, fontsize=7)

            ax_feature.plot(temperatures, sweep["contrasts"],
                            "s-", color="#0f766e", label="EIT contrast")
            ax_feature.set_xlabel("Cell temperature [C]")
            ax_feature.set_ylabel("EIT contrast", color="#0f766e")
            ax_width = ax_feature.twinx()
            ax_width.plot(temperatures, sweep["widths_mhz"],
                          "o--", color="#7c3aed", label="EIT FWHM")
            ax_width.set_ylabel("EIT FWHM [MHz]", color="#7c3aed")
            ax_feature.set_title("EIT contrast and linewidth")

            scan_edges = np.asarray(sweep["finite_if_status"]) == FINITE_IF_SCAN_EDGE
            ax_sensitivity.semilogy(
                temperatures, np.where(scan_edges, np.nan, sweep["psn_sensitivity_nv_cm_sqrt_hz"]),
                "o--", label="PSN limit")
            ax_sensitivity.semilogy(
                temperatures, np.where(scan_edges, np.nan, sweep["total_sensitivity_nv_cm_sqrt_hz"]),
                "s-", label="total")
            scenarios = sweep["opacity_scenarios"]
            scenario_edges = np.asarray([v["finite_if_status"] for v in scenarios]) == FINITE_IF_SCAN_EDGE
            curves = np.where(scenario_edges, np.nan,
                              [v["total_sensitivity_nv_cm_sqrt_hz"] for v in scenarios])
            lower, upper, counts = _finite_scenario_envelope(curves)
            incomplete = np.any(counts < curves.shape[0])
            ax_sensitivity.fill_between(
                temperatures, lower, upper, alpha=0.15,
                label=("available opacity scenarios only" if incomplete else
                       "assumed opacity scenarios"))
            if incomplete:
                annotation = ("Scan-edge-limited sensitivity omitted. The band covers available cases."
                              if scenario_edges.any() else
                              "Unavailable scenario sensitivity: no finite range bound")
                ax_sensitivity.text(
                    0.02, 0.03, annotation,
                    transform=ax_sensitivity.transAxes, fontsize=7, wrap=True)
            if sweep["best_sensitivity_temperature_c"] is not None:
                ax_sensitivity.axvline(
                    sweep["best_sensitivity_temperature_c"], color="gray",
                    ls=":", lw=1.0)
            ax_sensitivity.set_xlabel("Linked cell temperature [C]")
            ax_sensitivity.set_ylabel("Sensitivity [nV/cm/sqrt(Hz)]")
            lo_reference = sweep.get("lo_reference")
            ax_sensitivity.set_title(
                "Finite-IF electrometry sensitivity"
                + ("" if lo_reference is None else
                   f"\nAT companion LO {lo_reference['at_effective_mhz']:g} MHz"
                   f" (requested {lo_reference['requested_mhz']:g} MHz)"),
                fontsize=None if lo_reference is None else 9)
            ax_sensitivity.legend(fontsize=8)

            ax_density.semilogy(
                temperatures, sweep["density_m3"], "o-", color="#2563eb",
                label="density")
            ax_density.axvline(39.30, color="gray", ls=":", lw=1.0,
                               label="Rb phase boundary")
            ax_density.set_xlabel("Cell temperature [C]")
            ax_density.set_ylabel("Rb density [m^-3]")
            ax_atoms = ax_density.twinx()
            ax_atoms.semilogy(
                temperatures, sweep["effective_atoms"], "s--",
                color="#dc2626", label="effective atoms")
            ax_atoms.set_ylabel("Effective atoms", color="#dc2626")
            ax_density.set_title("Vapor density and Gaussian-overlap atoms")
            ax_density.legend(fontsize=8)
            for ax in axes.ravel():
                ax.grid(alpha=0.25)
            fig.suptitle(f"{sweep['prediction_status']}: assumed opacity range (not a confidence interval)",
                         fontsize=10)
            fig.tight_layout()
            return fig

        return [
            ExtraView(
                key="Fig. 2(b): probe-power dependence (peak amplitude & linewidth)",
                description="Sweeps the probe power 0.5–10 µW and extracts the EIT "
                            "peak amplitude and linewidth with and without B-field "
                            "compensation. PREDICTED with assumed opacity scenarios; "
                            "the band is not a confidence interval or external validation.",
                compute=_compute_sweep, render=_render_sweep,
                param_keys=("cell_mm", "effective_opacity_participation",
                            "effective_opacity_relative_uncertainty"),
            ),
            ExtraView(
                key="Cell-heating sweep: EIT and finite-IF sensitivity",
                description="Sweeps the nominal temperatures used in the cell-heating "
                            "study and reports EIT spectra, linewidth/contrast, "
                            "Gaussian-overlap atom number, and the finite-IF PSN/total "
                            "sensitivity. This generic panel uses linked temperatures; "
                            "use the analysis CLI to apply measured heater-to-effective "
                            "and cold-spot calibrations. PREDICTED optima remain "
                            "conditional on the uncalibrated opacity scenario range.",
                compute=_compute_temperature_sweep,
                render=_render_temperature_sweep,
                param_keys=(
                    "cell_mm", "if_khz",
                    "rf_transition_dipole_ea0", "rf_angular_factor",
                    "rf_field_convention", "detector_quantum_efficiency",
                    "detector_path_efficiency", "detector_reference_power_ratio",
                    "detector_electronic_noise_pa_sqrt_hz",
                    "detector_rin_per_sqrt_hz", "detector_rin_correlation",
                    "atom_participation_fraction", "beam_overlap_efficiency",
                    "effective_opacity_participation",
                    "effective_opacity_relative_uncertainty",
                ),
            ),
        ]

    def info(self):
        return (
            "**Rydberg-EIT electrometry.** 85Rb cascade-EIT / microwave Autler-Townes "
            "model with an explicit probe-Rabi calibration anchor and the reported "
            "coupling-Rabi reference of Ju et al. The EIT view models transmission with / without B-field "
            "compensation; the probe-power panel models its power dependence. "
            "The effective optical opacity is an explicit uncalibrated input. "
            "Temperature/power sweeps and their sampled optima are PREDICTED; "
            "their opacity bands are assumed scenarios, not confidence intervals. "
            "Around the LO-dressed steady state, a finite-IF first-order "
            "Liouvillian solve predicts the weak-SIG transmission phasor. Combined "
            "with the declared RF dipole and balanced-detector noise budget, it "
            "reports PSN, technical, and total field sensitivity. This is not a "
            "full time-domain waveform/lock-in simulation.\n\n"
            "Probe (780 nm) and coupling (481 nm) powers drive Ω_P, Ω_c via √(P)/d "
            "intensity scaling (anchored), and the beam diameter also sets the "
            "Gaussian transit rate for the 5S–40D coherence. Measured power-dependent "
            "line shapes are needed to validate the probe anchor and transit model together. "
            "Doppler on averages the full residual counter-propagating velocity shifts; "
            "off is a single-class approximation. Completely positive nested diagonal "
            "collapse operators model optical/RF dephasing. Independent probe and "
            "coupling detunings allow either laser to be scanned at a fixed detuning "
            "of the other; the bare two-photon resonance is Δp+Δc=0.\n\n"
            "**Calibration scope.** The default 40D5/2→39F7/2 dipole is the ARC "
            "3.10.2 stretched-state σ+ value; the RF angular/polarization factor, "
            "detector throughput, reference-arm balance, RIN, and electronics noise "
            "remain explicit inputs. Therefore the displayed absolute sensitivity is "
            "conditional on those inputs and is not forced to the paper's 11.2 or "
            "12.5 nV/cm/√Hz reference numbers. The temperature model can also keep "
            "heater setpoint, effective vapor temperature, and cold spot separate. "
            "The CSV comparison panel overlays EIT/AT traces; the batch analysis "
            "workflow additionally accepts RF sweeps and PSD/ASD files with SHA-256 "
            "provenance.\n\n"
            "**References**\n"
            "- [arXiv:2606.04354](https://arxiv.org/abs/2606.04354) — \"Photon "
            "shot-noise-limited Rydberg-EIT electrometry\", Ju et al. (85Rb vapor "
            "cell, 50 mm cell, 6 µW probe, 30 mW coupling, 0.15 mm beam, 37 GHz RF).\n"
            "- [ARC Alkali Rydberg Calculator](https://arc-alkali-rydberg-calculator.readthedocs.io/) "
            "— RF matrix-element provenance for the default stretched-state value."
        )
