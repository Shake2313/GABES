"""
Lab settings -> GABES parameters -> gain diagnostics, and back out to the detector.

The inversion this whole package exists for happens in `to_gabes_params`. GABES
asks for a one-photon detuning, a two-photon detuning, powers, waists, a crossing
angle and a detection efficiency. None of those is a thing anyone turns. Here each
one is derived:

    pump_mw          <- amplifier current, split half-wave plate, coupling losses
    probe_uw         <- modulator drive, etalon chain, trim waveplates
    pump/probe waist <- collimator diameter x telescope magnification
    seeded_angle_deg <- millimetres of separation at the D-shaped mirrors
    tpd              <- internal detuning from the generator, opposite to lab TPD
    after_cell_eff_pct <- iris clipping and post-cell optics
    qe_pct           <- photodiode responsivity

Pipeline order matters and is not arbitrary: detection *geometry* is computed
before the readout, while detector power needs the gains the solve produces.
External optical loss and QE do not enter the atomic solve.

The solver takes a radius for each beam and nothing else about its shape. With the
24-level atoms the selected point uses the gain of the whole beams, which
``sabes.beam_picture.operating_gain`` calculates; the spectrum stays plane-wave. The
wavefront curvature and the M^2 of the chain are left out; ``beam_shape_left_out``
says what they are, and ``sabes.beam_picture`` calculates what a curvature does.

Fidelity note: the pump waist has an interior optimum at Ultra fidelity but looks
monotonic at Fast, because Fast carries only the longitudinal phase mismatch and
not the Gaussian crossing overlap. Any geometry optimisation must run at Ultra.
"""
from dataclasses import dataclass, replace
from typing import Any, Dict, Optional

import numpy as np

from gabes import decibel
from gabes.optical_frequency import RB85_D1_SEEDED_MAP
from gabes.schemes import fwm

from . import detection as detection_module
from .balanced_detector import BalancedPhotodetector
from .beamline import SetupSettings, build_source_chain
from .calibration import default_calibration
from .detection import DetectionSettings

#: GABES knobs SABES is responsible for. Everything else keeps its scheme default,
#: so a SABES run stays comparable with a hand-driven GABES run.
DERIVED_KEYS = (
    "opd", "tpd", "temp_c", "cell_mm",
    "pump_mw", "probe_uw", "pump_waist_um", "probe_waist_um",
    "seeded_angle_deg", "loss_pct", "after_cell_eff_pct", "qe_pct",
    "seed_wanted_sideband_uw", "eom_residual_carrier_uw",
    "eom_other_sidebands_uw", "eom_residual_carrier_to_wanted_ratio",
    "eom_other_sidebands_to_wanted_ratio",
)

# These fields change the returned validation status, not the Bloch equations,
# so the cached result key must include them.
SOLVE_AUDIT_KEYS = (
    "eom_seed_spectrum_provenance",
    "eom_seed_spectrum_status",
    "eom_seed_spectrum_application",
)

#: Rounding grid for derived parameters, in each parameter's own unit.
#:
#: Derived values carry the full float noise of the chain -- nudging a waveplate
#: by a thousandth of a degree moves `pump_mw` in its seventh digit. Left alone
#: that busts the solve cache on knob movements far below any physical
#: significance. Quantising the parameters themselves (rather than only the cache
#: key) keeps the displayed number identical to the solved one; a separate key
#: rounding would let the two drift apart, which is worse than a slow UI.
PARAM_GRID = {
    "pump_mw": 0.01,
    "probe_uw": 0.001,
    "seed_wanted_sideband_uw": 0.001,
    "eom_residual_carrier_uw": 0.001,
    "eom_other_sidebands_uw": 0.001,
    "pump_waist_um": 0.01,
    "probe_waist_um": 0.01,
    "seeded_angle_deg": 1e-4,
    "loss_pct": 1e-3,
    "after_cell_eff_pct": 1e-3,
    "qe_pct": 1e-3,
    "tpd": 1e-3,
}


def quantize_params(params, grid=None):
    """Snap derived parameters onto `PARAM_GRID`. Settings pass through."""
    grid = PARAM_GRID if grid is None else grid
    out = dict(params)
    for key, step in grid.items():
        if key in out and isinstance(out[key], (int, float)):
            out[key] = round(float(out[key]) / step) * step
    return out


@dataclass(frozen=True)
class SabesResult:
    """One complete run: settings in, diagnostics and a full audit trail out."""
    settings: SetupSettings
    chain: Any
    geometry: Any
    params: Dict[str, Any]
    raw: Optional[Dict[str, Any]] = None
    observables: Optional[Dict[str, Any]] = None
    readout: Optional[Any] = None

    @property
    def gains(self):
        """The FWM-selected probe and conjugate power gains."""
        point = (self.observables or {}).get("gain_operating_point")
        if point is not None:
            return float(point["G_s"]), float(point["G_c"])
        return self.raw_gains

    @property
    def raw_gains(self):
        """Uncalibrated atomic-source gains kept separately for audit."""
        if self.raw is None:
            return None
        point = (self.observables or {}).get("atomic_operating_point")
        if point is not None:
            return point["G_s"], point["G_c"]
        index = _operating_index(self.raw, self.params)
        return (float(np.asarray(self.raw["G_s"])[index]),
                float(np.asarray(self.raw["G_c"])[index]))

    @property
    def curve_gains(self):
        """The gains of ``gain_curve`` at the selected point; ``gains`` may be whole-beam ones."""
        point = (self.observables or {}).get("gain_operating_point", {})
        plane = point.get("plane_wave")
        return self.gains if plane is None else (plane["G_s"], plane["G_c"])

    @property
    def gain_curve(self):
        """The gain arrays and matching probe-frequency axis used in the FWM view."""
        return (self.observables or {}).get("gain_curve", self.raw)

    @property
    def noise_model(self):
        if self.raw is None:
            return fwm.NOISE_EXPERIMENTAL_JASPERSE
        return (self.observables or {}).get("noise_model", self.params.get("noise_model"))

    @property
    def readout_evidence(self):
        """Report model assumptions and gain calibration at the selected detuning."""
        view = self.observables or {}
        if "noise_operating_point" not in view:
            return None
        noise = view.get("noise_operating_point") or {}
        calibration = view["experimental_gain_calibration"]
        gain_point = view["gain_operating_point"]
        experimental = view.get("experimental_jasperse_readout")
        source = noise.get("noise_source")
        selection = view.get("noise_channel_selection") or {}
        matched_selected = selection.get("selected") == fwm.NOISE_CHANNEL_MATCHED
        beta_selected = selection.get("selected") == fwm.NOISE_CHANNEL_BETA
        beta = view.get("microscopic_beta") or {}
        if beta_selected:
            noise_scope = "; ".join(beta.get("reasons") or []) or (
                f"microscopic beta {beta.get('option', '').lower()} at the selected point; "
                "no experimental validation")
            status = "MICROSCOPIC_BETA" if noise.get("available") else "MICROSCOPIC_BETA_UNAVAILABLE"
            noise_class = "model_prediction"
        elif matched_selected:
            matched = view.get("matched_noise_channel") or {}
            noise_scope = matched.get("scope") or matched.get("reason_text") or ""
            status = "MATCHED_CHANNEL" if noise.get("available") else "UNAVAILABLE_AT_SELECTED_DETUNING"
            noise_class = "model_prediction"
        elif experimental is not None:
            noise_scope = experimental["scope"]
            status = ("EFFECTIVE_JASPERSE_GAIN_APPROXIMATION"
                      if noise["inference_approximate"] else "EFFECTIVE_JASPERSE_ESTIMATE")
            if not noise["available"]:
                status = "UNAVAILABLE_AT_SELECTED_DETUNING"
            noise_class = "model_prediction"
        else:
            noise_scope = (
                "No active noise channel selected; retired Passive L1 completion is "
                "restricted to backend audits (DAG XL)."
            )
            status = "UNAVAILABLE_NO_CURRENT_NOISE_MODEL"
            noise_class = "unavailable"
        return {
            "provenance": "computed",
            "seeded_frequency": view.get("seeded_frequency"),
            "noise": {
                "evidence_class": noise_class, "status": status, "scope": noise_scope,
                "common_cell_loss_pct": (self.params.get("jasperse_loss_pct", 0.0)
                                         if experimental is not None and not matched_selected
                                         and not beta_selected else None),
                "noise_channel": selection.get("selected"),
                **({"microscopic_beta": {key: beta.get(key) for key in (
                    "option", "model_id", "status", "available", "reasons", "rf", "geometry",
                    "exclusions", "fallback_policy")}} if beta_selected else {}),
                "operating_point": noise or None,
                # The NF is already at the detector: GABES applies the
                # after-cell transmission and QE once; SABES must not again.
                "noise_source": source,
                "unavailable_reason": (None if noise.get("available", True)
                                       else noise.get("unavailable_reason")),
                "detection_plane": (source or {}).get("detection_plane"),
                "detector_factors": ("applied once in the GABES NF readout"
                                     if source is not None else None),
            },
            "gain": {
                "basis": gain_point["gain_basis"],
                "reference_model": gain_point.get("model"),
                "evidence_class": ("calibrated_reproduction"
                                   if calibration["applied"] else "mean_field_diagnostic"),
                "calibration_applied": calibration["applied"],
                "calibration_model": calibration["calibration_model"],
                "calibration_status": calibration["status"],
                "profile": calibration.get("profile") if calibration["applied"] else None,
                "calibration_point": (calibration.get("selected_point")
                                      if calibration["applied"] else None),
                "operating_point": gain_point,
            },
        }

    def _current_noise_point(self):
        view = self.observables
        if view is None:
            return None
        return view.get("noise_operating_point") or {}

    @property
    def gain_referred_noise_db(self):
        """Selected model NF in dB, with the legacy diagnostic for old fixtures."""
        if self.raw is None:
            return None
        point = self._current_noise_point()
        if point is not None:
            value = point.get("NF_dB")
            return float(value) if value is not None and np.isfinite(value) else None
        values = self.raw.get("gain_referred_noise_dB")
        if values is None:
            values = self.raw["S_dB"]
        return float(np.asarray(values)[_operating_index(self.raw, self.params)])

    @property
    def noise_factor(self):
        """Linear NF at the selected point, with unavailable values preserved."""
        point = self._current_noise_point()
        if point is not None:
            value = point.get("NF")
            return (float(value) if value is not None and np.isfinite(value)
                    and value > 0.0 else None)
        value = self.gain_referred_noise_db
        return decibel.from_db(value) if value is not None and np.isfinite(value) else None

    @property
    def squeezing_db(self):
        """Backward-compatible alias for :attr:`gain_referred_noise_db`."""
        return self.gain_referred_noise_db

    @property
    def physical_squeezing_db(self):
        """Physical squeezing prediction, intentionally unavailable for now."""
        if self.raw is None:
            return None
        return self.raw.get("physical_squeezing_dB")

    @property
    def validation_level(self):
        """Machine-readable claim level emitted by the seeded-FWM solver."""
        if self.raw is None:
            return None
        return self.raw.get("validation_level")

    @property
    def claim_gate(self):
        """Machine-readable permissions and reasons for physical claims."""
        if self.raw is None:
            return None
        return self.raw.get("claim_gate")

    @property
    def eta(self):
        """External after-cell transmission times QE used in the readout.

        Read from `params`, not from `geometry`: an explicit override (a test
        pinning a detector calibration, say) changes the readout without
        changing what the optics predict. The reported floor follows that input.
        """
        return fwm._detection_efficiency_from_params(self.params)

    @property
    def gain_referred_detection_floor_db(self):
        """Symmetric-loss floor of the algebraic diagnostic, not a noise model."""
        return decibel.power_db_array(max(1.0 - self.eta, 1e-300))

    @property
    def squeezing_floor_db(self):
        """Backward-compatible alias for the gain-referred detection floor."""
        return self.gain_referred_detection_floor_db

    @property
    def eom_shot_noise_only_db(self):
        """Gain diagnostic including shot noise from unwanted EOM modes."""
        if (self.readout is None or self.gain_referred_noise_db is None
                or self.readout.eom_noise.sql_psd_a2_per_hz <= 0.0):
            return None
        return self.readout.eom_noise.shot_noise_only_db(
            self.gain_referred_noise_db)

    @property
    def eom_rin_loaded_noise_db(self):
        """Gain diagnostic including shot noise and classical EOM RIN."""
        if (self.readout is None or self.gain_referred_noise_db is None
                or self.readout.eom_noise.sql_psd_a2_per_hz <= 0.0):
            return None
        return self.readout.eom_noise.rin_loaded_db(self.gain_referred_noise_db)

    @property
    def eom_rin_penalty_db(self):
        if self.eom_rin_loaded_noise_db is None:
            return None
        if self.gain_referred_noise_db > 0.0:
            return None
        return self.readout.eom_noise.rin_penalty_db(
            self.gain_referred_noise_db)

    @property
    def eom_coherent_mixture_noise_db(self):
        """Compatibility alias for :attr:`eom_shot_noise_only_db`."""
        return self.eom_shot_noise_only_db

    @property
    def eom_loaded_noise_db(self):
        """Compatibility alias for :attr:`eom_rin_loaded_noise_db`."""
        return self.eom_rin_loaded_noise_db

    @property
    def eom_noise_penalty_db(self):
        """Compatibility alias for :attr:`eom_rin_penalty_db`."""
        return self.eom_rin_penalty_db

    @property
    def warnings(self):
        parts = list(self.chain.warnings) + list(self.geometry.warnings)
        refused = (self.raw or {}).get("seeded_whole_beam_gain", {}).get("refused")
        if refused:
            parts.append(f"The gain is the plane-wave value: no whole-beam gain ({refused}).")
        if self.readout is not None:
            parts += list(self.readout.warnings)
        return tuple(parts)


def _operating_index(raw, params):
    """Index of the two-photon detuning the modulator is actually set to."""
    axis = np.asarray(raw["probe_axis_GHz"])
    center = fwm.branch_center_GHz(params["opd"], -1)
    return int(np.argmin(np.abs((axis - center) * 1e3 - params["tpd"])))


def to_gabes_params(chain, settings, geometry, *, base=None, quantize=True,
                    **overrides):
    """Build the GABES FWM parameter dict from a source chain and geometry.

    ``probe_uw`` remains the wanted-sideband power for backward compatibility.
    The additional EOM fields store the rest of the cell-plane seed spectrum but
    are not used by the reduced atomic solve. Detector readout applies their RIN.
    """
    params = dict(base if base is not None else fwm.FWMScheme().defaults())
    # The hardware setting supersedes any frequency input from the base model.
    params.pop("f_eom_mhz", None)
    params.pop("lab_tpd_mhz", None)
    wanted_seed_uw = chain.wanted_seed_sideband_power_w * 1e6
    params.update({
        "mode": fwm.MODE_SEEDED,
        "opd": settings.opd_ghz,
        "tpd": settings.internal_delta_mhz,
        "temp_c": settings.cell_temp_c,
        "pump_mw": chain.pump_power_w * 1e3,
        "probe_uw": wanted_seed_uw,
        "seed_wanted_sideband_uw": wanted_seed_uw,
        "eom_residual_carrier_uw": chain.eom_residual_carrier_power_w * 1e6,
        "eom_other_sidebands_uw": chain.eom_other_sidebands_power_w * 1e6,
        "eom_residual_carrier_to_wanted_ratio": (
            chain.eom_residual_carrier_to_wanted_ratio),
        "eom_other_sidebands_to_wanted_ratio": (
            chain.eom_other_sidebands_to_wanted_ratio),
        "eom_seed_spectrum_provenance": chain.seed_spectrum_provenance,
        "eom_seed_spectrum_status": "unsupported",
        "eom_seed_spectrum_application": "unapplied",
        "pump_waist_um": chain.pump_waist_m * 1e6,
        "probe_waist_um": chain.seed_waist_m * 1e6,
        "seeded_angle_deg": settings.crossing_angle_deg,
        "loss_pct": geometry.loss_pct,
        "after_cell_eff_pct": 100.0 - geometry.loss_pct,
        "qe_pct": geometry.qe_pct,
    })
    if ("probe_uw" in overrides and "seed_wanted_sideband_uw" in overrides
            and not np.isclose(
                float(overrides["probe_uw"]),
                float(overrides["seed_wanted_sideband_uw"]),
                rtol=0.0, atol=1e-12)):
        raise ValueError(
            "probe_uw and seed_wanted_sideband_uw must describe the same "
            "wanted EOM sideband power")
    if str(overrides.get(
            "eom_seed_spectrum_status", "unsupported")).strip().lower() \
            != "unsupported":
        raise ValueError(
            "SABES residual EOM modes remain unsupported by the reduced "
            "atomic response")
    if str(overrides.get(
            "eom_seed_spectrum_application", "unapplied")).strip().lower() \
            != "unapplied":
        raise ValueError(
            "SABES EOM residual components must remain unapplied to the "
            "reduced atomic response")
    if "probe_uw" in overrides:
        overrides["seed_wanted_sideband_uw"] = overrides["probe_uw"]
    elif "seed_wanted_sideband_uw" in overrides:
        overrides["probe_uw"] = overrides["seed_wanted_sideband_uw"]
    if "loss_pct" in overrides and "after_cell_eff_pct" not in overrides:
        overrides["after_cell_eff_pct"] = 100.0 - float(overrides["loss_pct"])
    if "f_eom_mhz" in overrides or "lab_tpd_mhz" in overrides:
        # As for a legacy tpd override, change the model point only. Normalize
        # the supplied coordinates together before rounding the internal value.
        params.pop("tpd")
    params = fwm.FWMScheme().normalize_params({**params, **overrides})
    for key in fwm.FWMScheme.retired_squeezing_controls:
        params.pop(key, None)
    params["loss_pct"] = 100.0 - float(params["after_cell_eff_pct"])
    if quantize:
        params = quantize_params(params)

    # Ratios are derived from the exact powers handed to the solver, after any
    # cache-grid quantization, so the bridge ledger and FWM raw audit cannot
    # silently disagree.
    wanted = float(params["probe_uw"])
    params["seed_wanted_sideband_uw"] = wanted
    denominator = wanted if wanted > 0.0 else float("nan")
    params["eom_residual_carrier_to_wanted_ratio"] = (
        float(params["eom_residual_carrier_uw"]) / denominator
        if wanted > 0.0 else float("inf"))
    params["eom_other_sidebands_to_wanted_ratio"] = (
        float(params["eom_other_sidebands_uw"]) / denominator
        if wanted > 0.0 else float("inf"))
    return params


def beam_shape_left_out(chain):
    """What the chain knows about the beams at the cell and the solver does not get.

    Nothing is changed by this record. The amplifier M^2 (``ta_m2_out``) sets the
    power into the fibre and ends there: the collimator behind a single-mode fibre
    starts a new mode with M^2 1, so it reaches no radius at the cell.
    """
    def shape(mode):
        return dict(radius_m=float(mode.radius_m), inverse_curvature_per_m=float((1/mode.q).real),
                    m2=float(mode.m2))
    return dict(plane="nominal cell centre", pump=shape(chain.pump.mode), seed=shape(chain.seed.mode),
                passed_to_solver=("radius_m",),
                amplifier_m2="acts on the power into the fibre only; no radius at the cell depends on it")


def noise_observables(raw, params):
    """Resolve FWM-selected gains and NF without figures or the cell-loss audit."""
    if "raman_center_minus_GHz" not in raw:
        return {}
    return fwm.seeded_operating_readout(raw, params)


def uses_whole_beam(params):
    """Whether the selected point takes the gain of the whole beams (24-level atoms)."""
    return (params.get("seeded_gain_model") == fwm.SEEDED_GAIN_ZEEMAN24
            and not params.get("experimental_gain_calibration", False)
            and params["pump_mw"] > 0.0 and params["probe_uw"] > 0.0)


def solve_key(params, scheme=None):
    """Cache key for the heavy solve: the recompute knobs and nothing else.

    Keyed on the *derived* parameters rather than the lab settings, so a knob
    that does not change what reaches the cell -- a detection lens, an iris, a
    trim angle whose effect the grid rounds away -- is a cache hit and the
    readout updates instantly.
    """
    scheme = scheme or fwm.FWMScheme()
    # Explicit legacy FWM tier overrides still affect the solver implementation.
    keys = set(scheme.recompute_keys()) | {"mode", "resolution"} | set(SOLVE_AUDIT_KEYS)
    return tuple(sorted((k, v) for k, v in params.items() if k in keys))


def run(settings=None, calibration=None, detection=None, *,
        layout=None, solve=True, scheme=None, **param_overrides):
    """Full pipeline: source chain -> geometry -> GABES solve -> detector readout.

    `solve=False` stops after the parameter dict, which is the cheap path the UI
    uses when only optics knobs moved: beam sizes, purity and the power budget
    all update without touching the Bloch solve.
    """
    settings = settings or SetupSettings()
    calibration = calibration or default_calibration()
    detection = detection or DetectionSettings()
    scheme = scheme or fwm.FWMScheme()

    chain = build_source_chain(settings, calibration)
    calibration_length_mm = calibration.value("cell_length_mm")
    cell_mm = float(param_overrides.pop("cell_mm", calibration_length_mm))
    if cell_mm != calibration_length_mm:
        calibration = calibration.with_value("cell_length_mm", cell_mm)
    geom = detection_module.geometry(chain, settings, detection, calibration,
                                     layout=layout)
    params = to_gabes_params(chain, settings, geom, cell_mm=cell_mm, **param_overrides)
    if not solve:
        return SabesResult(settings=settings, chain=chain, geometry=geom,
                           params=params)

    raw = scheme.compute(params)
    if uses_whole_beam(params) and "seeded_gain_reference" in raw:
        from .beam_picture import operating_gain      # it builds on this module
        raw = dict(raw, seeded_whole_beam_gain=operating_gain(chain, params))
    observables = noise_observables(raw, params)
    result = SabesResult(settings=settings, chain=chain, geometry=geom,
                         params=params, raw=raw, observables=observables)
    read = detection_module.readout(geom, chain, result.gains, settings,
                                    detection, calibration)
    return replace(result, readout=read)


def derived_table(result):
    """Primary setting -> derived GABES quantity, for the UI's trust panel.

    Showing both columns side by side is what lets a SABES number be checked
    against a hand-driven GABES run instead of being taken on faith.
    """
    settings, params, chain = result.settings, result.params, result.chain
    lab_tpd = RB85_D1_SEEDED_MAP.lab_tpd_mhz_from_delta_mhz(params["tpd"]) or 0.0
    return (
        ("Signal generator", f"{settings.f_eom_mhz:.6f} MHz",
         "Lab TPD", f"{lab_tpd:+.3f} MHz"),
        ("Split HWP", f"{settings.hwp_split_deg:.3f}°",
         "Pump power", f"{params['pump_mw']:.1f} mW"),
        ("Seed trim HWP", f"{settings.seed_trim_hwp_deg:.3f}°",
         "Seed power", f"{params['probe_uw']:.2f} µW"),
        ("Pump telescope",
         f"f{settings.pump_telescope_f1_mm:.0f}→f{settings.pump_telescope_f2_mm:.0f}",
         "Pump waist", f"{params['pump_waist_um']:.0f} µm"),
        ("Seed telescope",
         f"f{settings.seed_telescope_f1_mm:.0f}→f{settings.seed_telescope_f2_mm:.0f}",
         "Seed waist", f"{params['probe_waist_um']:.0f} µm"),
        ("D-mirror separation", f"{settings.dmirror_separation_mm:.2f} mm",
         "Crossing angle", f"{params['seeded_angle_deg']:.3f}°"),
        ("Post-cell optics",
         f"{result.geometry.optics_transmission * 100:.2f} % transmitted",
         "Loss after cell", f"{params['loss_pct']:.2f} %"),
        ("Photodiode", "Hamamatsu S3883",
         "Detector QE", f"{params['qe_pct']:.2f} %"),
        ("Etalon chain",
         f"{sum(1 for s in chain.stages if s.name.startswith('etalon'))} stages",
         "Carrier : seed (solver grid)",
         f"{params['eom_residual_carrier_to_wanted_ratio'] * 100:.3g} %"),
        ("EOM spectrum provenance", params["eom_seed_spectrum_provenance"],
         "Atomic carrier application",
         f"{params['eom_seed_spectrum_application']} "
         f"({params['eom_seed_spectrum_status']})"),
        ("Unwanted-mode noise",
         (f"effective RIN {result.readout.eom_noise.rin_db_per_hz:.1f} dBc/Hz"
          if result.readout is not None else "effective RIN at readout"),
         "Balanced-detector application",
         ("applied at detector" if result.readout is not None
          else "applied after solve")),
    )


def sa_bench_reference(result, detection=None, calibration=None, *,
                       bypass_available_w=None, weight=1.0):
    """Build an SA02 SAReferenceBudget from a SabesResult without any Bloch solve."""
    detection = detection or DetectionSettings()
    calibration = calibration or default_calibration()
    if result.readout is None:
        from gabes import spectrum_analyzer as sa
        white, quadratic = BalancedPhotodetector.from_calibration(
            calibration, detection).amplifier_noise_coefficients
        return sa.compute_reference_budget(
            sa.ArmOperatingState("probe", 0.0, optical_power_w=0.0),
            sa.ArmOperatingState("conjugate", 0.0, optical_power_w=0.0),
            electronic_dark_psd_a2_per_hz=white,
            electronic_dark_quadratic_a2_per_hz3=quadratic,
            weight=weight,
            mode="dark",
            plane="photodiode_current",
            bypass_available_w=bypass_available_w,
        )
    return detection_module.bench_reference_from_readout(
        result.readout, result.geometry, detection, calibration,
        bypass_available_w=bypass_available_w, weight=weight)


def paper_reference_params(scheme=None):
    """The seeded-FWM defaults, for checking the bridge plumbing."""
    return dict((scheme or fwm.FWMScheme()).defaults())
