"""Conditional seeded reduced-cell gain and bright intensity-difference readout.

Uses a single declared atomic model for coherent transfer and sideband noise.
No experimental badge, power/Rabi calibration, Doppler or depletion is supplied.
"""

from dataclasses import dataclass

import numpy as np

from ..constants import HBAR
from ..quantum.contracts import readonly_array
from ..quantum.readout import (
    IntensityDifferenceSpectrum, coherent_carrier_output, intensity_difference_spectrum,
)
from ..quantum.sidebands import SIDEBAND_MODES, SidebandChannels, sideband_channels
from ..quantum.traveling import NambuTransfer, constant_segment
from .field import reduced_field_pair


@dataclass(frozen=True)
class ReducedSeededReadout:
    main_transfer: NambuTransfer
    companion_transfer: NambuTransfer
    sidebands: SidebandChannels
    output_carrier_amplitudes_sqrt_flux: np.ndarray
    output_coherent_powers_W: np.ndarray
    probe_power_gain: float
    conjugate_photon_flux_gain: float
    conjugate_power_gain: float
    spectrum: IntensityDifferenceSpectrum

    def __post_init__(self):
        object.__setattr__(self, "output_carrier_amplitudes_sqrt_flux",
                           readonly_array(self.output_carrier_amplitudes_sqrt_flux))
        object.__setattr__(self, "output_coherent_powers_W", readonly_array(self.output_coherent_powers_W, real=True))


def reduced_seeded_readout(atom, detunings, analysis_axis, detector, *, number_density_m3,
                          uniform_area_m2, optical_omega_rad_s, effective_dipole_C_m,
                          length_m, seed_power_W, seed_phase_rad=0., phase_mismatch_rad_m=0.,
                          transition_scales=None):
    """Joint coherent gains and conditional linearized S_minus, with one seeded input.

    The RF axis must contain zero and both signs of every detector frequency.
    Mean powers omit spontaneous photons; bright-carrier dominance and weak
    atomic back-action must be checked before interpreting this as experiment.
    """
    power, phase = float(seed_power_W), float(seed_phase_rad)
    if not np.isfinite([power, phase]).all() or power <= 0:
        raise ValueError("positive seed power and finite seed phase required")
    omega = readonly_array(optical_omega_rad_s, real=True)
    pair = reduced_field_pair(atom, detunings, analysis_axis, number_density_m3=number_density_m3,
                               uniform_area_m2=uniform_area_m2, optical_omega_rad_s=omega,
                               effective_dipole_C_m=effective_dipole_C_m,
                               phase_mismatch_rad_m=phase_mismatch_rad_m,
                               transition_scales=transition_scales)
    main, companion = constant_segment(pair.main, length_m), constant_segment(pair.companion, length_m)
    seed_flux = power/(HBAR*omega[0])
    beta = coherent_carrier_output(main, analysis_axis, [np.sqrt(seed_flux)*np.exp(1j*phase), 0.])
    state = sideband_channels(main, companion, analysis_axis)
    result = intensity_difference_spectrum(state.vacuum_covariances(), beta, detector,
                                           mode_labels=SIDEBAND_MODES, analysis_axis=state.analysis_axis)
    flux = np.abs(beta)**2
    powers = HBAR*omega*flux
    return ReducedSeededReadout(main, companion, state, beta, powers,
                                float(powers[0]/power), float(flux[1]/seed_flux),
                                float(powers[1]/power), result)


# A12: the opt-in microscopic (beta) readout connected to the detected quantity
# at one selected operating point. No selector and no default use this.

DETECTED_AT_SELECTED_POINT = "DETECTED_AT_SELECTED_POINT"
UNSUPPORTED_INPUTS = "UNSUPPORTED_INPUTS"
SEED_NOT_BRIGHT = "SEED_NOT_BRIGHT"
SEED_BRIGHTNESS_MIN = 1e3


def seed_brightness(readout, analysis_axis):
    """Carrier flux over the spontaneous photon flux within the detector band.

    Per arm: output carrier flux [s^-1] divided by the largest vacuum-input
    output photon density [s^-1 Hz^-1] on the signed axis times the full band
    2*f_max. Infinite where no spontaneous photons exist (empty medium). This
    is the declared condition for the bright-carrier linearization.
    """
    greater, lesser = readout.main_transfer.vacuum_output()
    photons = np.stack((np.real(lesser[:, 0, 0]), np.real(greater[:, 1, 1])), axis=-1)
    density = np.max(np.maximum(photons, 0.0), axis=0)
    band = 2*float(np.max(np.abs(analysis_axis.frequency_hz)))
    carrier = np.abs(np.asarray(readout.output_carrier_amplitudes_sqrt_flux))**2
    ratio = np.full(2, np.inf)
    np.divide(carrier, density*band, out=ratio, where=density*band > 0)
    return {"ratio": ratio.tolist(), "carrier_flux_s_inverse": carrier.tolist(),
            "spontaneous_density_per_s_Hz": density.tolist(), "band_hz": band}


def selected_point_detection(inputs, detector, *, convention="uniform-zeeman-rms",
                             geometry_angle_deg=0.0, unsupported=(),
                             seed_brightness_min=SEED_BRIGHTNESS_MIN):
    """Detected intensity-difference noise of the beta model at one point.

    Builds the A11 contract on the signed axis of ``detector``; any unsupported
    input refuses the point with its reasons. Otherwise solves the reduced
    model once and reports, at the detector plane, the quantum, SQL and
    electronics PSDs, their ratios, gains, carrier fluxes, the covariance
    uncertainty minimum, the readout commutator, the transfer audits and the
    seed brightness per arm. A seed below ``seed_brightness_min`` refuses the
    point: the linearized readout would not hold.
    """
    from .inputs import ReducedPowerInputs, beta_contract, power_normalized_readout, signed_rf_axis

    if not isinstance(inputs, ReducedPowerInputs):
        raise TypeError("ReducedPowerInputs required")
    threshold = float(seed_brightness_min)
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("finite positive seed brightness threshold required")
    analysis_axis = signed_rf_axis(detector.analysis_axis.frequency_hz)
    contract = beta_contract(inputs, analysis_axis, detector, convention=convention,
                             geometry_angle_deg=geometry_angle_deg, unsupported=unsupported)
    base = {"contract": contract, "selector": "none (opt-in function; not a product default)",
            "seed_condition": {"conjugate_input": "vacuum", "seed_power_W": inputs.seed_power_W,
                               "seed_phase_rad": inputs.seed_phase_rad, "threshold": threshold}}
    if contract["status"] != "CONTRACT_COMPLETE":
        return {**base, "available": False, "status": UNSUPPORTED_INPUTS,
                "reasons": sorted(contract["unsupported_controls"])}
    readout = power_normalized_readout(inputs, analysis_axis, detector, convention=convention)
    brightness = seed_brightness(readout, analysis_axis)
    base["seed_condition"].update(brightness)
    if min(brightness["ratio"]) < threshold:
        return {**base, "available": False, "status": SEED_NOT_BRIGHT,
                "reasons": ["seed carrier not bright against spontaneous photons in the band"]}
    audits = {name: transfer.audit()["maximum_commutator_relative_residual"]
              for name, transfer in (("main", readout.main_transfer),
                                     ("companion", readout.companion_transfer))}
    return {**base, "available": True, "status": DETECTED_AT_SELECTED_POINT,
            "detection": readout.spectrum.detection_record(),
            "probe_power_gain": readout.probe_power_gain,
            "conjugate_power_gain": readout.conjugate_power_gain,
            "conjugate_photon_flux_gain": readout.conjugate_photon_flux_gain,
            "output_coherent_powers_W": readout.output_coherent_powers_W.tolist(),
            "transfer_commutator_relative_residual": audits,
            "experimental_validation": False}


def inputs_from_beta_contract(contract):
    """Rebuild the consumed ``ReducedPowerInputs`` from an A11 contract record."""
    from .inputs import INPUT_UNITS, ReducedPowerInputs

    data = contract["data_inputs"]
    for key, unit in INPUT_UNITS.items():
        if data[key]["unit"] != unit:
            raise ValueError(f"{key}: contract unit {data[key]['unit']} is not {unit}")
    return ReducedPowerInputs(**{key: data[key]["value"] for key in INPUT_UNITS})
