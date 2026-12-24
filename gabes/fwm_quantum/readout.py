"""Conditional seeded reduced-cell gain and bright intensity-difference readout.

Uses a single declared atomic model for coherent transfer and sideband noise.
No experimental badge, power/Rabi calibration, Doppler or depletion is supplied.
"""

from dataclasses import dataclass

import numpy as np

from ..constants import HBAR, MASS_85RB, thermal_speed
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


# A13: the conditional thermal (velocity-resolved) option of the beta readout
# at one selected point. Geometry is validated before any solve; no selector
# and no default use this.

GEOMETRY_NOT_CLOSED = "GEOMETRY_NOT_CLOSED"
NOT_CONVERGED = "NOT_CONVERGED"
ZERO_DOPPLER_WIDTH = "zero Doppler width: one class at v=0 (exact single-velocity limit)"
THERMAL_GAIN_RTOL = 1e-3
THERMAL_DB_ATOL = 0.01

# How a noncollinear pump-seed angle is treated. The default refuses it.
NONCOLLINEAR_REFUSE = "refuse"
NONCOLLINEAR_AXIAL_SPLIT = "axial_split"
NONCOLLINEAR_POLICIES = (NONCOLLINEAR_REFUSE, NONCOLLINEAR_AXIAL_SPLIT)
AXIAL_SPLIT_UNRESOLVED = "AXIAL_SPLIT_UNRESOLVED"
# A declared conjugate angle may differ from the recoil angle by the k_p/k_c
# ratio (about 1.5e-5 relative), not by an independent choice.
RECOIL_ANGLE_RTOL = 1e-3


def longitudinal_maxwell_quadrature(temperature_K, order, *, cutoff_sigma=5.0):
    """Velocity classes along z for collinear carriers; vx, vy integrated out.

    ``temperature_K == 0`` declares zero Doppler width (one class at rest).
    """
    from ..doppler import maxwell_legendre_grid
    from .kinetic import VelocityQuadrature

    temperature = float(temperature_K)
    if not np.isfinite(temperature) or temperature < 0:
        raise ValueError("finite nonnegative kinetic temperature required")
    if temperature == 0:
        return VelocityQuadrature(np.zeros((1, 3)), np.ones(1), ZERO_DOPPLER_WIDTH, 0.0, (0, 1))
    if isinstance(order, bool) or int(order) != order or order < 2:
        raise ValueError("integer quadrature order >= 2 required")
    vz, weights = maxwell_legendre_grid(temperature, order=int(order), cutoff_sigma=cutoff_sigma)
    from math import erf, sqrt
    return VelocityQuadrature(np.column_stack([np.zeros(len(vz)), np.zeros(len(vz)), vz]),
                              weights/weights.sum(),
                              f"Maxwell vz, Gauss-Legendre order {int(order)}, cutoff {cutoff_sigma:g} sigma; "
                              "vx, vy integrated for collinear carriers",
                              1-erf(float(cutoff_sigma)/sqrt(2)), (0, 1))


def _thermal_summary(result):
    record = result["spectrum"].detection_record()
    return {"probe_power_gain": result["probe_power_gain"],
            "conjugate_power_gain": result["conjugate_power_gain"],
            "quantum_db": record["quantum_db"]}


def _thermal_change(first, second, names, gain_rtol, db_atol):
    """Largest relative gain change and dB change between two solved cells."""
    a, b = _thermal_summary(first), _thermal_summary(second)
    gain_change = max(abs(a[k]-b[k])/max(abs(b[k]), np.finfo(float).tiny)
                      for k in ("probe_power_gain", "conjugate_power_gain"))
    db_change = float(np.max(np.abs(np.subtract(a["quantum_db"], b["quantum_db"]))))
    return {names[0]: a, names[1]: b, "max_gain_relative_change": gain_change,
            "max_quantum_db_change": db_change,
            "passed": bool(gain_change <= gain_rtol and db_change <= db_atol)}


def selected_point_thermal_detection(inputs, detector, *, temperature_K, order=16,
                                     refined_order=None, probe_angle_rad=0.0,
                                     conjugate_angle_rad=0.0, convention="uniform-zeeman-rms",
                                     unsupported=(), seed_brightness_min=SEED_BRIGHTNESS_MIN,
                                     gain_rtol=THERMAL_GAIN_RTOL, db_atol=THERMAL_DB_ATOL,
                                     noncollinear=NONCOLLINEAR_REFUSE, transverse_order=8):
    """Thermal (Doppler-resolved) beta detection at one point, or the reason it is refused.

    Order of checks, none of which solves anything: the A11 contract (other
    unsupported inputs), a scalar mismatch combined with explicit wavevectors,
    then vector momentum closure of the declared vacuum beams. A noncollinear
    or otherwise unclosed geometry is refused with its mismatch; it is never
    replaced by a collinear solve. Then the pump-state thermal cell
    (:func:`gabes.fwm_quantum.kinetic.thermal_pump_cell`) is solved at
    ``order`` and ``refined_order`` (default ``2*order``) velocity classes;
    independent class covariances are summed (never amplitudes). The point is
    refused (``NOT_CONVERGED``) unless both gains agree to ``gain_rtol`` and
    the quantum dB to ``db_atol``. Values are those of the refined grid.

    ``noncollinear="axial_split"`` accepts a pump-seed angle. The conjugate
    direction follows transverse momentum, the axial mismatch goes to the
    Maxwell phase (:func:`gabes.fwm_quantum.noncollinear.axial_split`)
    and the transverse Raman Doppler shift stays in the atoms, so velocities are
    resolved along x and z (``transverse_order`` nodes along x, refined with z).
    The choice of the wavevector that absorbs the mismatch is an approximation
    of the size of the loop Doppler shift: both choices are solved on the coarse
    grid and the point is refused (``AXIAL_SPLIT_UNRESOLVED``) if they differ by
    more than the same tolerances.
    """
    from types import SimpleNamespace

    from .inputs import ReducedPowerInputs, beta_contract, signed_rf_axis
    from .kinetic import CarrierGeometry, VelocityQuadrature, thermal_pump_cell
    from .noncollinear import axial_split, crossed_pump_cell, vacuum_recoil_pair

    if not isinstance(inputs, ReducedPowerInputs):
        raise TypeError("ReducedPowerInputs required")
    if noncollinear not in NONCOLLINEAR_POLICIES:
        raise ValueError(f"noncollinear must be one of {NONCOLLINEAR_POLICIES}")
    threshold = float(seed_brightness_min)
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("finite positive seed brightness threshold required")
    temperature = float(temperature_K)
    analysis_axis = signed_rf_axis(detector.analysis_axis.frequency_hz)
    contract = beta_contract(inputs, analysis_axis, detector, convention=convention,
                             unsupported=unsupported)
    base = {"contract": contract, "option": "thermal (velocity-resolved pump-state cell)",
            "selector": "none (opt-in function; not a product default)",
            "temperature_K": temperature,
            "assumption_overrides": {
                "single velocity class; no Doppler or thermal average":
                    "independent ballistic velocity classes along z (Maxwell), covariances summed"},
            "seed_condition": {"conjugate_input": "vacuum", "seed_power_W": inputs.seed_power_W,
                               "seed_phase_rad": inputs.seed_phase_rad, "threshold": threshold},
            "experimental_validation": False}
    if contract["status"] != "CONTRACT_COMPLETE":
        return {**base, "available": False, "status": UNSUPPORTED_INPUTS,
                "reasons": sorted(contract["unsupported_controls"])}
    if inputs.phase_mismatch_rad_m != 0:
        return {**base, "available": False, "status": UNSUPPORTED_INPUTS,
                "reasons": ["scalar_mismatch_with_explicit_wavevectors"]}
    geometry = CarrierGeometry.vacuum_beams(inputs, probe_angle_rad=probe_angle_rad,
                                            conjugate_angle_rad=conjugate_angle_rad)
    closure = geometry.closure_audit(temperature_K=temperature if temperature > 0 else None,
                                     length_m=inputs.length_m)
    base["geometry"] = {"probe_angle_rad": float(probe_angle_rad),
                        "conjugate_angle_rad": float(conjugate_angle_rad), "closure": closure}
    split_geometry = None
    if not closure["passed"] and noncollinear == NONCOLLINEAR_AXIAL_SPLIT:
        geometry = vacuum_recoil_pair(inputs, probe_angle_rad=probe_angle_rad)
        _, kp, kc = geometry.wavevectors_rad_m
        recoil = float(np.arctan2(kc[0], kc[2]))
        if abs(float(conjugate_angle_rad)-recoil) > RECOIL_ANGLE_RTOL*max(abs(recoil), 1e-12):
            return {**base, "available": False, "status": GEOMETRY_NOT_CLOSED,
                    "reasons": ["the declared conjugate angle violates transverse momentum balance"]}
        closure = geometry.closure_audit(temperature_K=temperature if temperature > 0 else None,
                                         length_m=inputs.length_m)
        split_geometry, _ = axial_split(geometry, absorb="probe")
        geometry, axial = axial_split(geometry, absorb="conjugate")
        base["geometry"].update(
            closure=closure, policy=noncollinear, recoil_conjugate_angle_rad=recoil,
            axial_mismatch_in_maxwell_rad_m=axial,
            transverse_raman_doppler_rms_rad_s=(
                abs(float(kp[0]))*float(thermal_speed(temperature, MASS_85RB)) if temperature > 0 else 0.0))
        base["assumption_overrides"]["single velocity class; no Doppler or thermal average"] = (
            "independent ballistic velocity classes along x and z (Maxwell), covariances summed")
    elif not closure["passed"]:
        return {**base, "available": False, "status": GEOMETRY_NOT_CLOSED,
                "reasons": ["noncollinear_geometry: vector momentum closure fails; "
                            "no collinear substitute is solved"]}
    if refined_order is None:
        refined_order = 2*int(order)

    def quadrature_at(n):
        if split_geometry is None or temperature == 0:
            return longitudinal_maxwell_quadrature(temperature, n)
        across = max(2, int(round(transverse_order*n/order)))
        return VelocityQuadrature.maxwell_xz(temperature, longitudinal_order=n, transverse_order=across)

    def cell_at(triad, n):
        if split_geometry is None:
            return thermal_pump_cell(inputs, triad, quadrature_at(n), detector, convention=convention)
        return crossed_pump_cell(inputs, triad, quadrature_at(n), detector,
                                 axial_mismatch_rad_m=axial, convention=convention)

    grids, runs = [], []
    for n in ((1,) if temperature == 0 else (order, refined_order)):
        quadrature = quadrature_at(n)
        grids.append({"order": int(n), "classes": len(quadrature.probabilities),
                      "omitted_probability": quadrature.omitted_probability,
                      "source": quadrature.source})
        runs.append(cell_at(geometry, n))
    final = runs[-1]
    convergence = {"grids": grids, "gain_rtol": gain_rtol, "db_atol": db_atol}
    if len(runs) == 2:
        convergence.update(_thermal_change(runs[0], runs[1], ("coarse", "refined"), gain_rtol, db_atol))
    else:
        convergence.update(passed=True, note="single exact class; no refinement needed")
    base["convergence"] = convergence
    if not convergence["passed"]:
        return {**base, "available": False, "status": NOT_CONVERGED,
                "reasons": ["velocity refinement changed gains or noise beyond tolerance"]}
    if split_geometry is not None:
        check = _thermal_change(cell_at(split_geometry, grids[0]["order"]), runs[0],
                                ("absorbed_by_probe", "absorbed_by_conjugate"), gain_rtol, db_atol)
        base["geometry"]["axial_split_check"] = check
        if not check["passed"]:
            return {**base, "available": False, "status": AXIAL_SPLIT_UNRESOLVED,
                    "reasons": ["the loop Doppler shift is not small: the two axial splits disagree"]}
    brightness = seed_brightness(
        SimpleNamespace(main_transfer=final["transfer"],
                        output_carrier_amplitudes_sqrt_flux=final["output_carriers_sqrt_flux"]),
        analysis_axis)
    base["seed_condition"].update(brightness)
    if min(brightness["ratio"]) < threshold:
        return {**base, "available": False, "status": SEED_NOT_BRIGHT,
                "reasons": ["seed carrier not bright against spontaneous photons in the band"]}
    return {**base, "available": True, "status": DETECTED_AT_SELECTED_POINT,
            "detection": final["spectrum"].detection_record(),
            "probe_power_gain": final["probe_power_gain"],
            "conjugate_power_gain": final["conjugate_power_gain"],
            "output_coherent_powers_W": final["output_powers_W"].tolist(),
            "velocity_classes": grids[-1]["classes"],
            "class_commutator_relative_residual":
                final["local"]["maximum_class_commutator_relative_residual"],
            "transfer_commutator_relative_residual":
                final["transfer"].audit()["maximum_commutator_relative_residual"],
            "minimum_channel_cp_eigenvalue": final["minimum_channel_cp_eigenvalue"],
            "scope": final["scope"]}
