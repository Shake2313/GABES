"""FWM gain calibration, noise and selected-point readout."""
from .. import fwm
from ...fwm_gain_calibration import (
    MODEL_LAB_CURRENT, MODEL_ZEEMAN, normalize_model, calibrate_spectrum as calibrate_experimental_gain, evaluate as
    evaluate_experimental_gain,
)
from .frequency import resolve_frequency_params, seeded_frequency
from .common import (
    FIDELITY_BALANCED, FIDELITY_FAST, FIDELITY_ULTRA, NOISE_CONSTANT, NOISE_GAIN_PROPORTIONAL,
    PUMP_OVERLAP_EXCLUSION_MHZ,
    RESPONSE_GRID, RESPONSE_POLE, SEEDED_POST_CELL_LOSS_PCT,
    SEEDED_GAIN_LUMPED, SEEDED_GAIN_ZEEMAN24, SEEDED_GAIN_MODELS,
    SQUEEZING_INTENSITY_DIFFERENCE, SQUEEZING_QUADRATURE_PHASE,
)
from ...fwm_experiment_noise import (
    GAIN_SOURCE_CALIBRATED, GAIN_SOURCE_LUMPED, GAIN_SOURCE_ZEEMAN24,
    UNAVAILABLE_OUTSIDE_GAIN_AXIS, _external_efficiency_inputs, noise_source_descriptor,
    point_unavailable_reason, row_status_counts, withhold_invalid_rows,
)
from ... import constants, fwm_measured_gain, observables
from ... import model_transition
import functools
import json
import numpy as np


def _measured_gain_context(raw, seed_input_assumption=""):
    """Use solved physical metadata, not fitted/capped gain, to gate a profile."""
    return {
        "D_GHz": raw.get("D_GHz"), "T": raw.get("temperature_K"),
        "P_pump": raw.get("input_pump_power_W"),
        "P_probe": raw.get("input_seed_power_W"),
        "w_pump": raw.get("w_pump_m"), "w_probe": raw.get("w_probe_m"),
        "L": raw.get("cell_length_m"),
        "pump_probe_angle_deg": raw.get("pump_probe_angle_deg"),
        "branch": raw.get("branch"),
        "seed_input_assumption": seed_input_assumption,
        "legacy_gain_calibration_fixture": raw.get("gain_closure", {}).get(
            "historical_fixture_requested", False),
    }


def _measured_gain_rf_roundoff(eom_mhz):
    """Normalize only machine roundoff at the two measured RF endpoints."""
    eom = np.asarray(eom_mhz, dtype=float)
    for boundary in fwm_measured_gain.EOM_SUPPORT_MHZ:
        eom = np.where(np.abs(eom-boundary) <= 16*np.spacing(boundary),
                       boundary, eom)
    return eom


def _measured_gain_reference_readout(raw, *, enabled=False,
                                      seed_input_assumption="",
                                      selected_delta_mhz=None,
                                      requested_branch=None):
    """Separate measured detector-reference ratios from the atomic transfer.

    The scalar operating point is evaluated directly at its RF frequency;
    neither cached display-grid interpolation nor atomic gains set this reference.
    All out-of-support or unmatched-context values remain unavailable.
    """
    context = _measured_gain_context(raw, seed_input_assumption)
    if requested_branch is not None:
        context["branch"] = requested_branch
    result = fwm_measured_gain.context_eligibility(context, enabled=enabled)
    result["seed_input_assumption"] = seed_input_assumption
    result["context"] = context
    center = raw.get("raman_center_minus_GHz")
    if center is None:
        from .seeded import branch_center_GHz

        center = branch_center_GHz(raw.get("D_GHz", np.nan), -1)
    delta = (np.asarray(raw["probe_axis_GHz"], dtype=float)-center)*1e3
    eom = _measured_gain_rf_roundoff(
        fwm_measured_gain.eom_mhz_from_internal_delta(delta))
    active = bool(result["applied"])
    if active:
        curve = fwm_measured_gain.reference_curve(eom)
        within = np.asarray(curve["within_support"], dtype=bool)
    else:
        lo_eom, hi_eom = fwm_measured_gain.EOM_SUPPORT_MHZ
        within = np.isfinite(eom) & (eom >= lo_eom) & (eom <= hi_eom)
    result.update(eom_MHz=eom, internal_delta_mhz=delta, within_support=within)
    for key in ("measured_gain_probe", "measured_gain_conjugate"):
        result[key] = (np.asarray(curve[key], dtype=float) if active
                       else np.full(eom.shape, np.nan))
    result["context_applied"] = active
    result["applied"] = bool(active and np.any(within))
    if active and not np.any(within):
        result["status"] = "OUTSIDE_RF_SUPPORT"
    if selected_delta_mhz is not None:
        selected_eom = float(_measured_gain_rf_roundoff(
            fwm_measured_gain.eom_mhz_from_internal_delta(selected_delta_mhz)))
        if active:
            selected = fwm_measured_gain.reference_curve(selected_eom)
            inside = bool(selected["within_support"])
        else:
            lo_eom, hi_eom = fwm_measured_gain.EOM_SUPPORT_MHZ
            inside = bool(np.isfinite(selected_eom) and lo_eom <= selected_eom <= hi_eom)
        available = bool(active and inside)
        point = {
            "eom_MHz": selected_eom,
            "internal_delta_mhz": float(selected_delta_mhz),
            "available": available, "within_support": inside,
            "status": (result["status"] if not active else
                       str(selected["status"]) if inside else "OUTSIDE_RF_SUPPORT"),
        }
        for key in ("measured_gain_probe", "measured_gain_conjugate"):
            point[key] = float(selected[key]) if available else float("nan")
        result["selected_point"] = point
    return result


BETA_DEFAULT_CONVENTION = "uniform-zeeman-rms"


def microscopic_beta_contract(raw, params, rf_frequencies_hz, *,
                              convention=BETA_DEFAULT_CONVENTION, detector=None):
    """Map a solved FWM result to the opt-in microscopic (beta) input contract.

    Contract only: no beta solve, selector or default. SI conversions use the
    solved physical metadata (W, m, m^-3, rad/s); the selected detunings use
    2 pi x D [GHz] x 1e9 and 2 pi x delta [MHz] x 1e6 as declared inputs, where
    delta = params["tpd"] is the GABES internal two-photon detuning. The lab
    TPD has the opposite sign (lab TPD = f_EOM - nu_HF = -delta); the contract
    records both in ``two_photon_sign`` and never flips the consumed value. The
    detector is the product's after-cell transmission x QE on both arms with
    a flat unit response and no electronics, or the given ``detector``, a
    DetectorResponse on the same RF axis. Product controls without a beta
    counterpart are listed as unsupported, never mapped.
    """
    from ...fwm_quantum.inputs import ReducedPowerInputs, beta_contract, signed_rf_axis
    from ...quantum.contracts import AnalysisFrequencyAxis

    params = resolve_frequency_params(params)
    frequency = seeded_frequency(params)
    delta_mhz = frequency["internal_delta_mhz"]
    detector_axis = AnalysisFrequencyAxis.from_hz(np.sort(np.asarray(rf_frequencies_hz, float)))
    analysis_axis = signed_rf_axis(rf_frequencies_hz)
    given = detector is not None
    detector = _beta_detector(params, detector_axis, detector)
    inputs = ReducedPowerInputs(
        pump_power_W=raw["input_pump_power_W"], pump_waist_m=raw["w_pump_m"],
        number_density_m3=raw["N_atoms"],
        uniform_area_m2=float(observables.gaussian_mode_area(raw["w_probe_m"])),
        length_m=raw["cell_length_m"], seed_power_W=raw["input_seed_power_W"],
        one_photon_rad_s=2*np.pi*float(raw["D_GHz"])*1e9,
        two_photon_rad_s=2*np.pi*delta_mhz*1e6,
        transit_rate_s_inverse=raw.get("transit_reset_rate_rad_s", constants.GAMMA_GG))
    unsupported = []
    if float(params.get("seed_classical_rin_scaled", 0.0)) != 0.0:
        unsupported.append("seed_classical_rin")
    if params.get("experimental_gain_calibration", False):
        unsupported.append("empirical_gain_calibration")
    if params.get("seeded_gain_model") == SEEDED_GAIN_ZEEMAN24:
        unsupported.append("zeeman24_gains")
    if float(params.get("jasperse_loss_pct", 0.0)) != 0.0:
        unsupported.append("jasperse_common_loss")
    scales = [raw.get(key, 1.0) for key in (
        "line_strength_residual", "mode_overlap_penalty", "polarization_penalty",
        "zeeman_participation_penalty")]
    if any(float(value) != 1.0 for value in scales):
        unsupported.append("product_line_strength_residual")
    contract = beta_contract(inputs, analysis_axis, detector, convention=convention,
                             geometry_angle_deg=float(raw.get("pump_probe_angle_deg", 0.0)),
                             unsupported=unsupported)
    contract["product_mapping"] = {
        "pump_power_W": "solved input pump power", "pump_waist_m": "solved pump 1/e^2 radius",
        "number_density_m3": "solved density N_atoms",
        "uniform_area_m2": "pi w_probe^2 / 2 of the solved probe radius",
        "length_m": "solved cell length", "seed_power_W": "solved input seed power",
        "one_photon_rad_s": "2 pi x D [GHz] x 1e9",
        "two_photon_rad_s": ("2 pi x delta [MHz] x 1e6, delta = params['tpd'] (GABES internal "
                             "two-photon detuning; lab TPD = -delta)"),
        "transit_rate_s_inverse": "solved transit reset rate (rad/s value used as s^-1)",
        "phase_mismatch_rad_m": "not mapped: 0 (product mismatch belongs to its own geometry)",
        "seed_phase_rad": "not mapped: 0 (reference phase)",
        "detector_transmissions": (detector.source if given
                                   else "after-cell transmission x QE, both arms"),
    }
    contract["two_photon_sign"] = {
        "source_control": "tpd",
        "gabes_delta_mhz": delta_mhz,
        "lab_tpd_mhz": frequency["lab_tpd_mhz"],
        "lab_eom_mhz": frequency["f_eom_mhz"],
        "relation": "lab TPD = f_EOM - nu_HF = -delta; beta consumes 2 pi x delta",
    }
    return contract


def _beta_detector(params, detector_axis, detector=None):
    """The declared product detector of the beta contract on the positive RF axis."""
    from ...fwm_experiment_noise import product_detector

    return product_detector(
        detector_axis, _detection_efficiency_from_params(params),
        "declared: product after-cell transmission x QE per arm, flat unit response, no electronics",
        detector)


def post_cell_loss_pct(params):
    """Post-cell optical loss in %, derived from after_cell_eff_pct when given.

    after_cell_eff_pct is the single schema control (2026-12-09); loss_pct is
    only accepted as a legacy API input when the efficiency is absent.
    """
    if "after_cell_eff_pct" in params:
        return 100.0 - float(params["after_cell_eff_pct"])
    return float(params.get("loss_pct", SEEDED_POST_CELL_LOSS_PCT))


def _detection_efficiency_from_params(params):
    """Return η while preserving legacy loss/QE overrides from SABES and APIs."""
    return _external_efficiency_inputs(None, params)[0]


def _seeded_excess_noise(G_s, params):
    """Source-referred noise selected by cheap readout controls only."""
    mode = params.get("excess_noise_mode") or NOISE_CONSTANT
    if mode == NOISE_CONSTANT:
        return float(params.get("excess_noise", 0.0))
    if mode == NOISE_GAIN_PROPORTIONAL:
        return observables.gain_proportional_excess_noise(
            G_s, params.get("excess_noise_slope", 0.0))
    raise ValueError(f"Unknown excess noise mode: {mode}")


def _seeded_noise_caption(params):
    return f"seed RIN a = {float(params.get('seed_classical_rin_scaled', 0.0))*1e-14:.3g} /Hz"


def _seeded_sidebar_readouts(axis, readout, probe_GHz, absorption):
    """Display calculated quantities without adding them to solver inputs."""
    shot = float(np.interp(probe_GHz, axis, readout["seed_noise"]["shot_rin_per_Hz"]))
    entries = {"seed_shot_noise_b": {
        "value": shot * 1e14,
        "status": "Calculated one-sided shot RIN at the seed input; not an adjustable floor."}}
    eta_ext = readout["eta_after_cell_QE"]
    for arm in ("probe", "conjugate"):
        value = None
        status = "Absorption/emission separation has not been calculated."
        if absorption is not None:
            transmission = absorption.get(arm, {}).get("in_cell_absorption_transmission")
            if transmission is not None and np.isfinite(transmission):
                value = 100.0 * float(transmission) * eta_ext
                status = "Calculated absorption transmission × after-cell transmission × detector QE."
        entries[f"eta_{arm}_pct"] = {"value": value, "status": status}
    return entries


def _seeded_absorption_readout(raw, probe_GHz):
    """Selected-point ordered absorption; no efficiency is inferred from gain."""
    from ...dressed_cell_absorption import selected_dressed_cell_absorption
    from .seeded import branch_center_GHz

    required = ("temperature_K", "input_pump_power_W", "input_seed_power_W",
                "w_pump_m", "w_probe_m", "cell_length_m", "effective_line_strength")
    if any(key not in raw for key in required):
        return {"status": "UNAVAILABLE_LEGACY_ATOMIC_INPUTS",
                "reason": "The saved spectrum lacks the physical atomic inputs."}
    delta_mhz = (probe_GHz - branch_center_GHz(raw["D_GHz"], -1))*1e3
    try:
        return selected_dressed_cell_absorption(
            D_GHz=raw["D_GHz"], T=raw["temperature_K"],
            P_pump=raw["input_pump_power_W"], P_probe=raw["input_seed_power_W"],
            w_pump=raw["w_pump_m"], w_probe=raw["w_probe_m"], delta_mhz=delta_mhz,
            L=raw["cell_length_m"], weak_line_strength=raw["effective_line_strength"],
            transit_rate=raw.get("transit_reset_rate_rad_s", constants.GAMMA_GG),
            velocity_cutoff=raw.get("velocity_cutoff_sigma", 4.0),
            branch=raw.get("branch", -1),
            legacy_coupling_fixture=raw.get("legacy_coupling_fixture", True))
    except (ValueError, NotImplementedError, np.linalg.LinAlgError) as error:
        return {"status": "UNAVAILABLE_ABSORPTION_VALIDATION", "reason": str(error)}


NOISE_EXPERIMENTAL_JASPERSE = "Experimental Jasperse"
_JASPERSE_POINT_FIELDS = (
    "G_s", "G_c", "input_G_s", "input_G_c", "effective_squeeze",
    "probe_transmission", "conjugate_transmission",
)


def _power_gain_metric(label, gain, **context):
    """Keep the unrounded operating value beside the legacy export text."""
    return dict(label=label, value=f"{gain:.2f}", numeric_value=float(gain) if np.isfinite(gain) else None,
                quantity="power_gain", **context)


def _experimental_noise_selected(readout, raw, delta_mhz):
    """Interpolate the linear NF; the metric and plotted marker share this value."""
    axis = readout.get("internal_delta_mhz")
    if axis is None:
        axis = (np.asarray(raw["probe_axis_GHz"]) - raw["raman_center_minus_GHz"]) * 1e3
    axis = np.asarray(axis)
    order = np.argsort(axis)
    x, nf = axis[order], np.asarray(readout["NF"])[order]
    idx = min(int(np.searchsorted(x, delta_mhz)), len(x)-1)
    brackets = [idx] if idx == 0 or abs(x[idx]-delta_mhz) < 1e-9 else [idx-1, idx]
    inside = bool(x[0]-1e-9 <= delta_mhz <= x[-1]+1e-9)
    available = bool(inside and np.all(np.isfinite(nf[brackets])))
    value = float(np.interp(delta_mhz, x, nf)) if available else float("nan")
    point = {"NF": value, "NF_dB": float(10*np.log10(value)) if value > 0 else float("nan"),
             "available": available, "model": NOISE_EXPERIMENTAL_JASPERSE,
             "noise_coordinates": (UNAVAILABLE_OUTSIDE_GAIN_AXIS if not inside
                                   else "AXIS_ROW" if len(brackets) == 1
                                   else "LINEAR_NF_INTERPOLATION"),
             "inference_approximate": bool(np.any(readout["inference_approximate"][order][brackets])),
             "fit_relative_residual": float(np.max(readout["fit_relative_residual"][order][brackets]))}
    for key in _JASPERSE_POINT_FIELDS:
        point[key] = float(np.interp(delta_mhz, x, np.asarray(readout[key])[order]))
    return point


@functools.lru_cache(maxsize=8)
def _focused_readout_reference(encoded_context, extra_probe_points, *, additional_only=False):
    """Guard both orders at explicit coordinates, independent of detector inputs."""
    context = json.loads(encoded_context)
    if additional_only:
        context.pop("extra_probe_points_GHz", None)
        return fwm.compute_spectrum(**context, _readout_probe_points_GHz=extra_probe_points)
    return fwm.compute_spectrum(**context, extra_probe_points_GHz=extra_probe_points)


def _readout_extra_coordinates(raw, tpd, gain_axis, *, lab_calibration):
    native = np.asarray(raw["probe_axis_GHz"])
    center = raw["raman_center_minus_GHz"]

    def in_span(delta):
        points = center + np.asarray(delta, dtype=float) * 1e-3
        return points[(points >= native[0]) & (points <= native[-1])
                      & (np.abs(points - raw["D_GHz"]) > PUMP_OVERLAP_EXCLUSION_MHZ * 1e-3)]

    extra = in_span([tpd] if tpd is not None else [])
    if lab_calibration:
        from ... import fwm_experiment_gain

        warp = fwm_experiment_gain.source_detunings(gain_axis, model_id=fwm_experiment_gain.CURRENT_MODEL_ID)
        extra = np.concatenate((extra, *(in_span(delta) for delta in warp.values())))
    return np.setdiff1d(extra, native)


def _merge_focused_readout_rows(raw, additions):
    """Create the readout source from native rows and explicitly solved off-grid rows."""
    axes = [raw["probe_axis_GHz"]]
    sources = [raw]
    rows = [slice(None)]
    for spectrum, coordinates in additions:
        axis = spectrum["probe_axis_GHz"]
        indices = np.searchsorted(axis, coordinates)
        if np.any(indices == axis.size) or not np.array_equal(axis[indices], coordinates):
            raise ValueError("the response is missing requested readout coordinates")
        axes.append(coordinates)
        sources.append(spectrum)
        rows.append(indices)
    axis = np.concatenate(axes)
    order = np.argsort(axis)

    def aligned(values):
        return np.concatenate([value[index] for value, index in zip(values, rows)])[order]

    # Keep this a readout source. Scan-wide raw diagnostics would describe
    # the native solve rather than the combined coordinates.
    source = {key: raw[key] for key in (
        "raman_center_minus_GHz", "raman_center_plus_GHz", "D_GHz", "branch",
        "response_estimator", "eta", "input_seed_power_W", "input_pump_power_W",
        "temperature_K", "w_pump_m", "w_probe_m", "cell_length_m", "pump_probe_angle_deg",
        "gain_closure", "measured_gain_reference",
        "transit_reset_rate_rad_s", "line_strength_residual", "mode_overlap_penalty",
        "polarization_penalty", "zeeman_participation_penalty") if key in raw}
    source["probe_axis_GHz"] = axis[order]
    for key in ("G_s", "G_c", "G_s_smallsignal", "G_c_smallsignal", "gain_referred_noise_dB",
                "gain_referred_noise_status", "T_canonical_small_signal",
                "conjugate_photon_flux_gain_smallsignal",
                "photon_flux_gap_smallsignal", "commutator_defect_max_smallsignal",
                "omega_probe_rad_s", "omega_conjugate_rad_s", "delta_k_z", "delta_k_z_vacuum"):
        if raw.get(key) is not None:
            source[key] = aligned([item[key] for item in sources])
    source["gain_budget"] = {
        stage: {key: aligned([item["gain_budget"][stage][key] for item in sources])
                for key in raw["gain_budget"][stage]}
        for stage in ("small_signal", "propagated", "displayed")
    }
    source["gain_source_model"] = dict(raw["gain_source_model"], scan_points=axis.size)
    return source


def _focused_readout_source(raw, tpd, gain_axis, *, lab_calibration, stable_gain_axis=None):
    if not raw.get("focused_readout_reference"):
        return raw, "CACHED_GRID_INTERPOLATION"
    expected = raw.get("gain_budget", {}).get("displayed", {})
    if not all(key in expected and np.array_equal(raw[key], expected[key]) for key in ("G_s", "G_c")):
        return raw, "CACHED_GRID_OVERRIDE"

    estimator = raw["response_estimator"]
    if estimator["method"] == RESPONSE_GRID:
        return raw, "GRID_FALLBACK_INTERPOLATION"
    context = dict(raw["stark_recompute_context"], response_method=RESPONSE_POLE,
                   pump_stark_fraction=raw.get("pump_stark_response", {}).get("fraction", 1.0))
    encoded = json.dumps(context, sort_keys=True, allow_nan=False)
    measured_nodes = (fwm_measured_gain.internal_delta_mhz_from_eom(
        fwm_measured_gain.observations()["eom_MHz"]) if lab_calibration else [])
    if stable_gain_axis is not None and estimator.get("interpolation") == "none":
        # Curve and training nodes stay cached while the selected detuning moves.
        curve = _readout_extra_coordinates(
            raw, None, np.r_[stable_gain_axis, measured_nodes],
            lab_calibration=lab_calibration)
        selected = _readout_extra_coordinates(raw, tpd, [tpd],
                                              lab_calibration=lab_calibration)
        selected = np.setdiff1d(selected, curve)
        groups = [(name, coordinates) for name, coordinates in (
            ("mapped_curve_and_training", curve), ("selected_readout", selected))
            if coordinates.size]
        if not groups:
            return raw, "NATIVE_SOURCE_GRID"
        additions = [(_focused_readout_reference(encoded, tuple(coordinates.tolist()),
                                                 additional_only=True), coordinates)
                     for _, coordinates in groups]
        source = _merge_focused_readout_rows(raw, additions)
        source["readout_source_provenance"] = {
            "native": dict(estimator, floquet_status=raw["floquet_convergence"]["status"]),
            **{name: dict(spectrum["response_estimator"], requested_probe_points=int(coords.size),
                          adjacent_orders=(spectrum["floquet_order"], spectrum["floquet_order"]-1),
                          floquet_status=spectrum["floquet_convergence"]["status"])
               for (name, _), (spectrum, coords) in zip(groups, additions)},
        }
        fallback = any(item["response_estimator"]["method"] == RESPONSE_GRID
                       for item, _ in additions)
    else:
        extra = _readout_extra_coordinates(
            raw, tpd, np.r_[gain_axis, measured_nodes],
            lab_calibration=lab_calibration)
        if not extra.size and estimator.get("interpolation") == "none":
            return raw, "NATIVE_SOURCE_GRID"
        source = _focused_readout_reference(encoded, tuple(extra.tolist()))
        fallback = source["response_estimator"]["method"] == RESPONSE_GRID
    return source, ("DENSE_GRID_FALLBACK" if fallback else "DENSE_POLE_READOUT_COORDINATES")


def _seeded_readout_rows(result, rows, source_size):
    """Select native rows while keeping nested provenance aligned to the readout."""
    projected = {}
    for key, value in result.items():
        if isinstance(value, dict):
            value = _seeded_readout_rows(value, rows, source_size)
        elif isinstance(value, np.ndarray) and value.shape[:1] == (source_size,):
            value = value[rows]
        projected[key] = value
    return projected


def _zeeman_reference_gains(raw, delta_mhz):
    from ... import fwm_zeeman_gain

    return zeeman_reference_gains(raw, fwm_zeeman_gain.build_response(raw, delta_mhz))


def zeeman_reference_gains(raw, resolved):
    """Apply the same energy and stability masks to curves, maps and points."""
    gs, gc = resolved["G_s"], resolved["G_c"]
    seed = raw["input_seed_power_W"]
    budget = 1.0 + raw["input_pump_power_W"] / seed if seed > 0.0 else 0.0
    available = ((seed > 0.0) & np.isfinite(gs) & np.isfinite(gc) & (gs >= 0.0) & (gc >= 0.0)
                 & (gs <= budget) & (gc <= budget - gs) & ~resolved["stability_clipped"])
    return dict(G_s=np.where(available, gs, np.nan), G_c=np.where(available, gc, np.nan),
                available=available, provenance=resolved["zeeman_response_provenance"])


def _with_seeded_gain_reference(raw):
    """Attach uncalibrated gains for both the displayed curve and effective noise."""
    if "propagation_snapshot" not in raw:
        return raw
    axis = raw["probe_axis_GHz"]
    center = raw["raman_center_minus_GHz"] if raw["branch"] == -1 else raw["raman_center_plus_GHz"]
    delta = (axis - center) * 1e3
    gain = _zeeman_reference_gains(raw, delta)
    return dict(raw, seeded_gain_reference=dict(gain, probe_axis_GHz=axis, internal_delta_mhz=delta))


def _zeeman_reference_point(raw, reference, tpd):
    axis = reference["internal_delta_mhz"]
    if not axis[0] <= tpd <= axis[-1]:
        return dict(G_s=np.nan, G_c=np.nan, coordinates=UNAVAILABLE_OUTSIDE_GAIN_AXIS)
    i = int(np.searchsorted(axis, tpd))
    if axis[i] == tpd:
        return dict({key: reference[key][i] for key in ("G_s", "G_c")}, coordinates="AXIS_ROW")
    gain = _zeeman_reference_gains(raw, [tpd])
    return dict({key: gain[key][0] for key in ("G_s", "G_c")}, coordinates="DIRECT_SELECTED_ROW")


def _whole_beam_point(whole, tpd):
    """Whole-beam gains that replace the plane-wave ones at the selected detuning."""
    if whole["internal_delta_mhz"] != tpd:
        raise ValueError("the whole-beam gain belongs to another two-photon detuning")
    return dict(G_s=float(whole["G_s"]), G_c=float(whole["G_c"]), coordinates="WHOLE_BEAM_POINT")


def _zeeman_jasperse(raw, params, gains):
    """Effective Jasperse noise on Zeeman24 gains; withheld rows stay NaN."""
    gs, gc = np.broadcast_arrays(np.asarray(gains["G_s"], float), np.asarray(gains["G_c"], float))
    valid = np.isfinite(gs) & np.isfinite(gc)
    filled = dict(G_s=np.where(valid, gs, 1.0), G_c=np.where(valid, gc, 1.0))
    noise = fwm.experimental_jasperse_readout(raw, params, gains=filled)
    # The placeholder only lets the array call run; nothing inferred from it is
    # a model parameter (effective medium, transfer, covariance, fitted gains).
    withhold_invalid_rows(noise, valid)
    noise["input_G_s"], noise["input_G_c"] = gs.copy(), gc.copy()
    return noise


def _seeded_gain_and_noise(raw, params, calibration):
    """Use the same two gains for display and Jasperse in both seeded scans."""
    reference = raw.get("seeded_gain_reference") if calibration is None else None
    if reference is not None:
        # User decision 2026-12-11: use Zeeman24 gains for effective noise.
        return reference, _zeeman_jasperse(raw, params, reference), reference
    gains = raw if calibration is None else calibration
    noise = fwm.experimental_jasperse_readout(raw, params, gains=calibration)
    return gains, noise, None


def _seeded_gain_transition(params, *, gain_active, gain_model, zeeman_ran):
    """Record which uncalibrated gain model produced the displayed gains, and why."""
    transition = model_transition.FWM_SEEDED_GAIN
    requested = params.get("seeded_gain_model") or SEEDED_GAIN_LUMPED
    if gain_active:
        basis = SEEDED_GAIN_LUMPED if gain_model != MODEL_ZEEMAN else None
        return model_transition.resolve(
            transition, requested=requested, applied=gain_model,
            status=model_transition.CALIBRATED,
            reason="Empirical gain calibration replaces the uncalibrated model's gains.",
            calibration_basis=basis)
    if zeeman_ran:
        return model_transition.resolve(
            transition, requested=requested, applied=SEEDED_GAIN_ZEEMAN24,
            status=model_transition.CANDIDATE_DEFAULT)
    if requested == SEEDED_GAIN_ZEEMAN24:
        fixtures = [name for name in ("legacy_gain_calibration_fixture", "legacy_coupling_fixture")
                    if params.get(name, False)]
        reason = (f"Historical fixture {', '.join(fixtures)} keeps the lumped model."
                  if fixtures else "No Zeeman24 response was attached to this result.")
        return model_transition.resolve(
            transition, requested=requested, applied=SEEDED_GAIN_LUMPED,
            status=model_transition.FALLBACK, reason=reason)
    return model_transition.resolve(
        transition, requested=requested, applied=SEEDED_GAIN_LUMPED, status=model_transition.LEGACY)


def _lab_calibration_disclosure(raw, tpd, calibration, coordinate_status):
    """Reference plane, selected coordinates and training-point comparison.

    Report only: the calibrated gains are not changed. The comparison with
    the 23 training observations uses the current model on its native scan
    grid. With unchanged controls it is the nominal fit deviation; with
    changed controls or source it is a changed-condition discrepancy, not a
    fit residual.
    """
    from ... import fwm_experiment_gain as lab

    observed = fwm_measured_gain.observations()
    nodes = fwm_measured_gain.internal_delta_mhz_from_eom(observed["eom_MHz"])
    native = lab.evaluate(raw, nodes)
    comparison = {}
    for arm, key in (("probe", "G_s"), ("conjugate", "G_c")):
        ratio = np.asarray(native[key]) / np.asarray(observed[f"{arm}_ratio"])
        comparison[arm] = {
            "min_model_over_measured": float(np.min(ratio)),
            "max_model_over_measured": float(np.max(ratio)),
            "max_relative_error": float(np.max(np.abs(ratio - 1.0))),
        }
    changed = bool(calibration["context_changed"] or calibration.get("source_model_differences"))
    selected = calibration.get("selected_point") or {}
    source = lab.source_detunings(np.array([float(tpd)]))
    rows = calibration.get("training_conditions", [])
    return {
        "reference_plane": calibration["profile"]["gain_reference_plane"],
        "gain_quantity": calibration["gain_quantity"],
        "selected_point": {
            "internal_delta_mhz": float(tpd),
            "eom_MHz": selected.get("eom_MHz"),
            "coordinate_status": coordinate_status,
            "within_measured_support": selected.get("within_measured_support"),
            "source_delta_mhz": {arm: float(value[0]) for arm, value in source.items()},
        },
        "training_point_comparison": {
            "kind": ("changed_condition_discrepancy" if changed else "nominal_deviation"),
            "basis": "current model on its native scan grid at the training detunings",
            "point_count": int(nodes.size),
            "arms": comparison,
        },
        "differing_conditions": [
            {key: row[key] for key in ("group", "key", "training", "current")}
            for row in rows if row["status"] == "differs"],
        "unknown_conditions": [
            {key: row[key] for key in ("group", "key", "training")}
            for row in rows if row["status"] == "unknown"],
    }


def _attach_noise_sources(curve, point, params, *, gain_source, gain_basis,
                          coordinate_status, calibration):
    """Attach one descriptor to the scan readout and one to the selected point.

    Metadata only: model ID, gain and detection planes, coordinates,
    assumptions, availability and the reason a value is unavailable.
    """
    reference_plane = None
    if calibration is not None:
        reference_plane = (calibration.get("profile") or {}).get("gain_reference_plane")
    common = dict(
        gain_source=gain_source, gain_basis=gain_basis,
        common_loss_pct=params.get("jasperse_loss_pct", 0.0),
        efficiency_ledger=curve["detection_efficiency_ledger"],
        calibration=calibration, reference_plane=reference_plane)
    counts = row_status_counts(curve)
    curve_available = bool(np.any(np.isfinite(curve["NF"])))
    curve_reason = None
    if not curve_available:
        statuses = set(counts)
        curve_reason = (statuses.pop() if len(statuses) == 1
                        and next(iter(statuses)) in ("WITHHELD_GAIN_INPUT",
                                                     "NO_DETECTED_BRIGHT_OUTPUT")
                        else None)
    curve["noise_source"] = noise_source_descriptor(
        "scan_curve", coordinates={"noise": "SCAN_ROWS", "atomic_source": coordinate_status},
        available=curve_available, reason=curve_reason, row_status_counts=counts, **common)
    reason = point_unavailable_reason(
        inside_axis=point["noise_coordinates"] != UNAVAILABLE_OUTSIDE_GAIN_AXIS,
        input_gains=(point["input_G_s"], point["input_G_c"]),
        efficiency=curve["eta_after_cell_QE"], nf=point["NF"])
    point["unavailable_reason"] = None if point["available"] else reason
    point["noise_source"] = noise_source_descriptor(
        "selected_point",
        coordinates={"noise": point["noise_coordinates"], "atomic_source": coordinate_status},
        available=point["available"], reason=reason, **common)


# A07: the noise channel that matches the gain actually selected. The
# effective Jasperse inverse stays the displayed estimate under its own model
# ID; it never stands in for a matched channel that is unavailable.
MATCHED_CHANNEL_VERSION = 1
CHANNEL_NONE_CALIBRATED = "NO_CHANNEL_FOR_CALIBRATED_GAIN"
CHANNEL_NONE_ZEEMAN24 = "NO_CHANNEL_FOR_ZEEMAN24_GAIN"
CHANNEL_WITHHELD_GAIN = "WITHHELD_GAIN_INPUT"
CHANNEL_FALLBACK_POLICY = (
    "The effective Jasperse inverse is shown as its own labelled estimate. It is not "
    "a noise channel of the selected gain and never fills an unavailable matched channel.")
_CHANNEL_REASON_TEXT = {
    CHANNEL_NONE_CALIBRATED: ("Calibrated gains act on gains, not on a covariance; no noise "
                              "channel has these gains as its transfer."),
    CHANNEL_NONE_ZEEMAN24: ("Zeeman24 gains have no ordered noise channel in this product; "
                            "their transfer is not propagated with a bath."),
    CHANNEL_WITHHELD_GAIN: "The gain model withheld this input.",
    UNAVAILABLE_OUTSIDE_GAIN_AXIS: "The selected detuning lies outside the gain axis.",
    "NOT_PASSIVE_VACUUM": ("The selected row has an active or nonreciprocal segment; "
                           "no validated channel exists for it yet."),
    "NOT_A_SOLVED_ROW": ("The selected point is interpolated; a channel is only built from "
                         "the solved row itself."),
    "UNAVAILABLE_NO_PROPAGATION_SNAPSHOT": ("This solve keeps no per-row propagation record "
                                            "(for example focused readout rows)."),
}


# A08: versioned opt-in selector of the displayed noise channel. The default
# keeps the effective Jasperse inverse; the retired ``noise_model`` key stays retired.
NOISE_CHANNEL_KEY = "noise_channel"
NOISE_CHANNEL_SELECTOR_VERSION = 1
NOISE_CHANNEL_EFFECTIVE = "Effective inverse"
NOISE_CHANNEL_MATCHED = "Matched channel"
# A14: the microscopic (beta) option. Opt-in; the default stays the effective inverse.
NOISE_CHANNEL_BETA = "Microscopic beta"
NOISE_CHANNELS = (NOISE_CHANNEL_EFFECTIVE, NOISE_CHANNEL_MATCHED, NOISE_CHANNEL_BETA)
NOISE_MATCHED_CHANNEL = "Matched channel (ordered passive vacuum)"
MATCHED_POINT_ONLY = "MATCHED_CHANNEL_POINT_ONLY"
NO_PHASE_COVARIANCE = "NO_PHASE_COVARIANCE_FOR_MATCHED_CHANNEL"

BETA_OPTION_KEY = "beta_option"
BETA_OPTION_UNIFORM = "Uniform"
BETA_OPTION_THERMAL = "Thermal"
BETA_OPTIONS = (BETA_OPTION_UNIFORM, BETA_OPTION_THERMAL)
BETA_SELECTION_VERSION = 1
BETA_MODEL_IDS = {
    BETA_OPTION_UNIFORM: "fwm_quantum.readout.selected_point_detection (A12, single velocity class)",
    BETA_OPTION_THERMAL: "fwm_quantum.readout.selected_point_thermal_detection (A13, Maxwell vz classes)",
}
NOISE_MICROSCOPIC_BETA = "Microscopic beta (reduced cell, selected point)"
BETA_POINT_ONLY = "MICROSCOPIC_BETA_POINT_ONLY"
NO_PHASE_COVARIANCE_BETA = "NO_PHASE_COVARIANCE_FOR_MICROSCOPIC_BETA"
BETA_RF_HZ = (1e6,)
BETA_FALLBACK_POLICY = ("none: an unavailable beta point stays unavailable with its reasons; "
                        "no other model, geometry or option is solved in its place")


def noise_channel_selection(params):
    selection = params.get(NOISE_CHANNEL_KEY, NOISE_CHANNEL_EFFECTIVE)
    if selection not in NOISE_CHANNELS:
        raise ValueError(f"Unknown FWM noise channel: {selection!r}")
    return selection


def beta_option_selection(params):
    option = params.get(BETA_OPTION_KEY, BETA_OPTION_UNIFORM)
    if option not in BETA_OPTIONS:
        raise ValueError(f"Unknown FWM beta option: {option!r}")
    return option


def microscopic_beta_readout(raw, params, *, option=BETA_OPTION_UNIFORM, rf_hz=BETA_RF_HZ,
                             convention=BETA_DEFAULT_CONVENTION, detector=None):
    """The selected microscopic (beta) point with its model, RF, geometry and exclusions.

    Maps the solved row through :func:`microscopic_beta_contract`, then runs
    exactly one model: ``Uniform`` (A12, the contract's collinear geometry;
    a pump-seed angle is unsupported) or ``Thermal`` (A13; the product angle
    is mapped to probe +theta, conjugate -theta and must pass vector momentum
    closure). Any other unsupported product control refuses the point. A
    refusal is returned with its reasons; nothing else is solved instead.
    ``detector`` replaces the unit detector of the product; the NF stays the
    quantum ratio and the detection record adds the electronics.
    """
    from ...fwm_quantum.readout import (
        inputs_from_beta_contract, selected_point_detection, selected_point_thermal_detection)
    from ...quantum.contracts import AnalysisFrequencyAxis

    if option not in BETA_OPTIONS:
        raise ValueError(f"Unknown FWM beta option: {option!r}")
    contract = microscopic_beta_contract(raw, params, rf_hz, convention=convention, detector=detector)
    detector = _beta_detector(
        params, AnalysisFrequencyAxis.from_hz(np.sort(np.asarray(rf_hz, float))), detector)
    inputs = inputs_from_beta_contract(contract)
    angle_deg = float(contract["geometry"]["angle_deg"])
    others = [key for key in contract["unsupported_controls"] if key != "noncollinear_geometry"]
    if option == BETA_OPTION_UNIFORM:
        geometry = {"mapping": "collinear only; a nonzero pump-seed angle is unsupported",
                    "pump_seed_angle_deg": angle_deg,
                    "status": "supported" if angle_deg == 0.0 else "unsupported"}
        solved = selected_point_detection(inputs, detector, convention=convention,
                                          geometry_angle_deg=angle_deg, unsupported=others)
    else:
        theta = float(np.deg2rad(angle_deg))
        geometry = {"mapping": "probe +theta, conjugate -theta about the pump (x-z plane); "
                               "vector momentum closure required",
                    "pump_seed_angle_deg": angle_deg, "probe_angle_rad": theta,
                    "conjugate_angle_rad": -theta}
        solved = selected_point_thermal_detection(
            inputs, detector, temperature_K=float(raw["temperature_K"]), probe_angle_rad=theta,
            conjugate_angle_rad=-theta, convention=convention, unsupported=others)
        closure = (solved.get("geometry") or {}).get("closure")
        geometry["status"] = ("not evaluated" if closure is None
                              else "closed" if closure.get("passed") else "not closed")
        if closure is not None:
            geometry["closure_passed"] = bool(closure.get("passed"))
    available = bool(solved["available"])
    detection = solved.get("detection") if available else None
    record = {
        "version": BETA_SELECTION_VERSION, "option": option, "model_id": BETA_MODEL_IDS[option],
        "available": available, "status": solved["status"],
        "reasons": list(solved.get("reasons") or []),
        "rf": {"detector_rf_hz": [float(f) for f in rf_hz],
               "signed_axis_rad_s": contract["rf"]["beta_axis_rad_s"],
               "supported": "both RF sidebands of each detector frequency on the signed beta axis"},
        "geometry": geometry,
        "exclusions": dict(contract["unsupported_controls"]),
        "selected_two_photon": contract["two_photon_sign"],
        "fallback_policy": BETA_FALLBACK_POLICY,
        "gain_basis": "beta own coherent power gains; the displayed gain curve stays the product model",
        "contract": contract, "experimental_validation": False,
    }
    if available:
        record.update(
            NF=float(detection["quantum_ratio"][0]), NF_dB=float(detection["quantum_db"][0]),
            probe_power_gain=float(solved["probe_power_gain"]),
            conjugate_power_gain=float(solved["conjugate_power_gain"]), detection=detection)
    for key in ("convergence", "seed_condition", "velocity_classes", "temperature_K"):
        if key in solved:
            record[key] = solved[key]
    return record


def _beta_display_point(noise_point, beta):
    """The selected-point record shown when the microscopic beta option is selected."""
    point = {key: (float("nan") if isinstance(value, float) else value)
             for key, value in noise_point.items() if key != "noise_source"}
    available = bool(beta["available"])
    nan = float("nan")
    reason = None if available else beta["status"]
    point.update(
        NF=beta["NF"] if available else nan, NF_dB=beta["NF_dB"] if available else nan,
        available=available, model=NOISE_MICROSCOPIC_BETA, noise_coordinates="DIRECT_SELECTED_POINT",
        inference_approximate=False,
        input_G_s=beta["probe_power_gain"] if available else nan,
        input_G_c=beta["conjugate_power_gain"] if available else nan,
        unavailable_reason=reason,
        noise_source={"version": BETA_SELECTION_VERSION, "kind": "selected_point",
                      "model_id": beta["model_id"], "gain_source": "microscopic beta (own gains)",
                      "detection_plane": beta["contract"]["detection"], "available": available,
                      "reason": reason,
                      "reason_text": "; ".join(beta["reasons"]) if beta["reasons"] else None})
    return point


def _beta_display_curve(curve):
    """The scan curve: the beta option is solved at the selected point only."""
    nan = np.full(np.shape(curve["NF"]), np.nan)
    return {"internal_delta_mhz": curve["internal_delta_mhz"], "NF": nan, "NF_dB": nan.copy(),
            "status": np.full(nan.shape, BETA_POINT_ONLY), "model": NOISE_MICROSCOPIC_BETA}


def _matched_display_point(noise_point, matched):
    """The selected-point record shown when the matched channel is selected."""
    point = {key: (float("nan") if isinstance(value, float) else value)
             for key, value in noise_point.items() if key != "noise_source"}
    available = bool(matched["available"])
    nf = matched["NF"] if available else float("nan")
    point.update(
        NF=nf, NF_dB=matched["NF_dB"] if available else float("nan"), available=available,
        model=NOISE_MATCHED_CHANNEL, noise_coordinates="DIRECT_SELECTED_ROW",
        inference_approximate=False, input_G_s=noise_point["input_G_s"],
        input_G_c=noise_point["input_G_c"],
        unavailable_reason=None if available else matched["reason"],
        noise_source={"version": MATCHED_CHANNEL_VERSION, "kind": "selected_point",
                      "model_id": matched["channel_id"], "gain_source": matched["gain_source"],
                      "detection_plane": (matched.get("detection_efficiency_ledger") or {}),
                      "available": available, "reason": matched.get("reason"),
                      "reason_text": matched.get("reason_text")})
    return point


def _matched_display_curve(curve):
    """The scan curve: the matched channel exists at the selected row only."""
    nan = np.full(np.shape(curve["NF"]), np.nan)
    return {"internal_delta_mhz": curve["internal_delta_mhz"], "NF": nan, "NF_dB": nan.copy(),
            "status": np.full(nan.shape, MATCHED_POINT_ONLY), "model": NOISE_MATCHED_CHANNEL}


def matched_noise_channel(source, params, *, gain_source, probe_GHz, inside_axis,
                          input_gains, calibration=None):
    """Noise channel for the selected gain at the selected point, or why there is none.

    Only uncalibrated lumped (atomic) gains have a matching channel: the ordered
    passive channel of the same solved row (A05/A06), when that row is passive
    eligible. Calibrated and Zeeman24 gains have none. Interpolated points,
    rows without a propagation record and ineligible rows are unavailable with
    their reason. Nothing falls back to the effective inverse.
    """
    from ...fwm_experiment_noise import PASSIVE_MODEL_ID, passive_bright_seed_readout
    from ...fwm_quantum.passive_noise import production_row_passive_noise

    record = {"version": MATCHED_CHANNEL_VERSION, "gain_source": str(gain_source),
              "channel_id": None, "displayed_model": NOISE_EXPERIMENTAL_JASPERSE,
              "displayed_is_matched_channel": False, "fallback_policy": CHANNEL_FALLBACK_POLICY,
              "available": False}

    def refuse(reason, **extra):
        return dict(record, reason=reason, reason_text=_CHANNEL_REASON_TEXT.get(reason), **extra)

    if not inside_axis:
        return refuse(UNAVAILABLE_OUTSIDE_GAIN_AXIS)
    if not np.all(np.isfinite(np.asarray(input_gains, float))):
        return refuse(CHANNEL_WITHHELD_GAIN)
    if str(gain_source).startswith(GAIN_SOURCE_CALIBRATED):
        scope = {}
        if calibration is not None:
            scope = {key: calibration[key] for key in ("calibration_model", "status",
                                                       "context_changed") if key in calibration}
            point = calibration.get("selected_point") or {}
            scope.update({f"selected_{key}": point[key] for key in (
                "within_measured_support", "status") if key in point})
        return refuse(CHANNEL_NONE_CALIBRATED, calibration=scope)
    if gain_source == GAIN_SOURCE_ZEEMAN24:
        return refuse(CHANNEL_NONE_ZEEMAN24)
    record["channel_id"] = PASSIVE_MODEL_ID
    passive = production_row_passive_noise(source, probe_GHz)
    if not passive["available"]:
        if passive["status"] != "NOT_PASSIVE_VACUUM":
            return refuse(passive["status"], passive_reasons=passive.get("reasons"))
        return _active_or_refuse(source, params, probe_GHz, record, refuse, passive)
    readout = passive_bright_seed_readout(passive, source, params)
    if not readout["available"]:
        return refuse(readout["reason"])
    return dict(record, available=True, reason=None, reason_text=None,
                NF=float(readout["NF"][0]), NF_dB=float(readout["NF_dB"][0]),
                probe_photon_flux_gain=readout["probe_photon_flux_gain"],
                conjugate_photon_flux_gain=readout["conjugate_photon_flux_gain"],
                detection_efficiency_ledger=dict(
                    readout["detection_efficiency_ledger"],
                    effective_arm_efficiencies=list(
                        readout["detection_efficiency_ledger"]["effective_arm_efficiencies"])),
                scope=readout["scope"])


# A10: a verified active channel, linked only under its own model ID.
ACTIVE_CHANNEL_RECORD_KEY = "active_noise_channel"


def _active_or_refuse(source, params, probe_GHz, record, refuse, passive):
    """After a passive refusal: link a verified active channel of the same row, or refuse."""
    from ...fwm_experiment_noise import ordered_channel_bright_seed_readout
    from ...fwm_quantum.active_channel import (
        ACTIVE_MODEL_ID, NO_VERIFIED_ACTIVE_SOURCE, production_row_active_noise)

    active_record = source.get(ACTIVE_CHANNEL_RECORD_KEY)
    active = production_row_active_noise(source, probe_GHz, active_record)
    summary = {key: active.get(key) for key in (
        "status", "reasons", "reason_text", "convergence", "validated_probe_GHz", "provenance")
        if active.get(key) is not None}
    summary["model_id"] = ACTIVE_MODEL_ID
    if not active["available"]:
        if active["status"] == NO_VERIFIED_ACTIVE_SOURCE and not active_record:
            return refuse(passive["status"], passive_reasons=passive.get("reasons"),
                          active_channel=summary)
        return dict(refuse(active["status"], passive_reasons=passive.get("reasons"),
                           active_channel=summary), channel_id=ACTIVE_MODEL_ID,
                    reason_text=active.get("reason_text"))
    readout = ordered_channel_bright_seed_readout(active, source, params, model_id=ACTIVE_MODEL_ID)
    if not readout["available"]:
        return dict(refuse(readout["reason"], active_channel=summary), channel_id=ACTIVE_MODEL_ID)
    return dict(record, channel_id=ACTIVE_MODEL_ID, available=True, reason=None, reason_text=None,
                NF=float(readout["NF"][0]), NF_dB=float(readout["NF_dB"][0]),
                probe_photon_flux_gain=readout["probe_photon_flux_gain"],
                conjugate_photon_flux_gain=readout["conjugate_photon_flux_gain"],
                detection_efficiency_ledger=dict(
                    readout["detection_efficiency_ledger"],
                    effective_arm_efficiencies=list(
                        readout["detection_efficiency_ledger"]["effective_arm_efficiencies"])),
                passive_reasons=passive.get("reasons"), active_channel=summary,
                scope=readout["scope"])


def seeded_operating_readout(raw, params):
    """Resolve FWM gain and NF selections without figures or absorption solves."""
    params = resolve_frequency_params(params)
    frequency = seeded_frequency(params)
    delta_mhz = frequency["internal_delta_mhz"]
    phase_view = params.get("squeezing_view") == SQUEEZING_QUADRATURE_PHASE
    gain_model = normalize_model(params.get("gain_calibration_model", MODEL_LAB_CURRENT))
    gain_requested = params.get("experimental_gain_calibration", False)
    lab_calibration = gain_requested and gain_model == MODEL_LAB_CURRENT
    stable_gain_axis = (raw["probe_axis_GHz"] - raw["raman_center_minus_GHz"]) * 1e3
    if lab_calibration:
        support = sorted(fwm_measured_gain.internal_delta_mhz_from_eom(
            np.array(fwm_measured_gain.EOM_SUPPORT_MHZ)))
        stable_gain_axis = np.unique(np.r_[stable_gain_axis, np.linspace(*support, 221)])
    gain_axis = np.unique(np.r_[stable_gain_axis, delta_mhz]) if gain_requested else stable_gain_axis
    automatic_coordinates = (
        raw.get("model_fidelity") in (FIDELITY_FAST, FIDELITY_BALANCED, FIDELITY_ULTRA)
        and (not gain_requested or lab_calibration))
    source = raw
    coordinate_status = "CACHED_GRID_INTERPOLATION"
    if automatic_coordinates or params.get("exact_readout_coordinates", False):
        source, coordinate_status = _focused_readout_source(
            raw, delta_mhz, gain_axis, lab_calibration=lab_calibration,
            stable_gain_axis=stable_gain_axis if automatic_coordinates else None)
    op = fwm.operating_point(source, delta_mhz, branch=-1)
    native_indices = np.searchsorted(source["probe_axis_GHz"], raw["probe_axis_GHz"])
    experimental_gain = calibrate_experimental_gain(
        raw, enabled=gain_requested, selected_delta_mhz=delta_mhz, model=gain_model)
    if lab_calibration and source is not raw:
        exact_gain = calibrate_experimental_gain(
            source, enabled=True, selected_delta_mhz=delta_mhz, model=gain_model)
        exact_gain = _seeded_readout_rows(exact_gain, native_indices,
                                         source["probe_axis_GHz"].size)
        exact_gain["exact_nominal_node_deviation"] = exact_gain["nominal_node_deviation"]
        exact_gain["nominal_node_deviation"] = experimental_gain["nominal_node_deviation"]
        experimental_gain = exact_gain
    gain_active = experimental_gain["applied"]
    if lab_calibration and gain_active:
        experimental_gain["calibration_disclosure"] = _lab_calibration_disclosure(
            raw, delta_mhz, experimental_gain, coordinate_status)
    displayed_gain = experimental_gain
    noise_raw = raw
    if gain_active:
        displayed_gain = evaluate_experimental_gain(
            source if lab_calibration else raw, gain_axis, enabled=True, model=gain_model)
        noise_raw = dict(raw, probe_axis_GHz=raw["raman_center_minus_GHz"]+gain_axis*1e-3)
        for key in ("omega_probe_rad_s", "omega_conjugate_rad_s"):
            if key in raw and np.ndim(raw[key]):
                noise_raw[key] = np.interp(noise_raw["probe_axis_GHz"], raw["probe_axis_GHz"], raw[key])
    displayed_point = experimental_gain["selected_point"] if gain_active else op
    if source is not raw and not gain_active:
        noise_raw = dict(raw, G_s=source["G_s"][native_indices], G_c=source["G_c"][native_indices])
    gains, experimental_noise, gain_reference = _seeded_gain_and_noise(
        noise_raw, params, displayed_gain if gain_active else None)
    displayed_gs, displayed_gc = gains["G_s"], gains["G_c"]
    # A caller that knows the beams (SABES) may add the gain of the whole beam here.
    whole = raw.get("seeded_whole_beam_gain") if gain_reference is not None else None
    if gain_reference is None:
        experimental_noise["internal_delta_mhz"] = gain_axis
        noise_point = _experimental_noise_selected(experimental_noise, raw, delta_mhz)
        phase_noise, phase_axis = experimental_noise, gain_axis
        if not gain_active and source is not raw:
            selected_idx = np.searchsorted(source["probe_axis_GHz"], op["probe_GHz"])
            if (selected_idx < source["probe_axis_GHz"].size
                    and source["probe_axis_GHz"][selected_idx] == op["probe_GHz"]):
                point_source = dict(source)
                for key in ("omega_probe_rad_s", "omega_conjugate_rad_s"):
                    if key in source and np.ndim(source[key]):
                        point_source[key] = source[key][selected_idx]
                point_gain = {key: source[key][selected_idx] for key in ("G_s", "G_c")}
                point_noise = fwm.experimental_jasperse_readout(point_source, params, gains=point_gain)
                phase_noise, phase_axis = point_noise, np.array([delta_mhz])
                noise_point = {
                    "NF": float(point_noise["NF"]), "NF_dB": float(point_noise["NF_dB"]),
                    "available": bool(np.isfinite(point_noise["NF"])),
                    "model": NOISE_EXPERIMENTAL_JASPERSE,
                    "noise_coordinates": "DIRECT_SELECTED_ROW",
                    "inference_approximate": bool(point_noise["inference_approximate"]),
                    "fit_relative_residual": float(point_noise["fit_relative_residual"]),
                    **{key: float(point_noise[key]) for key in _JASPERSE_POINT_FIELDS},
                }
    else:
        experimental_noise["internal_delta_mhz"] = gain_reference["internal_delta_mhz"]
        plane_wave = point_gain = _zeeman_reference_point(raw, gain_reference, delta_mhz)
        if whole is not None and whole.get("refused") is None:
            point_gain = _whole_beam_point(whole, delta_mhz)
        point_source = dict(raw)
        probe_ghz = raw["raman_center_minus_GHz"] + delta_mhz * 1e-3
        for key in ("omega_probe_rad_s", "omega_conjugate_rad_s"):
            if key in raw and np.ndim(raw[key]):
                point_source[key] = np.interp(probe_ghz, raw["probe_axis_GHz"], raw[key])
        point_noise = _zeeman_jasperse(point_source, params, point_gain)
        phase_noise, phase_axis = point_noise, np.array([delta_mhz])
        noise_point = {
            "NF": float(point_noise["NF"]), "NF_dB": float(point_noise["NF_dB"]),
            "available": bool(np.isfinite(point_noise["NF"])),
            "model": NOISE_EXPERIMENTAL_JASPERSE,
            "noise_coordinates": point_gain["coordinates"],
            "inference_approximate": bool(point_noise["inference_approximate"]),
            "fit_relative_residual": float(point_noise["fit_relative_residual"]),
            **{key: float(point_noise[key]) for key in _JASPERSE_POINT_FIELDS},
        }
    gain_model_name = SEEDED_GAIN_MODELS[SEEDED_GAIN_LUMPED]
    display_axis = raw["raman_center_minus_GHz"] + gain_axis * 1e-3 if gain_active else raw["probe_axis_GHz"]
    if gain_active:
        gain_model_name = experimental_gain.get("display_name", gain_model)
        if gain_model != MODEL_ZEEMAN:
            gain_model_name += " · lumped-based calibration"
    elif gain_reference is not None:
        gain_model_name = SEEDED_GAIN_MODELS[SEEDED_GAIN_ZEEMAN24]
        gain_axis = gain_reference["internal_delta_mhz"]
        display_axis = gain_reference["probe_axis_GHz"]
        displayed_point = point_gain
    gain_point = {
        "G_s": float(displayed_point["G_s"]),
        "G_c": float(displayed_point["G_c"]),
        "two_photon_detuning_mhz": float(delta_mhz),
        "model": gain_model_name,
        "gain_basis": (experimental_gain.get("gain_quantity", "effective source power gain")
                       if gain_active else "atomic-medium power gain"),
        "phase_independent": True,
    }
    if whole is not None:
        gain_point["plane_wave"] = {key: float(plane_wave[key]) for key in ("G_s", "G_c")}
        gain_point["whole_beam"] = whole
        if whole.get("refused") is None:
            gain_point["gain_basis"] = "whole-beam power gain"
    if phase_view and not gain_axis[0]-1e-9 <= delta_mhz <= gain_axis[-1]+1e-9:
        gain_point.update(G_s=float("nan"), G_c=float("nan"))
    provenance = source.get("readout_source_provenance", {})
    statuses = {entry["floquet_status"] for entry in provenance.values()}
    if not statuses:
        statuses = {source.get("floquet_convergence", {}).get("status", "NOT_EVALUATED")}
    exact_coordinate = coordinate_status in {"NATIVE_SOURCE_GRID", "DENSE_POLE_READOUT_COORDINATES"}
    certification = "UNCERTIFIED_CALIBRATION_OR_SOURCE"
    if exact_coordinate and "UNCONVERGED" in statuses:
        certification = "FLOQUET_UNCONVERGED"
    elif exact_coordinate and statuses == {"CONVERGED"} and (not gain_active or lab_calibration):
        certification = ("FOCUSED_EXACT_MAXWELL_TESTED_CASES" if automatic_coordinates
                         else "LAB_AND_UNCALIBRATED_EXACT_COORDINATES")
    _attach_noise_sources(
        experimental_noise, noise_point, params,
        gain_source=(f"{GAIN_SOURCE_CALIBRATED}:{gain_model}" if gain_active
                     else GAIN_SOURCE_ZEEMAN24 if gain_reference is not None
                     else GAIN_SOURCE_LUMPED),
        gain_basis=gain_point["gain_basis"], coordinate_status=coordinate_status,
        calibration=experimental_gain if gain_active else None)
    matched = matched_noise_channel(
        source, params,
        gain_source=noise_point["noise_source"]["gain_source"],
        probe_GHz=float(op["probe_GHz"]),
        inside_axis=noise_point["noise_coordinates"] != UNAVAILABLE_OUTSIDE_GAIN_AXIS,
        input_gains=(noise_point["input_G_s"], noise_point["input_G_c"]),
        calibration=experimental_gain if gain_active else None)
    peak = None
    if np.isfinite(displayed_gs).any():
        i = int(np.nanargmax(np.where(np.isfinite(displayed_gs), displayed_gs, np.nan)))
        peak = {"G_s": float(displayed_gs[i]), "two_photon_detuning_mhz": float(gain_axis[i])}
    selection = noise_channel_selection(params)
    result = {
        "seeded_frequency": frequency,
        "phase_readout_input": (phase_noise, phase_axis),
        "atomic_operating_point": op,
        "gain_operating_point": gain_point,
        "gain_reference_model": gain_model_name,
        "model_transition": _seeded_gain_transition(
            params, gain_active=gain_active, gain_model=gain_model,
            zeeman_ran=gain_reference is not None),
        "gain_peak": peak,
        "gain_curve": {
            "probe_axis_GHz": display_axis,
            "internal_delta_mhz": gain_axis, "G_s": displayed_gs, "G_c": displayed_gc,
            "model": gain_model_name,
        },
        "experimental_gain_calibration": experimental_gain,
        "noise_model": NOISE_EXPERIMENTAL_JASPERSE,
        "readout_coordinate_status": coordinate_status,
        **({"readout_source_provenance": source.get(
                "readout_source_provenance", {"native": dict(source["response_estimator"])})}
           if automatic_coordinates and "response_estimator" in source else {}),
        "readout_certification_scope": certification,
        "noise_operating_point": noise_point,
        "matched_noise_channel": matched,
        "jasperse_readout": experimental_noise,
        "experimental_jasperse_readout": experimental_noise,
    }
    result["noise_channel_selection"] = {
        "version": NOISE_CHANNEL_SELECTOR_VERSION, "key": NOISE_CHANNEL_KEY,
        "selected": selection,
        "displayed_model": (NOISE_MATCHED_CHANNEL if selection == NOISE_CHANNEL_MATCHED
                            else NOISE_MICROSCOPIC_BETA if selection == NOISE_CHANNEL_BETA
                            else NOISE_EXPERIMENTAL_JASPERSE),
        "matched_available": bool(matched["available"]),
        "phase_scan": ("excluded: " + NO_PHASE_COVARIANCE if selection == NOISE_CHANNEL_MATCHED
                       else "excluded: " + NO_PHASE_COVARIANCE_BETA if selection == NOISE_CHANNEL_BETA
                       else "effective Jasperse covariance"),
    }
    if selection == NOISE_CHANNEL_MATCHED:
        result.update(
            noise_operating_point=_matched_display_point(noise_point, matched),
            effective_noise_operating_point=noise_point,
            displayed_noise_curve=_matched_display_curve(experimental_noise),
            noise_model=NOISE_MATCHED_CHANNEL, phase_readout_input=None)
    elif selection == NOISE_CHANNEL_BETA:
        beta = microscopic_beta_readout(raw, params, option=beta_option_selection(params))
        result["noise_channel_selection"].update(
            beta_option=beta["option"], beta_model_id=beta["model_id"],
            beta_available=beta["available"])
        result.update(
            microscopic_beta=beta,
            noise_operating_point=_beta_display_point(noise_point, beta),
            effective_noise_operating_point=noise_point,
            displayed_noise_curve=_beta_display_curve(experimental_noise),
            noise_model=NOISE_MICROSCOPIC_BETA, phase_readout_input=None)
    return result


def _plot_reference(axis, value, label):
    """Label the physical reference on the plot without adding a data trace."""
    axis.axhline(value, color="#47555a", lw=.8, ls=":")
    axis.annotate(label, xy=(.99, value), xycoords=axis.get_yaxis_transform(),
                  xytext=(0, 2), textcoords="offset points", ha="right",
                  va="bottom", fontsize=8, color="#34464b", clip_on=True,
                  bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=.7))


def _label_noise_axis(axis):
    _plot_reference(axis, 0.0, "0 dB (shot noise)")
    axis.set_ylabel("Intensity-difference noise [dB]")
