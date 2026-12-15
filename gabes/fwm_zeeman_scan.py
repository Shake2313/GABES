"""Shared Zeeman24 map and visual scan for uncalibrated seeded FWM.

Only the linear atomic response is approximated. All optical propagation,
power and stability masks, and effective Jasperse readouts use the usual
functions. Neither the map nor a visual scan supplies a precision spectrum.
"""
from __future__ import annotations

import json

import numpy as np

from . import (
    adaptive_scan, constants, doppler, fwm_chi_gain as propagation,
    fwm_zeeman_gain as gain, hyperfine, observables,
)
from . import fwm_zeeman_response as atom
from .schemes import fwm
from .schemes.fwm import readout
from .schemes.fwm.common import (
    MODE_SEEDED, MODE_SEEDED_LEGACY, SCAN_START_STRIDE, SEEDED_GAIN_ZEEMAN24, supports_map,
)


_DV = 2.0
_CUTOFF = 6.0
_CURVES = ("G_s", "G_c", "NF_dB")


def supports_preview(params):
    """Never swap a selected model or silently ignore a calibration."""
    return (supports_map(params) and params.get("seeded_gain_model") == SEEDED_GAIN_ZEEMAN24
            and params.get("probe_uw", 0.) > 0.)


def _context(params):
    # Match the app's kHz rounding order. With no native propagation snapshot,
    # propagate_response builds the same 64-segment overlap and depletion.
    return gain.context_from_params(params, legacy_hz_first=True)


def _check(diagnostics):
    residuals = [diagnostics["max_pump_normalized_residual"],
                 diagnostics["max_response_normalized_residual"]]
    if (not diagnostics["finite"] or not np.isfinite(residuals).all()
            or max(residuals) > 1e-8):
        raise ValueError("Zeeman24 atomic response failed its residual or finite check")
    return max(residuals)


def _row(raw, params, delta, atomic=None):
    if atomic is None:
        resolved = gain.build_response(raw, delta, velocity_step=_DV, velocity_cutoff=_CUTOFF)
    else:
        inputs = gain.atomic_inputs(raw, _DV, _CUTOFF)
        resolved = gain.propagate_response(raw, delta, inputs, atomic)
    residual = _check(resolved["corrected_atomic_response_diagnostics"])
    gains = readout.zeeman_reference_gains(raw, resolved)
    _, kp, kc = fwm.seeded_option_a_wavenumbers(raw["D_GHz"], resolved["probe_axis_GHz"])
    source = dict(raw, omega_probe_rad_s=constants.C_LIGHT * kp,
                  omega_conjugate_rad_s=constants.C_LIGHT * kc)
    noise = readout._zeeman_jasperse(source, params, gains)
    return dict(G_s=gains["G_s"], G_c=gains["G_c"], available=gains["available"],
                NF_dB=noise["NF_dB"], residual=residual)


def _union(raw, opd, delta):
    """Share velocity-resolved response and pump state, never gains or noise.

    The beat's small Doppler scale is anchored at the central OPD. The optical
    detuning and Maxwell weights use each row's own pump wave number.
    """
    inputs = gain.atomic_inputs(raw, _DV, _CUTOFF)
    temperature = inputs["T"]
    v, _ = doppler.velocity_grid(temperature, dv=_DV, cutoff_sigma=_CUTOFF)
    vmax = float(np.max(np.abs(v)))
    center = float(np.median(opd))
    k0 = fwm.seeded_option_a_wavenumbers(center, center)[0]
    k = np.array([fwm.seeded_option_a_wavenumbers(d, d)[0] for d in opd])
    offsets = 2 * np.pi * opd * 1e9
    step = k0 * _DV
    lo = np.min(offsets - k * vmax) - step
    hi = np.max(offsets + k * vmax) + step
    effective = np.arange(lo, hi + step, step)
    v_center = (2 * np.pi * center * 1e9 - effective) / k0
    prepared = atom.prepare_pump(
        constants.rabi_freq(inputs["pump_power_W"], inputs["pump_waist_m"]),
        effective, T=temperature, frequency_doppler_scale=1. - v_center / constants.C_LIGHT,
        mirror_pump=True, transit_rate=inputs["transit_rate"])
    response = atom.evaluate_prepared(
        prepared, delta * 2 * np.pi * 1e6, branch=raw["branch"],
        method=gain.DEFAULT_RESPONSE_METHOD, return_velocity_chi=True,
        compute_mean_pump=False)
    _check(response.diagnostics)
    velocity = (offsets[:, None] - effective) / k[:, None]
    sigma = constants.thermal_speed(temperature, constants.MASS_85RB)
    weights = np.where(abs(velocity) <= vmax + 1e-9, np.exp(-0.5 * (velocity / sigma)**2), 0.)
    weights /= weights.sum(axis=1, keepdims=True)
    # Contract only nonzero velocity slices and populated sectors[0] entries with
    # np.einsum (no optimize=True) to match exact summation order at high gain.
    vchi_t = np.ascontiguousarray(response.velocity_chi_matrix[0].transpose(1, 0, 2, 3)).reshape(effective.size, -1)
    idx0 = np.asarray(prepared.model.sectors[0], dtype=np.intp)
    pump_nz = np.ascontiguousarray(response.pump_state.reshape(effective.size, -1)[:, idx0])
    averaged = np.empty((opd.size, vchi_t.shape[1]), dtype=np.complex128)
    states_nz = np.empty((opd.size, idx0.size), dtype=np.complex128)
    for row_idx in range(opd.size):
        nz = np.flatnonzero(weights[row_idx] > 0.0)
        if nz.size:
            s = slice(int(nz[0]), int(nz[-1]) + 1)
            w = weights[row_idx, s]
            averaged[row_idx] = np.einsum("v,vk->k", w, vchi_t[s])
            states_nz[row_idx] = np.einsum("v,vk->k", w, pump_nz[s])
        else:
            averaged[row_idx] = 0.0
            states_nz[row_idx] = 0.0
    # Use the same conjugate-row convention as single-OPD calculations without
    # calling dataclasses.replace (which accesses omitted mean_pump_state).
    chi = averaged.reshape(opd.size, delta.size, 2, 2).copy()
    chi[..., 1, :] = chi[..., 1, :].conj()
    states_flat = np.zeros((opd.size, response.pump_state.shape[1] * response.pump_state.shape[2]), dtype=np.complex128)
    states_flat[:, idx0] = states_nz
    states = states_flat.reshape(opd.size, response.pump_state.shape[1], response.pump_state.shape[2])
    rows = [(x, state, response.diagnostics, response.provenance)
            for x, state in zip(chi, states)]
    return rows, dict(central_opd_ghz=center, shared_velocity_nodes=effective.size,
                      frequency_doppler_scale="central OPD", approximation="shared effective detuning")


def _axis(values, name):
    axis = np.atleast_1d(np.asarray(values, float))
    if axis.ndim != 1 or not axis.size or not np.isfinite(axis).all():
        raise ValueError(f"{name} must be a finite nonempty vector")
    return axis


def _contexts_for_opd(params, opd):
    if opd.size <= 1:
        return [_context(dict(params, opd=float(d))) for d in opd]
    base = _context(dict(params, opd=float(opd[0])))
    out = [base]
    for d in opd[1:]:
        df = float(d)
        out.append(dict(
            base,
            D_GHz=df,
            raman_center_minus_GHz=fwm.branch_center_GHz(df, -1),
            raman_center_plus_GHz=fwm.branch_center_GHz(df, 1),
        ))
    return out


def _rows_batched(contexts, params, delta, responses):
    """Evaluate 37x61 propagation, masks, and Jasperse readout in one batch."""
    chi_stack = np.stack([item[0] for item in responses], axis=0)
    diagnostics = responses[0][2]
    residual_norm = _check(diagnostics)

    raw0 = contexts[0]
    branch = int(raw0.get("branch", -1))
    line_residual = gain._line_strength_residual(raw0)
    density = hyperfine.number_density(raw0["temperature_K"])
    centers = np.array(
        [c["raman_center_minus_GHz"] if branch == -1 else c["raman_center_plus_GHz"] for c in contexts],
        dtype=float,
    )
    axis_2d = centers[:, None] + delta[None, :] * 1e-3

    n_opd = len(contexts)
    n_delta = delta.size
    kp_2d = np.empty((n_opd, n_delta), dtype=float)
    kc_2d = np.empty((n_opd, n_delta), dtype=float)
    mismatch_2d = np.empty((n_opd, n_delta), dtype=float)
    angle = raw0["pump_probe_angle_deg"]
    for i, raw in enumerate(contexts):
        d = raw["D_GHz"]
        ax = axis_2d[i]
        _, kp_2d[i], kc_2d[i] = fwm.seeded_option_a_wavenumbers(d, ax)
        # The pump-index term is scalar per OPD, including at zero power.
        pump_index, _ = gain.pump_phase_mismatch(raw, responses[i][1])
        mismatch_2d[i] = fwm.seeded_phase_mismatch_z(d, ax, angle_deg=angle) + pump_index

    snapshot = raw0.get("propagation_snapshot")
    if snapshot is not None:
        segment_profile = np.asarray(snapshot["segment_profile"], float)
        dynamic = bool(snapshot["dynamic_depletion"])
        area_ratio = float(snapshot["conjugate_power_ratio"])
    else:
        segment_profile = fwm._gaussian_overlap_profile(
            fwm.ULTRA_PROPAGATION_SEGMENTS, raw0["cell_length_m"],
            raw0["w_pump_m"], raw0["w_probe_m"], angle,
        )
        dynamic = True
        area_ratio = float(raw0.get("w_conjugate_m", raw0["w_probe_m"]) / raw0["w_probe_m"]) ** 2

    chi_flat = chi_stack.reshape(-1, 2, 2)
    matrix = observables._gain_matrix_from_chi(
        chi_flat[:, 0, 0], chi_flat[:, 0, 1],
        chi_flat[:, 1, 0], chi_flat[:, 1, 1],
        kp_2d.ravel(), kc_2d.ravel(), density, constants.DIPOLE_D1,
        line_residual / 3.0, delta_k_z=mismatch_2d.ravel(),
    )
    gs_flat, gc_flat, clipped_flat = propagation.propagate(
        matrix, raw0["cell_length_m"], segment_profile,
        raw0["input_pump_power_W"], raw0["input_seed_power_W"], area_ratio, dynamic,
    )
    gains = readout.zeeman_reference_gains(raw0, dict(
        G_s=gs_flat.reshape(n_opd, n_delta), G_c=gc_flat.reshape(n_opd, n_delta),
        stability_clipped=clipped_flat.reshape(n_opd, n_delta),
        zeeman_response_provenance=responses[0][3],
    ))
    source = dict(raw0, omega_probe_rad_s=constants.C_LIGHT * kp_2d,
                  omega_conjugate_rad_s=constants.C_LIGHT * kc_2d)
    noise = readout._zeeman_jasperse(source, params, gains)
    return dict(G_s=gains["G_s"], G_c=gains["G_c"], NF_dB=noise["NF_dB"],
                available=gains["available"], residual=residual_norm)


def map_scan(params, *, opd_ghz=None, delta_mhz=None, exact=False):
    """Gain and effective noise arrays indexed by OPD and then internal delta.

    Pass exact=True for independent OPD rows and every selected point.
    Laboratory TPD is the negative of the internal delta.
    """
    if not supports_map(params):
        raise ValueError("The Zeeman24 map requires uncalibrated seeded intensity difference")
    opd = _axis(np.arange(20, 201, 5) / 100 if opd_ghz is None else opd_ghz, "OPD")
    delta = _axis(np.arange(-150., 151., 5.) if delta_mhz is None else delta_mhz, "delta")
    contexts = _contexts_for_opd(params, opd)
    if len(contexts) > 1 and not exact:
        raw0 = contexts[0]
        segment_profile = fwm._gaussian_overlap_profile(
            fwm.ULTRA_PROPAGATION_SEGMENTS, raw0["cell_length_m"],
            raw0["w_pump_m"], raw0["w_probe_m"], raw0["pump_probe_angle_deg"],
        )
        area_ratio = float(raw0.get("w_conjugate_m", raw0["w_probe_m"]) / raw0["w_probe_m"]) ** 2
        shared_snapshot = dict(
            segment_profile=segment_profile,
            dynamic_depletion=True,
            conjugate_power_ratio=area_ratio,
        )
        for raw in contexts:
            raw.setdefault("propagation_snapshot", shared_snapshot)
    if exact or opd.size == 1:
        responses, info = [None] * len(opd), dict(approximation=None)
        rows = [_row(raw, params, delta, atomic) for raw, atomic in zip(contexts, responses)]
        curves = {key: np.stack([row[key] for row in rows]) for key in (*_CURVES, "available")}
        max_res = max(row["residual"] for row in rows)
    else:
        responses, info = _union(contexts[0], opd, delta)
        batched = _rows_batched(contexts, params, delta, responses)
        curves = {key: batched[key] for key in (*_CURVES, "available")}
        max_res = batched["residual"]
    provenance = dict(info, model=SEEDED_GAIN_ZEEMAN24, velocity_step_m_s=_DV,
                      velocity_cutoff_sigma=_CUTOFF, exact=info["approximation"] is None,
                      max_normalized_residual=max_res)
    return dict(opd_ghz=opd.copy(), delta_mhz=delta.copy(), **curves, provenance=provenance)


def _reject(predicted, solved, relative_tolerance):
    """Reject failed midpoint predictions in displayed units.

    Keep all midpoints as nodes. Require a margin on the measured scale for
    unresolved flanks, and never use a masked midpoint to accept an interval.
    """
    size = predicted["available"].size
    bad = ~predicted["available"] | ~solved["available"][-size:]
    for key in _CURVES:
        curve = solved[key]
        finite = curve[np.isfinite(curve)]
        reference = curve[-size:]
        estimate = predicted[key]
        bad |= np.isfinite(reference) != np.isfinite(estimate)
        if finite.size:
            tolerance = relative_tolerance * np.ptp(finite) / 2
            bad |= abs(reference - estimate) > tolerance
    return bad


def preview_scan(params, *, tolerance=0.01, max_rounds=6):
    """Visual scan on the selected model's native axis. No precision readout.

    At stride 32 six rounds suffice to solve every sample in any interval
    that keeps failing. Smaller round caps surface unresolved intervals.
    """
    from .preview import checkpoint

    if not supports_preview(params):
        raise ValueError("Preview requires uncalibrated Zeeman24 seeded intensity difference")
    if not 0. < tolerance <= 1. or type(max_rounds) is not int or max_rounds < 1:
        raise ValueError("A positive visual tolerance up to one and at least one round are required")
    scheme = fwm.FWMScheme()
    inputs = scheme._seeded_compute_inputs(dict(scheme.defaults(), **params))
    raw = _context(params)
    axis = fwm.probe_scan_axis_GHz(
        raw["D_GHz"], inputs["coarse_points"], inputs["fine_points"],
        scan_min=inputs["scan_min"], scan_max=inputs["scan_max"], branches=(raw["branch"],))
    delta = (axis - raw["raman_center_minus_GHz"]) * 1e3
    encoded = json.dumps(gain.atomic_inputs(raw, _DV, _CUTOFF), sort_keys=True, allow_nan=False)
    chi = np.empty((delta.size, 2, 2), complex)
    max_residual = 0.
    pump = None

    def solve(rows):
        nonlocal pump, max_residual
        checkpoint()
        response, state, diagnostics, provenance = gain._atomic_response(
            encoded, tuple(delta[rows]), raw["branch"], gain.DEFAULT_RESPONSE_METHOD, short_sweeps=True)
        max_residual = max(max_residual, _check(diagnostics))
        chi[rows] = response
        pump = state, diagnostics, provenance

    def disagrees(nodes, candidates):
        predicted = adaptive_scan.cubic_spline(delta[nodes], chi[nodes], delta[candidates])
        estimate = _row(raw, params, delta[candidates], (predicted, *pump))
        known = np.concatenate([nodes, candidates])
        solved = _row(raw, params, delta[known], (chi[known], *pump))
        return _reject(estimate, solved, tolerance)

    nodes, rounds, pending = adaptive_scan.refine_scan_nodes(
        len(delta), solve, disagrees, x=delta, start_stride=SCAN_START_STRIDE,
        max_rounds=max_rounds, return_pending=True)
    checkpoint()
    unsolved = np.ones(delta.size, bool)
    unsolved[nodes] = False
    if unsolved.any():
        chi[unsolved] = adaptive_scan.cubic_spline(delta[nodes], chi[nodes], delta[unsolved])
    row = _row(raw, params, delta, (chi, *pump))
    # Depletion can drive adjacent samples across the power or stability
    # boundary even when both endpoints have similar gains. Re-solve the
    # entire original stride around any masked or strongly depleted sample.
    high_transfer = ((row["G_s"] + row["G_c"] - 1.) * raw["input_seed_power_W"]
                     >= .5 * raw["input_pump_power_W"])
    risk = ~row["available"] | high_transfer
    near_limit = np.convolve(risk, np.ones(2 * SCAN_START_STRIDE + 1), "same") > 0
    forced = np.flatnonzero(unsolved & near_limit)
    if forced.size:
        solve(forced)
        row = _row(raw, params, delta, (chi, *pump))
    provenance = dict(
        model=SEEDED_GAIN_ZEEMAN24, method=gain.DEFAULT_RESPONSE_METHOD,
        velocity_step_m_s=_DV, velocity_cutoff_sigma=_CUTOFF,
        approximation="cubic spline of complex positive-frequency susceptibility",
        solved_nodes=nodes.size + forced.size, mask_guard_nodes=forced.size,
        display_points=delta.size, rounds=rounds,
        pending_intervals=pending, tolerance=tolerance, max_normalized_residual=max_residual)
    return dict(delta_mhz=delta, probe_axis_GHz=axis, **row,
                converged=not pending, provenance=provenance)
