"""Effective Jasperse noise for the experimental FWM tool.

The two gains do not identify three distributed-medium parameters.  We close
that ambiguity with a user-selected common loss, then put the remaining loss
in one arm.  This is an explicit experimental approximation, independent of
the microscopic Grand Challenge noise calculation.
"""

from functools import lru_cache
import math

import numpy as np

from . import constants, kernels
from .jasperse import jasperse_distributed_noise, seed_noise_components
from .kernels import njit, register_jitable


# Sim et al. reference detector and post-cell optics, also used by the schema.
QE_DETECTOR = 0.92
SEEDED_POST_CELL_LOSS_PCT = 5.5

MODEL_ID = "effective_jasperse_common_plus_asymmetric_loss_v1"
MIN_GAIN = 1e-24

# Noise-source descriptor: one record of what an NF value assumes and why a
# value is unavailable. Metadata only; the arithmetic above is unchanged.
NOISE_SOURCE_VERSION = 1
GAIN_SOURCE_LUMPED = "uncalibrated_lumped"
GAIN_SOURCE_ZEEMAN24 = "uncalibrated_zeeman24"
GAIN_SOURCE_CALIBRATED = "calibrated"
UNAVAILABLE_OUTSIDE_GAIN_AXIS = "OUTSIDE_GAIN_AXIS"
UNAVAILABLE_WITHHELD_GAIN = "WITHHELD_GAIN_INPUT"
UNAVAILABLE_DARK = "NO_DETECTED_BRIGHT_OUTPUT"
UNAVAILABLE_NONFINITE = "NONFINITE_NOISE"
_UNAVAILABLE_TEXT = {
    UNAVAILABLE_OUTSIDE_GAIN_AXIS: "The selected detuning lies outside the gain axis.",
    UNAVAILABLE_WITHHELD_GAIN: ("The gain model withheld this input (masked or invalid gains); "
                                "no effective medium is inferred from a placeholder."),
    UNAVAILABLE_DARK: "No bright output is detected, so the normalized NF is undefined.",
    UNAVAILABLE_NONFINITE: "The effective inverse returned a non-finite NF.",
}
DETECTION_PLANE = ("detector, after one thinning per arm applied once after the "
                   "distributed cell channel")
MAX_LOG_DETERMINANT = 300.0
_EPS = float(np.finfo(float).eps)


def _uniform_gains(squeeze, log_determinant, *, probe_loss):
    """Stable first-column gains for one-arm uniform loss.

    The generator has one diagonal -q and one zero.  Computing its exponential
    through the two eigenvalues avoids overflow of cosh(r) times exp(-q/2).
    """
    half_loss = 0.5 * log_determinant
    radius = np.hypot(squeeze, half_loss)
    if radius == 0.0:
        return 1.0, 0.0
    positive = np.exp(-half_loss + radius)
    negative = np.exp(-half_loss - radius)
    large_weight = 0.5 * (1.0 + half_loss / radius)
    small_weight = 0.5 * squeeze * squeeze / (radius * (radius + half_loss))
    probe = (positive * small_weight + negative * large_weight
             if probe_loss else
             positive * large_weight + negative * small_weight)
    conjugate = (positive - negative) * squeeze / (2.0 * radius)
    return probe * probe, conjugate * conjugate


def _bounded_loss_approximation(gp, gc, *, probe_loss):
    """Preserve the dominant target using the largest representable loss.

    An almost absent conjugate alongside probe amplification can require an
    arbitrarily large conjugate loss coefficient.  Replacing it with a
    lossless amplifier would invent a bright conjugate and optimistic NF.
    Instead retain the distributed reservoir and solve its mixing strength;
    report the remaining gain mismatch as an approximation.
    """
    from scipy.optimize import brentq

    target = gc if probe_loss else gp
    channel = 1 if probe_loss else 0

    def objective(squeeze):
        return _uniform_gains(squeeze, MAX_LOG_DETERMINANT,
                              probe_loss=probe_loss)[channel] - target

    upper = max(1.0, np.arcsinh(np.sqrt(gc)),
                np.arccosh(np.sqrt(max(gp, 1.0))))
    while objective(upper) < 0.0:
        upper *= 2.0
    return brentq(objective, 0.0, upper, xtol=1e-12)


def _log_transfer(u, v, log_determinant):
    """Symmetric log(M), knowing M00=u, M10=v and det(M)>0.

    The small eigenvalue is obtained from the determinant rather than by
    subtracting nearly equal eigenvalues.  Eigenvector weights likewise avoid
    cancellation for weak conjugate gain.
    """
    determinant = np.exp(-log_determinant)
    w = (determinant + v * v) / u
    radius = np.hypot(u - w, 2.0 * v)
    if radius == 0.0:
        return np.log(u), 0.0, np.log(w)
    large = 0.5 * (u + w + radius)
    log_large = np.log(large)
    log_small = -log_determinant - log_large
    if u >= w:
        plus_probe = 0.5 * (1.0 + (u - w) / radius)
        minus_probe = 2.0 * v * v / (radius * (radius + u - w))
    else:
        plus_probe = 2.0 * v * v / (radius * (radius + w - u))
        minus_probe = 0.5 * (1.0 + (w - u) / radius)
    diagonal_probe = plus_probe * log_large + minus_probe * log_small
    diagonal_conjugate = minus_probe * log_large + plus_probe * log_small
    mixing = (log_large - log_small) * v / radius
    return diagonal_probe, mixing, diagonal_conjugate


def _infer_point(probe_gain, conjugate_gain, common_transmission):
    from scipy.optimize import brentq

    gp = max(float(probe_gain) / common_transmission, MIN_GAIN)
    gc = max(float(conjugate_gain) / common_transmission, 0.0)
    if gc == 0.0 and gp <= 1.0:
        return 0.0, common_transmission * gp, common_transmission, False
    # Exact lossless limit, including very high gain where subtraction loses
    # small absolute errors.  The residual is reported against original gains.
    if abs(gp - gc - 1.0) <= 8 * np.finfo(float).eps * max(gp, gc, 1.0):
        return np.arcsinh(np.sqrt(gc)), common_transmission, common_transmission, False
    probe_loss = gp - gc <= 1.0
    u, v = np.sqrt(gp), np.sqrt(max(gc, MIN_GAIN))

    def lossless_diagonal(q):
        ap, _, ac = _log_transfer(u, v, q)
        return ac if probe_loss else ap

    # q=-log(det M).  One log(M) diagonal is zero; the other is -q.
    # Factoring the common transmission is exact because scalar damping
    # commutes with both mixing and asymmetric loss.
    low, high = lossless_diagonal(0.0), lossless_diagonal(MAX_LOG_DETERMINANT)
    if low >= 0.0 and high <= 0.0:
        q = brentq(lossless_diagonal, 0.0, MAX_LOG_DETERMINANT, xtol=1e-11)
        _, squeeze, _ = _log_transfer(u, v, q)
        asymmetric = np.exp(-2.0 * q)
        return (squeeze,
                common_transmission * (asymmetric if probe_loss else 1.0),
                common_transmission * (1.0 if probe_loss else asymmetric), False)
    squeeze = _bounded_loss_approximation(gp, gc, probe_loss=probe_loss)
    asymmetric = np.exp(-2.0 * MAX_LOG_DETERMINANT)
    return (squeeze,
            common_transmission * (asymmetric if probe_loss else 1.0),
            common_transmission * (1.0 if probe_loss else asymmetric), True)


@register_jitable
def _uniform_gains_nb(squeeze, log_determinant, probe_loss):
    half_loss = 0.5 * log_determinant
    radius = math.hypot(squeeze, half_loss)
    if radius == 0.0:
        return 1.0, 0.0
    positive = math.exp(-half_loss + radius)
    negative = math.exp(-half_loss - radius)
    large_weight = 0.5 * (1.0 + half_loss / radius)
    small_weight = 0.5 * squeeze * squeeze / (radius * (radius + half_loss))
    if probe_loss:
        probe = positive * small_weight + negative * large_weight
    else:
        probe = positive * large_weight + negative * small_weight
    conjugate = (positive - negative) * squeeze / (2.0 * radius)
    return probe * probe, conjugate * conjugate


@register_jitable
def _log_transfer_nb(u, v, log_determinant):
    determinant = math.exp(-log_determinant)
    w = (determinant + v * v) / u
    radius = math.hypot(u - w, 2.0 * v)
    if radius == 0.0:
        return math.log(u), 0.0, math.log(w)
    large = 0.5 * (u + w + radius)
    log_large = math.log(large)
    log_small = -log_determinant - log_large
    if u >= w:
        plus_probe = 0.5 * (1.0 + (u - w) / radius)
        minus_probe = 2.0 * v * v / (radius * (radius + u - w))
    else:
        plus_probe = 2.0 * v * v / (radius * (radius + w - u))
        minus_probe = 0.5 * (1.0 + (w - u) / radius)
    diagonal_probe = plus_probe * log_large + minus_probe * log_small
    diagonal_conjugate = minus_probe * log_large + plus_probe * log_small
    mixing = (log_large - log_small) * v / radius
    return diagonal_probe, mixing, diagonal_conjugate


@njit(native="infer_batch", cache=True)
def _infer_batch_nb(probe_values, conjugate_values, common):
    n = len(probe_values)
    out = np.empty((4, n), np.float64)
    rtol = 4.0 * _EPS
    for idx in range(n):
        gp = probe_values[idx] / common
        if gp < MIN_GAIN:
            gp = MIN_GAIN
        gc = conjugate_values[idx] / common
        if gc < 0.0:
            gc = 0.0
        if gc == 0.0 and gp <= 1.0:
            out[0, idx] = 0.0
            out[1, idx] = common * gp
            out[2, idx] = common
            out[3, idx] = 0.0
            continue
        mx_g = gp if gp > gc else gc
        if mx_g < 1.0:
            mx_g = 1.0
        if abs(gp - gc - 1.0) <= 8.0 * _EPS * mx_g:
            out[0, idx] = math.asinh(math.sqrt(gc))
            out[1, idx] = common
            out[2, idx] = common
            out[3, idx] = 0.0
            continue
        probe_loss = gp - gc <= 1.0
        u = math.sqrt(gp)
        v = math.sqrt(gc if gc > MIN_GAIN else MIN_GAIN)
        ap_lo, _, ac_lo = _log_transfer_nb(u, v, 0.0)
        low = ac_lo if probe_loss else ap_lo
        ap_hi, _, ac_hi = _log_transfer_nb(u, v, MAX_LOG_DETERMINANT)
        high = ac_hi if probe_loss else ap_hi
        if low >= 0.0 and high <= 0.0:
            xpre = 0.0
            xcur = MAX_LOG_DETERMINANT
            fpre = low
            fcur = high
            if fpre == 0.0:
                q = xpre
            elif fcur == 0.0:
                q = xcur
            else:
                xblk = xpre
                fblk = fpre
                spre = 0.0
                scur = 0.0
                for _ in range(100):
                    if fpre != 0.0 and fcur != 0.0 and ((fpre < 0.0) != (fcur < 0.0)):
                        xblk = xpre
                        fblk = fpre
                        spre = xcur - xpre
                        scur = spre
                    if abs(fblk) < abs(fcur):
                        xpre = xcur
                        xcur = xblk
                        xblk = xpre
                        fpre = fcur
                        fcur = fblk
                        fblk = fpre
                    delta = (1e-11 + rtol * abs(xcur)) * 0.5
                    sbis = (xblk - xcur) * 0.5
                    if fcur == 0.0 or abs(sbis) <= delta:
                        break
                    if abs(spre) > delta and abs(fcur) < abs(fpre):
                        if xpre == xblk:
                            stry = -fcur * (xcur - xpre) / (fcur - fpre)
                        else:
                            dpre = (fpre - fcur) / (xpre - xcur)
                            dblk = (fblk - fcur) / (xblk - xcur)
                            stry = -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre))
                        if 2.0 * abs(stry) < min(abs(spre), 3.0 * abs(sbis) - delta):
                            spre = scur
                            scur = stry
                        else:
                            spre = sbis
                            scur = sbis
                    else:
                        spre = sbis
                        scur = sbis
                    xpre = xcur
                    fpre = fcur
                    if abs(scur) > delta:
                        xcur += scur
                    else:
                        xcur += delta if sbis > 0.0 else -delta
                    ap_q, _, ac_q = _log_transfer_nb(u, v, xcur)
                    fcur = ac_q if probe_loss else ap_q
                q = xcur
            _, squeeze, _ = _log_transfer_nb(u, v, q)
            asymmetric = math.exp(-2.0 * q)
            out[0, idx] = squeeze
            out[1, idx] = common * (asymmetric if probe_loss else 1.0)
            out[2, idx] = common * (1.0 if probe_loss else asymmetric)
            out[3, idx] = 0.0
            continue
        target = gc if probe_loss else gp
        ch = 1 if probe_loss else 0
        upper = 1.0
        s_gc = math.asinh(math.sqrt(gc))
        if s_gc > upper:
            upper = s_gc
        s_gp = math.acosh(math.sqrt(gp if gp > 1.0 else 1.0))
        if s_gp > upper:
            upper = s_gp
        g0, g1 = _uniform_gains_nb(0.0, MAX_LOG_DETERMINANT, probe_loss)
        f_lo = (g1 if ch == 1 else g0) - target
        g0, g1 = _uniform_gains_nb(upper, MAX_LOG_DETERMINANT, probe_loss)
        f_hi = (g1 if ch == 1 else g0) - target
        while f_hi < 0.0:
            upper *= 2.0
            g0, g1 = _uniform_gains_nb(upper, MAX_LOG_DETERMINANT, probe_loss)
            f_hi = (g1 if ch == 1 else g0) - target
            if not math.isfinite(f_hi):
                out[0, idx] = math.nan
                break
        if not math.isfinite(f_hi):
            return out, False
        xpre = 0.0
        xcur = upper
        fpre = f_lo
        fcur = f_hi
        if fpre == 0.0:
            squeeze = xpre
        elif fcur == 0.0:
            squeeze = xcur
        else:
            xblk = xpre
            fblk = fpre
            spre = 0.0
            scur = 0.0
            for _ in range(100):
                if fpre != 0.0 and fcur != 0.0 and ((fpre < 0.0) != (fcur < 0.0)):
                    xblk = xpre
                    fblk = fpre
                    spre = xcur - xpre
                    scur = spre
                if abs(fblk) < abs(fcur):
                    xpre = xcur
                    xcur = xblk
                    xblk = xpre
                    fpre = fcur
                    fcur = fblk
                    fblk = fpre
                delta = (1e-12 + rtol * abs(xcur)) * 0.5
                sbis = (xblk - xcur) * 0.5
                if fcur == 0.0 or abs(sbis) <= delta:
                    break
                if abs(spre) > delta and abs(fcur) < abs(fpre):
                    if xpre == xblk:
                        stry = -fcur * (xcur - xpre) / (fcur - fpre)
                    else:
                        dpre = (fpre - fcur) / (xpre - xcur)
                        dblk = (fblk - fcur) / (xblk - xcur)
                        stry = -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre))
                    if 2.0 * abs(stry) < min(abs(spre), 3.0 * abs(sbis) - delta):
                        spre = scur
                        scur = stry
                    else:
                        spre = sbis
                        scur = sbis
                else:
                    spre = sbis
                    scur = sbis
                xpre = xcur
                fpre = fcur
                if abs(scur) > delta:
                    xcur += scur
                else:
                    xcur += delta if sbis > 0.0 else -delta
                g0, g1 = _uniform_gains_nb(xcur, MAX_LOG_DETERMINANT, probe_loss)
                fcur = (g1 if ch == 1 else g0) - target
            squeeze = xcur
        asymmetric = math.exp(-2.0 * MAX_LOG_DETERMINANT)
        out[0, idx] = squeeze
        out[1, idx] = common * (asymmetric if probe_loss else 1.0)
        out[2, idx] = common * (1.0 if probe_loss else asymmetric)
        out[3, idx] = 1.0
    return out, True


@lru_cache(maxsize=64)
def _cached_parameters(probe_values, conjugate_values, common_loss_pct):
    common = 1.0 - common_loss_pct / 100.0
    if kernels.NUMBA_AVAILABLE and len(probe_values) >= 16:
        out, ok = _infer_batch_nb(
            np.asarray(probe_values, dtype=np.float64),
            np.asarray(conjugate_values, dtype=np.float64),
            common,
        )
        if ok:
            return out
    rows = [_infer_point(gp, gc, common)
            for gp, gc in zip(probe_values, conjugate_values)]
    return np.asarray(rows, dtype=float).T


def effective_parameters(probe_gain, conjugate_gain, *, common_loss_pct=0.0):
    """Infer an effective uniform medium with a declared common-loss closure.

    A fixed common loss supplies the otherwise unidentified third parameter.
    Remaining probe-only or conjugate-only loss is selected by the signed
    gain difference after removal of the common transmission.  Returned
    arrays are fresh; cached inference never depends on seed RIN or detection.
    """
    gp, gc = np.broadcast_arrays(np.asarray(probe_gain, dtype=float),
                                 np.asarray(conjugate_gain, dtype=float))
    if np.any(~np.isfinite(gp)) or np.any(~np.isfinite(gc)):
        raise ValueError("effective Jasperse gains must be finite")
    if np.any(gp < 0.0) or np.any(gc < 0.0):
        raise ValueError("effective Jasperse gains must be nonnegative")
    loss = float(common_loss_pct)
    if not np.isfinite(loss) or not 0.0 <= loss < 100.0:
        raise ValueError("common in-cell loss must be finite and in [0,100)%")
    inferred = _cached_parameters(tuple(gp.ravel()), tuple(gc.ravel()), loss)
    squeeze, ta, tb, approximate = [row.reshape(gp.shape).copy() for row in inferred]
    return {
        "effective_squeeze": squeeze,
        "probe_transmission": ta,
        "conjugate_transmission": tb,
        "inference_approximate": approximate.astype(bool),
        "assumed_common_loss_pct": loss,
        "closure": "fixed common loss plus minimum one-arm asymmetric distributed loss",
    }


def _external_efficiency_inputs(raw, params):
    """Resolve total efficiency, its optional factors and their provenance.

    The settings-only API (raw=None) defaults to the reference optics. A
    stored spectrum without explicit controls retains its own eta. Keep the
    two legacy product orders to avoid changing their last bit.
    """
    default_qe_pct = QE_DETECTOR * 100.0
    if "after_cell_eff_pct" in params:
        after = float(params["after_cell_eff_pct"]) / 100.0
        qe = float(params.get("qe_pct", default_qe_pct)) / 100.0
        if not (0.0 <= after <= 1.0 and 0.0 <= qe <= 1.0):
            label = "detector QE" if raw is None else "QE"
            raise ValueError(f"after-cell transmission and {label} must be in [0,100]%")
        return after * qe, after, qe, "post_cell_transmission_times_QE"

    loss = float(params.get("loss_pct", SEEDED_POST_CELL_LOSS_PCT))
    qe_pct = float(params.get("qe_pct", default_qe_pct))
    direct = params.get("detection_eff_pct")
    if direct is not None:
        if (np.isclose(loss, SEEDED_POST_CELL_LOSS_PCT, rtol=0.0, atol=1e-12)
                and np.isclose(qe_pct, default_qe_pct, rtol=0.0, atol=1e-12)):
            return float(direct) / 100.0, None, None, "total_efficiency_override"
    elif raw is not None and "loss_pct" not in params and "qe_pct" not in params:
        return float(raw.get("eta", 1.0)), None, None, "raw_external_efficiency"

    after, qe = 1.0 - loss / 100.0, qe_pct / 100.0
    legacy = qe * after if raw is None else after * qe_pct / 100.0
    return legacy, after, qe, "post_cell_transmission_times_QE"


def experimental_jasperse_readout(raw, params, *, gains=None):
    """Evaluate effective two-arm distributed-loss NF over the entire scan.

    ``gains`` may supply the empirical gain-calibrated spectrum.  In that case
    its pump-off-reference units are adopted as effective source-gain units;
    this declared phenomenological identification is not an atomic covariance
    measurement. Both reservoir contributions are included. The fitted and
    input G_s/G_c fields are power ratios relative to the input probe.
    Quantum transfer coefficients and detected gains use photon flux.
    """
    source = raw if gains is None else gains
    gp, gc = np.broadcast_arrays(np.asarray(source["G_s"], dtype=float),
                                 np.asarray(source["G_c"], dtype=float))
    omega_probe = np.broadcast_to(raw.get("omega_probe_rad_s", constants.OMEGA_D1), gp.shape)
    # Old spectra and ideal equal-frequency fixtures have no second carrier.
    omega_conjugate = np.broadcast_to(raw.get("omega_conjugate_rad_s", omega_probe), gp.shape)
    if not np.all(np.isfinite(omega_conjugate) & (omega_conjugate > 0.0)):
        raise ValueError("conjugate angular frequency must be finite and positive")
    seed = seed_noise_components(
        np.broadcast_to(raw.get("input_seed_power_W", float(params.get("probe_uw", 8.0)) * 1e-6),
                        gp.shape),
        omega_probe,
        classical_rin_per_Hz=float(params.get("seed_classical_rin_scaled", 0.0)) * 1e-14)
    # One detected photon contributes one photocount regardless of its energy.
    # The measured power gains use the input probe as the denominator for both arms.
    photon_to_power = omega_conjugate / omega_probe
    effective = effective_parameters(
        gp, gc / photon_to_power, common_loss_pct=params.get("jasperse_loss_pct", 0.0))
    eta, optical_transmission, qe, efficiency_mode = _external_efficiency_inputs(raw, params)
    result = jasperse_distributed_noise(
        effective["effective_squeeze"], effective["probe_transmission"],
        effective["conjugate_transmission"], seed_fano=seed["seed_fano"],
        probe_efficiency=eta, conjugate_efficiency=eta)
    # Inference uses a positive floor only to parameterize exactly dark
    # samples; such a floor must not create a detected bright NF.
    bright = (gp + gc > 0.0) & (eta > 0.0)
    nf = np.where(bright, result["NF"], np.nan)
    db = np.where(bright, result["squeezing_degree_dB"], np.nan)
    fit_gs = np.abs(result["transfer"][..., 0, 0]) ** 2
    fit_gc_flux = np.abs(result["transfer"][..., 1, 0]) ** 2
    fit_gc = fit_gc_flux * photon_to_power
    residual = np.maximum(np.abs(fit_gs - gp) / np.maximum(gp, 1e-12),
                          np.abs(fit_gc - gc) / np.maximum(gc, 1e-12))
    status = np.where(bright, "EFFECTIVE_JASPERSE_ESTIMATE", "NO_DETECTED_BRIGHT_OUTPUT")
    status = np.where(bright & effective["inference_approximate"],
                      "EFFECTIVE_JASPERSE_GAIN_APPROXIMATION", status)
    return dict(result, **effective, NF=nf, NF_dB=db, squeezing_degree_dB=db, seed_noise=seed,
                eta_after_cell_QE=eta, model_id=MODEL_ID, status=status,
                detection_efficiency_ledger={
                    "location": "one thinning operation per arm after the distributed cell channel",
                    "mode": efficiency_mode,
                    "effective_arm_efficiencies": (eta, eta),
                    "optical_transmission_applied_in_product": optical_transmission,
                    "quantum_efficiency_applied_in_product": qe,
                },
                conjugate_photon_flux_gain=fit_gc_flux,
                input_conjugate_photon_flux_gain=gc / photon_to_power,
                photon_flux_basis=("resolved optical carriers" if "omega_conjugate_rad_s" in raw
                                   else "equal-frequency assumption for missing conjugate carrier"),
                fit_relative_residual=residual, G_s=fit_gs, G_c=fit_gc,
                input_G_s=gp.copy(), input_G_c=gc.copy(),
                empirical_gain_calibration_applied=bool(source.get("applied", False)),
                gain_basis=source.get("gain_quantity", "atomic-medium power gain"),
                scope=("Experimental effective uniform real phase-matched Jasperse model; "
                       "fixed common-loss closure and both distributed vacuum reservoirs; "
                       "not a microscopic atomic or finite-RF covariance prediction"))


def withhold_invalid_rows(readout, valid):
    """Mask every value inferred from a placeholder gain on withheld rows.

    A caller that must evaluate a full array (Zeeman24 masked rows) fills
    invalid gains with a placeholder.  The effective medium, transfer,
    covariance and fitted gains derived from it are not parameters of the
    model, so they become NaN with status ``WITHHELD_GAIN_INPUT``.  Seed noise,
    efficiencies and the caller's own input gains are left untouched.
    """
    valid = np.asarray(valid, dtype=bool)
    keep = {"input_G_s", "input_G_c", "status", "inference_approximate"}
    for key, value in list(readout.items()):
        if key in keep or not isinstance(value, (np.ndarray, np.floating)):
            continue
        value = np.asarray(value)
        if value.shape[:valid.ndim] != valid.shape or value.dtype.kind != "f":
            continue
        mask = valid.reshape(valid.shape + (1,) * (value.ndim - valid.ndim))
        readout[key] = np.where(mask, value, np.nan)
    readout["inference_approximate"] = np.where(
        valid, readout["inference_approximate"], False)
    readout["status"] = np.where(valid, readout["status"], UNAVAILABLE_WITHHELD_GAIN)
    return readout


def point_unavailable_reason(*, inside_axis, input_gains, efficiency, nf):
    """Reason code for an unavailable selected-point NF, or None if available."""
    if not inside_axis:
        return UNAVAILABLE_OUTSIDE_GAIN_AXIS
    gains = np.asarray(input_gains, dtype=float)
    if not np.all(np.isfinite(gains)):
        return UNAVAILABLE_WITHHELD_GAIN
    if float(np.sum(gains)) <= 0.0 or float(efficiency) <= 0.0:
        return UNAVAILABLE_DARK
    if not (np.isfinite(nf) and nf > 0.0):
        return UNAVAILABLE_NONFINITE
    return None


def noise_source_descriptor(kind, *, gain_source, gain_basis, coordinates,
                            common_loss_pct, efficiency_ledger, available,
                            reason=None, calibration=None, reference_plane=None,
                            row_status_counts=None):
    """One JSON-safe record of the NF source: model, planes, assumptions, status.

    ``kind`` is ``"selected_point"`` or ``"scan_curve"``.  ``gain_source`` is
    one of the ``GAIN_SOURCE_*`` labels, with the calibration model appended
    for calibrated gains.  ``coordinates`` says how the value was obtained on
    the detuning axis.  ``reason`` is a code from ``point_unavailable_reason``
    (or None) and is only kept when the value is unavailable.
    """
    if kind not in ("selected_point", "scan_curve"):
        raise ValueError("kind must be 'selected_point' or 'scan_curve'")
    loss = float(common_loss_pct)
    assumptions = [
        "effective uniform real phase-matched distributed medium (Jasperse)",
        f"fixed common in-cell loss {loss:g}% closes the third parameter",
        "remaining loss on one arm only, chosen by the sign of the gain difference",
        "two distributed vacuum-loss reservoirs; no active or correlated atomic noise",
        "external efficiency applied once per arm after the cell",
        "bright coherent seed with the declared classical amplitude RIN",
    ]
    if gain_source.startswith(GAIN_SOURCE_CALIBRATED):
        assumptions.append(
            "calibrated gains are adopted as effective source gains "
            "(phenomenological identification, not an atomic covariance)")
    if gain_source == GAIN_SOURCE_ZEEMAN24:
        assumptions.append("Zeeman24 gains feed the same effective inverse; "
                           "withheld rows stay unavailable")
    ledger = dict(efficiency_ledger or {})
    efficiencies = ledger.get("effective_arm_efficiencies")
    descriptor = {
        "version": NOISE_SOURCE_VERSION,
        "kind": kind,
        "model_id": MODEL_ID,
        "gain_source": str(gain_source),
        "gain_plane": {"basis": str(gain_basis),
                       "reference_plane": (None if reference_plane is None
                                           else str(reference_plane))},
        "detection_plane": {
            "location": DETECTION_PLANE,
            "efficiency_mode": ledger.get("mode"),
            "arm_efficiencies": (None if efficiencies is None
                                 else [float(value) for value in efficiencies]),
        },
        "coordinates": (dict(coordinates) if isinstance(coordinates, dict)
                        else str(coordinates)),
        "assumptions": assumptions,
        "available": bool(available),
        "reason": None,
        "reason_text": None,
    }
    if not available:
        code = reason or UNAVAILABLE_NONFINITE
        descriptor.update(reason=code, reason_text=_UNAVAILABLE_TEXT.get(code))
    if calibration is not None:
        descriptor["calibration"] = {
            key: calibration.get(key) for key in (
                "calibration_model", "status", "context_changed") if key in calibration}
    if row_status_counts is not None:
        descriptor["row_status_counts"] = {
            str(key): int(value) for key, value in row_status_counts.items()}
    return descriptor


def row_status_counts(readout):
    """Count each per-row NF status of a scan readout."""
    values, counts = np.unique(np.asarray(readout["status"]).ravel(), return_counts=True)
    return dict(zip(values.tolist(), counts.tolist()))


# A06: bright-seed intensity difference of an ordered passive channel (A05).
PASSIVE_MODEL_ID = "ordered_passive_vacuum_bright_seed_v1"
UNAVAILABLE_NOT_PASSIVE = "NOT_PASSIVE_VACUUM"
UNAVAILABLE_INVALID_CHANNEL = "INVALID_CHANNEL"
_UNAVAILABLE_TEXT.update({
    UNAVAILABLE_NOT_PASSIVE: ("The row has an active or nonreciprocal segment, so no ordered "
                              "passive vacuum channel exists; no noise is substituted."),
    UNAVAILABLE_INVALID_CHANNEL: ("The channel or its detected PSD failed the commutator, "
                                  "positivity or SQL check; nothing is clipped."),
})


def _row_scalar(value, index):
    array = np.asarray(value, dtype=float)
    if array.ndim == 0:
        return float(array)
    return float(array.reshape(-1)[0 if index is None else int(index)])


def product_detector(axis, efficiency, source, detector=None):
    """The detector of the product path on a positive RF axis.

    Without ``detector``: equal arms of the given efficiency, flat response, no
    electronics. A given DetectorResponse is used as it stands. Its transmissions then
    hold everything after the cell, so ``efficiency`` is not applied on top.
    """
    from .quantum.readout import DetectorResponse

    if detector is None:
        count = axis.omega_rad_s.size
        return DetectorResponse(axis, (efficiency, efficiency), np.ones((count, 2), complex), 1.0,
                                np.zeros(count), source)
    if not isinstance(detector, DetectorResponse) or not np.array_equal(
            detector.analysis_axis.omega_rad_s, axis.omega_rad_s):
        raise ValueError("a DetectorResponse on the same RF axis is required")
    return detector


def passive_bright_seed_readout(passive, raw, params, *, rf_hz=(1e6,), detector=None):
    """Detected NF of a bright seed through an ordered passive channel (A06).

    See :func:`ordered_channel_bright_seed_readout`; model ID
    ``ordered_passive_vacuum_bright_seed_v1``.
    """
    return ordered_channel_bright_seed_readout(passive, raw, params, model_id=PASSIVE_MODEL_ID,
                                               rf_hz=rf_hz, detector=detector)


def ordered_channel_bright_seed_readout(passive, raw, params, *, model_id, rf_hz=(1e6,),
                                        detector=None):
    """Detected intensity-difference NF of a bright seed through an ordered channel.

    ``passive`` is the record of
    :func:`gabes.fwm_quantum.passive_noise.production_row_passive_noise` (or an
    equivalent record with ``flux_transfer``, ``noise_greater``, ``noise_lesser``).
    The seed power, carrier and classical RIN are read like
    :func:`experimental_jasperse_readout`; the external efficiency comes from
    the same ledger and is applied once per arm at the detector. In-cell
    absorption is already in the channel and the fitted common loss of the
    effective inverse (``jasperse_loss_pct``) is not used. NF is the detected
    difference PSD over the detected two-arm shot PSD (unit balance, no
    electronics), as in the Jasperse reference. Unavailable rows carry a reason
    and no values.

    ``detector`` replaces that unit detector by a DetectorResponse on the same RF
    axis. Its transmissions are the external efficiencies of the two arms. NF stays
    the quantum ratio; the detection record adds the electronics.
    """
    from .quantum.contracts import AnalysisFrequencyAxis, GeneratorFrequencyAxis
    from .quantum.readout import bright_seed_intensity_difference
    from .quantum.traveling import NambuTransfer

    base = {"model_id": str(model_id), "detection_plane": DETECTION_PLANE,
            "fitted_common_loss_applied": False}
    if not passive.get("available", False):
        reason = (UNAVAILABLE_NOT_PASSIVE if passive.get("status") == UNAVAILABLE_NOT_PASSIVE
                  else str(passive.get("status") or UNAVAILABLE_NOT_PASSIVE))
        return dict(base, available=False, status=reason, reason=reason,
                    reason_text=_UNAVAILABLE_TEXT.get(reason),
                    passive_reasons=passive.get("reasons"))
    index = passive.get("row_index")
    power = _row_scalar(raw.get("input_seed_power_W",
                                float(params.get("probe_uw", 8.0)) * 1e-6), index)
    omega = _row_scalar(raw.get("omega_probe_rad_s", constants.OMEGA_D1), index)
    seed = seed_noise_components(
        power, omega, classical_rin_per_Hz=float(params.get("seed_classical_rin_scaled", 0.0)) * 1e-14)
    eta, optical_transmission, qe, efficiency_mode = _external_efficiency_inputs(raw, params)
    arms = (float(eta), float(eta))
    if detector is not None:
        arms = tuple(float(value) for value in detector.transmissions)
        optical_transmission, qe, efficiency_mode = None, None, "given_detector"
        eta = 0.5 * sum(arms)
    ledger = {
        "location": "one thinning operation per arm at the detector, after the ordered cell channel",
        "mode": efficiency_mode,
        "effective_arm_efficiencies": arms,
        "optical_transmission_applied_in_product": optical_transmission,
        "quantum_efficiency_applied_in_product": qe,
        "in_cell_absorption": "inside the channel; not applied again",
    }
    base.update(seed_noise=seed, eta_after_cell_QE=float(eta), detection_efficiency_ledger=ledger)
    if float(eta) <= 0.0:
        return dict(base, available=False, status=UNAVAILABLE_DARK, reason=UNAVAILABLE_DARK,
                    reason_text=_UNAVAILABLE_TEXT[UNAVAILABLE_DARK])
    rf = np.asarray(rf_hz, dtype=float).reshape(-1)
    try:
        static = NambuTransfer(
            GeneratorFrequencyAxis(np.zeros(1), "static mean-field drift (no RF dispersion)"),
            np.array([1, -1]), ("probe", "conjugate"),
            np.asarray(passive["flux_transfer"], complex)[None],
            np.asarray(passive["noise_greater"], complex)[None],
            np.asarray(passive["noise_lesser"], complex)[None])
        detector = product_detector(
            AnalysisFrequencyAxis.from_hz(rf), eta,
            "unit-response balanced detector; external efficiency ledger", detector)
        alpha = math.sqrt(power / (constants.HBAR * omega))
        spectrum, carriers = bright_seed_intensity_difference(
            static, alpha, detector, seed_fano=float(seed["seed_fano"]))
    except ValueError as error:
        dark = "SQL" in str(error)
        reason = UNAVAILABLE_DARK if dark else UNAVAILABLE_INVALID_CHANNEL
        return dict(base, available=False, status=reason, reason=reason,
                    reason_text=_UNAVAILABLE_TEXT[reason], error=str(error))
    gains = np.abs(np.asarray(carriers)) ** 2 / alpha ** 2
    nf = np.asarray(spectrum.quantum_ratio)
    return dict(
        base, available=True, status="PASSIVE_VACUUM_BRIGHT_SEED", reason=None,
        rf_hz=rf, NF=nf, NF_dB=10.0 * np.log10(nf),
        probe_photon_flux_gain=float(gains[0]), conjugate_photon_flux_gain=float(gains[1]),
        detected_probe_gain=float(arms[0] * gains[0]), detected_conjugate_gain=float(arms[1] * gains[1]),
        flux_transfer=np.asarray(passive["flux_transfer"]),
        minimum_covariance_uncertainty_eigenvalue=spectrum.minimum_covariance_uncertainty_eigenvalue,
        maximum_readout_commutator_absolute=spectrum.maximum_readout_commutator_absolute,
        detection=spectrum.detection_record(),
        scope=(("ordered passive vacuum channel (A05)" if model_id == PASSIVE_MODEL_ID
                else f"ordered channel {model_id}")
               + " with a bright coherent seed and the declared classical amplitude RIN; static "
               "transfer repeated at each RF (narrowband limit); not a default product readout"
               + ("; no active or correlated atomic noise" if model_id == PASSIVE_MODEL_ID
                  else "")))
