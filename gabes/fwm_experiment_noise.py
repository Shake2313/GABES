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


@njit(cache=True)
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
