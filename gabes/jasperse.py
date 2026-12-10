"""Seed noise units and the explicitly specified Jasperse gain/loss reference.

References: Jasperse (2010), thesis sections 5.2 and A.3; Jasperse et al.,
Opt. Express 19, 3765 (2011), equations (3)--(17). The lowercase UI convention
``a = classical RIN, b = shot RIN`` is declared here; it is not the thesis's
detector-dependent uppercase polynomial calibration ``A P**2 + B P + C``.
"""

import numpy as np

from .detection import optical_shot_power_psd, optical_shot_rin


def seed_noise_components(power_W, omega_rad_s, *, classical_rin_per_Hz=0.0):
    """Return one-sided seed intensity-noise PSDs at the specified input plane.

    ``a`` is classical fractional intensity-noise PSD [1/Hz]. The calculated
    coherent Poisson baseline ``b`` is ``2*hbar*omega/P`` [1/Hz], not an
    adjustable noise floor. Thus the amplitude Fano factor is ``1 + a/b``.
    Absolute optical-power PSDs are also returned [W**2/Hz]. No measurement
    bandwidth, detector responsivity, or electronics calibration is assumed.
    An integrated noise variance requires the effective noise bandwidth.
    All numeric inputs broadcast; P and omega must be positive and a >= 0.
    """
    power, omega, classical = np.broadcast_arrays(
        np.asarray(power_W, dtype=float),
        np.asarray(omega_rad_s, dtype=float),
        np.asarray(classical_rin_per_Hz, dtype=float))
    if np.any(~np.isfinite(power)) or np.any(power <= 0.0):
        raise ValueError("seed power_W must be finite and positive")
    if np.any(~np.isfinite(omega)) or np.any(omega <= 0.0):
        raise ValueError("seed omega_rad_s must be finite and positive")
    if np.any(~np.isfinite(classical)) or np.any(classical < 0.0):
        raise ValueError("classical_rin_per_Hz must be finite and non-negative")
    shot_rin = optical_shot_rin(power, omega)
    return {
        "seed_power_W": power,
        "seed_omega_rad_s": omega,
        "classical_rin_per_Hz": classical,
        "shot_rin_per_Hz": shot_rin,
        "input_excess_over_shot": classical / shot_rin,
        "seed_fano": 1.0 + classical / shot_rin,
        "classical_power_psd_W2_per_Hz": classical * power ** 2,
        "shot_power_psd_W2_per_Hz": optical_shot_power_psd(power, omega),
        "convention": (
            "one-sided optical PSD at the seed input plane; a=classical RIN, "
            "b=2*hbar*omega/P shot RIN [1/Hz]; no integrated bandwidth assumed"),
    }


def jasperse_distributed_noise(
        squeeze_parameter, probe_transmission=1.0, conjugate_transmission=1.0,
        *, seed_fano=1.0, probe_efficiency=1.0, conjugate_efficiency=1.0):
    """Evaluate Jasperse's declared uniform, real, phase-matched reference.

    The constant generator has diagonal ``log(Ta)/2, log(Tb)/2`` and real
    off-diagonals ``S``. Both independent vacuum reservoirs are integrated
    exactly; probe and conjugate losses may differ. ``Ta,Tb`` are intensity
    transmissions with mixing removed. Efficiencies describe *external*
    downstream loss only. The seed is bright, the conjugate input vacuum.
    Detected gains count output photons per input seed photon. NF is the
    intensity-difference PSD divided by the detected two-arm shot PSD.

    This is not a bath inferred from an arbitrary susceptibility/transfer M,
    and not a microscopic atomic Langevin or finite-RF prediction. It does
    not establish that a pump-dressed production drift has this generator.
    Negative formal variances are never clipped. Numeric inputs broadcast.
    """
    squeeze, ta, tb, fano, eta_p, eta_c = np.broadcast_arrays(*[
        np.asarray(x, dtype=float) for x in (
            squeeze_parameter, probe_transmission, conjugate_transmission,
            seed_fano, probe_efficiency, conjugate_efficiency)])
    if np.any(~np.isfinite(squeeze)) or np.any(squeeze < 0.0):
        raise ValueError("squeeze_parameter must be finite and non-negative")
    for name, value in (("probe_transmission", ta),
                        ("conjugate_transmission", tb)):
        if (np.any(~np.isfinite(value)) or np.any(value <= 0.0)
                or np.any(value > 1.0)):
            raise ValueError(f"{name} must be finite and in (0, 1]")
    if np.any(~np.isfinite(fano)) or np.any(fano <= 0.0):
        raise ValueError("seed_fano must be finite and positive")
    for name, value in (("probe_efficiency", eta_p),
                        ("conjugate_efficiency", eta_c)):
        if (np.any(~np.isfinite(value)) or np.any(value < 0.0)
                or np.any(value > 1.0)):
            raise ValueError(f"{name} must be finite and in [0, 1]")
    generator = np.zeros(squeeze.shape + (2, 2))
    generator[..., 0, 0] = 0.5 * np.log(ta)
    generator[..., 1, 1] = 0.5 * np.log(tb)
    generator[..., 0, 1] = generator[..., 1, 0] = squeeze
    eigenvalues, vectors = np.linalg.eigh(generator)
    transpose = np.swapaxes(vectors, -1, -2)
    amplification = np.exp(eigenvalues)
    transfer = (vectors * amplification[..., None, :]) @ transpose
    injection = np.zeros_like(generator)
    injection[..., 0, 0] = -np.log(ta)
    injection[..., 1, 1] = -np.log(tb)
    summed = eigenvalues[..., :, None] + eigenvalues[..., None, :]
    # Integral exp(t*(lambda_i+lambda_j)) dt, including its removable zero.
    integral = np.ones_like(summed)
    np.divide(np.expm1(summed), summed, out=integral, where=summed != 0.0)
    reservoir_eigen = (transpose @ injection @ vectors) * integral
    reservoir = vectors @ reservoir_eigen @ transpose
    input_covariance = np.zeros_like(generator)
    input_covariance[..., 0, 0] = fano
    input_covariance[..., 1, 1] = 1.0
    covariance = (transfer @ input_covariance
                  @ np.swapaxes(transfer, -1, -2) + reservoir)
    efficiency = np.stack((eta_p, eta_c), axis=-1)
    detected_gain = transfer[..., :, 0] ** 2 * efficiency

    # Project each input/reservoir before squaring. Subtracting arm-space
    # covariances loses the squeezed variance against terms of order gain**2.
    # V.T diag(eta_p, -eta_c) V is the signed detection weight in the
    # generator eigenbasis. Its diagonal uses the generator tilt directly,
    # retaining small imbalances for almost identical internal losses.
    diagonal_gap = generator[..., 0, 0] - generator[..., 1, 1]
    span = np.hypot(diagonal_gap, 2.0 * squeeze)
    tilt = np.array(vectors[..., 0, 1]**2 - vectors[..., 1, 1]**2)
    np.divide(diagonal_gap, span, out=tilt, where=span > 0.0)
    avg = 0.5 * (eta_p + eta_c)
    diff = 0.5 * (eta_p - eta_c)
    signed_weight = np.empty_like(generator)
    signed_weight[..., 0, 0] = diff - avg * tilt
    signed_weight[..., 1, 1] = diff + avg * tilt
    signed_weight[..., 0, 1] = signed_weight[..., 1, 0] = (
        2.0 * avg * vectors[..., 0, 0] * vectors[..., 0, 1])
    output_direction = np.einsum("...ij,...j->...i", signed_weight,
                                 amplification * vectors[..., 0, :])
    input_direction = np.einsum("...ij,...j->...i", vectors, amplification * output_direction)
    input_variance = fano * input_direction[..., 0]**2 + input_direction[..., 1]**2
    reservoir_variance = np.einsum("...i,...ij,...j->...", output_direction,
                                   reservoir_eigen, output_direction)
    loss_vacuum = np.sum(detected_gain * (1.0 - efficiency), axis=-1)
    total = np.sum(detected_gain, axis=-1)
    numerator = input_variance + reservoir_variance + loss_vacuum
    with np.errstate(invalid="ignore", divide="ignore"):
        nf = np.where(total > 0.0, numerator / total, np.nan)
        db = np.where(nf > 0.0, 10.0 * np.log10(nf), np.nan)
    return {
        "NF": nf,
        "squeezing_degree_dB": db,
        "transfer": transfer,
        "quadrature_covariance": covariance,
        "reservoir_quadrature_covariance": reservoir,
        "detected_probe_gain": detected_gain[..., 0],
        "detected_conjugate_gain": detected_gain[..., 1],
        "scope": (
            "Jasperse uniform real phase-matched distributed gain/loss reference; "
            "bright seed, vacuum conjugate/reservoirs, static linearization; "
            "external efficiencies exclude in-cell transmissions"),
    }


def invert_jasperse_gains(
        probe_gain, conjugate_gain, *, probe_efficiency=1.0,
        conjugate_efficiency=1.0, conjugate_transmission=1.0,
        seed_fano=1.0, measured_squeezing_dB=None, tolerance=1e-9):
    """Infer Jasperse ``(S, Ta)`` from one measured gain pair (OE 2011 §5).

    Solves Eq. (15), ``G_a = eta_a*alpha_1**2`` and ``G_b = eta_b*alpha_2**2``
    with ``(alpha_1, alpha_2) = expm(A0) (1, 0)``, for the squeeze parameter
    ``S`` and the probe in-cell transmission ``Ta`` at a declared conjugate
    transmission ``Tb`` (paper: ``Tb = 1``). Gains count output photons per
    *incident* seed photon and include the external efficiencies. The same
    uniform, real, phase-matched reference applies. The solve uses the closed form of
    ``expm(A0)(1, 0)``; NF comes from :func:`jasperse_distributed_noise`.
    ``Ta`` must lie in ``(0, 1]``.

    A pair outside the model's range (for example ``G_a - G_b`` above what
    ``Tb`` permits) returns ``solvable=False``; ``unclipped_probe_transmission``
    then shows the ``Ta > 1`` (probe self-gain) it would need. It is never
    forced into range. The returned NF is the model prediction for the
    inferred parameters; ``measured_squeezing_dB`` adds its excess over that
    prediction (the paper's diagnostic). Scalar inputs only.
    """
    from scipy.optimize import least_squares

    values = [float(x) for x in (
        probe_gain, conjugate_gain, probe_efficiency, conjugate_efficiency,
        conjugate_transmission, seed_fano)]
    g_a, g_b, eta_p, eta_c, t_b, fano = values
    if not all(np.isfinite(values)):
        raise ValueError("inputs must be finite scalars")
    if g_a <= 0.0 or g_b <= 0.0:
        raise ValueError("probe_gain and conjugate_gain must be positive")
    for name, value in (("probe_efficiency", eta_p),
                        ("conjugate_efficiency", eta_c),
                        ("conjugate_transmission", t_b)):
        if value <= 0.0 or value > 1.0:
            raise ValueError(f"{name} must be in (0, 1]")

    log_tb = np.log(t_b)

    def column(squeeze, log_ta):
        # Closed form of expm(A0) (1, 0) for the same generator A0, Eq. (13).
        mean = 0.25 * (log_ta + log_tb)
        half_gap = 0.25 * (log_ta - log_tb)
        xi = np.hypot(half_gap, squeeze)
        sinhc = np.sinh(xi) / xi if xi > 1e-12 else 1.0
        scale = np.exp(mean)
        return (scale * (np.cosh(xi) + half_gap * sinhc),
                scale * squeeze * sinhc)

    def residual(params):
        alpha_1, alpha_2 = column(*params)
        return [np.log(eta_p * alpha_1 ** 2 / g_a),
                np.log(eta_c * alpha_2 ** 2 / g_b)]

    start_s = float(np.arcsinh(np.sqrt(g_b / eta_c)))
    # log Ta may run above 0 during the solve so that Ta = 1 is an interior
    # point; a solution needing Ta > 1 is reported as unsolvable.
    fit = least_squares(residual, [max(start_s, 1e-3), -0.1],
                        bounds=([0.0, -50.0], [np.inf, 5.0]),
                        xtol=1e-15, ftol=1e-15, gtol=1e-15)
    squeeze, log_ta = (float(x) for x in fit.x)
    worst = float(np.max(np.abs(fit.fun)))
    in_range = log_ta <= 1e-9
    unclipped = float(np.exp(log_ta))
    log_ta = min(log_ta, 0.0)
    out = jasperse_distributed_noise(
        squeeze, np.exp(log_ta), t_b, seed_fano=fano,
        probe_efficiency=eta_p, conjugate_efficiency=eta_c)
    result = {
        "squeeze_parameter": squeeze,
        "intrinsic_gain": float(np.cosh(squeeze) ** 2),
        "probe_transmission": float(np.exp(log_ta)),
        "unclipped_probe_transmission": unclipped,
        "conjugate_transmission": t_b,
        "probe_efficiency": eta_p,
        "conjugate_efficiency": eta_c,
        "max_log_residual": worst,
        "solvable": bool(worst <= tolerance and in_range),
        "predicted_NF": float(out["NF"]),
        "predicted_squeezing_dB": float(out["squeezing_degree_dB"]),
        "scope": ("Jasperse OE 2011 Eq. (15) inversion; uniform real "
                  "phase-matched gain/loss; declared Tb; gains per incident "
                  "seed photon including external efficiency"),
    }
    if measured_squeezing_dB is not None:
        result["measured_squeezing_dB"] = float(measured_squeezing_dB)
        result["excess_noise_dB"] = (float(measured_squeezing_dB)
                                     - result["predicted_squeezing_dB"])
    return result
