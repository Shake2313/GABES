"""Convert reduced susceptibilities into propagation diagnostics.

The module supplies Beer--Lambert absorption, the classical seed/conjugate
transfer matrix, and explicitly labelled gain-referred noise fixtures.  It does
not derive the microscopic Langevin diffusion needed for a physical FWM
squeezing spectrum.
"""
from dataclasses import dataclass, replace

import numpy as np

from . import constants
from .core import matrix_exp_2x2
from .lineshape import fwhm_interp


def _gain_matrix_from_chi(chi_ss_avg, chi_sc_avg, chi_cs_avg, chi_cc_avg,
                          k_probe, k_conj, N_atoms, dipole, line_strength,
                          delta_k_z=None):
    """Build the electric-field Maxwell matrix in the Option-A convention.

    GABES uses positive-frequency fields proportional to ``exp(-i omega t)``
    and defines a passive susceptibility by ``Im(chi_phys) > 0``.  Therefore
    ``dE/dz = +i k chi_phys E / 2`` and a passive diagonal response attenuates
    intensity as ``exp[-k Im(chi_phys) z]``.  Real susceptibility is present
    only in these diagonal terms; ``delta_k_z = 2*k_pump-k_probe-k_conj``
    is the vacuum/geometric mismatch plus, optionally, the pump-index gauge
    term of :func:`pump_refractive_mismatch`.  It must not contain the probe or
    conjugate refractive index, which the diagonal terms already carry.  With
    forward carriers ``exp[i(k*z-omega*t)]``, the
    symmetric amplitudes are ``(E_probe*exp[-i*delta_k*z/2],
    E_conj^* * exp[+i*delta_k*z/2])`` and their mismatch terms are therefore
    ``(-i*delta_k/2, +i*delta_k/2)``.
    """
    chi_ss_avg = np.asarray(chi_ss_avg, dtype=complex)
    chi_sc_avg = np.asarray(chi_sc_avg, dtype=complex)
    chi_cs_avg = np.asarray(chi_cs_avg, dtype=complex)
    chi_cc_avg = np.asarray(chi_cc_avg, dtype=complex)
    k_probe = np.asarray(k_probe, dtype=complex)
    k_conj = np.asarray(k_conj, dtype=complex)

    chi_ss_phys = chi_phys(
        chi_ss_avg, N_atoms, dipole=dipole, line_strength=line_strength)
    chi_sc_phys = chi_phys(
        chi_sc_avg, N_atoms, dipole=dipole, line_strength=line_strength)
    chi_cs_phys = chi_phys(
        chi_cs_avg, N_atoms, dipole=dipole, line_strength=line_strength)
    chi_cc_phys = chi_phys(
        chi_cc_avg, N_atoms, dipole=dipole, line_strength=line_strength)
    n = chi_ss_avg.size
    M = np.zeros((n, 2, 2), dtype=complex)
    M[:, 0, 0] = 0.5j * k_probe * chi_ss_phys
    M[:, 0, 1] = 0.5j * k_probe * chi_sc_phys
    M[:, 1, 0] = -0.5j * k_conj * chi_cs_phys.conj()
    M[:, 1, 1] = -0.5j * k_conj * chi_cc_phys.conj()
    if delta_k_z is not None:
        dk = np.asarray(delta_k_z, dtype=float)
        M[:, 0, 0] -= 0.5j * dk
        M[:, 1, 1] += 0.5j * dk
    return M


def gain_from_chi(chi_ss_avg, chi_sc_avg, chi_cs_avg, chi_cc_avg,
                  k_probe, k_conj, L, N_atoms,
                  dipole=None, line_strength=None, delta_k_z=None,
                  propagation_segments=1, segment_profile=None):
    """
    Linearised Maxwell-Bloch propagation:

        d/dz [Ω_s, Ω_c*]ᵀ = M · [Ω_s, Ω_c*]ᵀ
        χ_phys_xy = −2 N |d_eff|² / (ε₀ ℏ) · χ̄_xy,
        |d_eff|²  = LINE_STRENGTH_FACTOR · |d|²

    Returns the raw electric-field-basis power coefficients
    ``G_s = |T₀₀|²`` and ``G_c = |T₁₀|²``, plus the full 2×2 transfer
    matrix stack.  Photon-flux and collected-power interpretations require the
    explicit mode conversion in :func:`canonical_transfer_from_field`.
    """
    if dipole is None:
        dipole = constants.DIPOLE_D1
    if line_strength is None:
        line_strength = constants.LINE_STRENGTH_FACTOR
    M = _gain_matrix_from_chi(
        chi_ss_avg, chi_sc_avg, chi_cs_avg, chi_cc_avg,
        k_probe, k_conj, N_atoms, dipole, line_strength, delta_k_z=delta_k_z)

    return gain_from_drift(M, L, propagation_segments=propagation_segments,
                           segment_profile=segment_profile)


def gain_from_drift(M, L, *, propagation_segments=1, segment_profile=None):
    """Return field power coefficients and transfer without modifying the Maxwell drift."""
    n = M.shape[0]
    nseg = max(int(propagation_segments or 1), 1)
    if nseg <= 1 and segment_profile is None:
        T = matrix_exp_2x2(M, L)
    else:
        if segment_profile is None:
            profile = np.ones(nseg, dtype=float)
        else:
            profile = np.asarray(segment_profile, dtype=float)
            if profile.size != nseg:
                raise ValueError("segment_profile length must match propagation_segments")
        dz = L / nseg
        T = np.broadcast_to(np.eye(2, dtype=complex), (n, 2, 2)).copy()
        for scale in profile:
            Mz = M.copy()
            Mz[:, 0, 1] *= scale
            Mz[:, 1, 0] *= scale
            T = matrix_exp_2x2(Mz, dz) @ T
    G_s = np.abs(T[:, 0, 0]) ** 2
    G_c = np.abs(T[:, 1, 0]) ** 2
    return G_s, G_c, T


def gaussian_mode_area(waist):
    """Effective area ``pi*w^2/2`` for a Gaussian 1/e^2 intensity radius."""
    waist = np.asarray(waist, dtype=float)
    if np.any(~np.isfinite(waist)) or np.any(waist <= 0.0):
        raise ValueError("Gaussian mode waist must be finite and positive")
    return 0.5 * np.pi * waist**2


def photon_flux_mode_matrix(omega_probe, omega_conj, area_probe, area_conj):
    """Return ``Q`` in ``E = Q a`` for two traveling-wave collected modes.

    ``a = (a_probe, a_conj^dagger)^T`` is photon-flux normalized and

        Q_j = sqrt[2 hbar omega_j / (epsilon_0 c A_j)].

    Frequencies and effective areas may be scalars or broadcast-compatible
    arrays.  Explicit areas prevent an electric-field coefficient from being
    silently interpreted as a photon-flux or power coefficient.
    """
    omega_probe, omega_conj, area_probe, area_conj = np.broadcast_arrays(
        np.asarray(omega_probe, dtype=float),
        np.asarray(omega_conj, dtype=float),
        np.asarray(area_probe, dtype=float),
        np.asarray(area_conj, dtype=float),
    )
    values = (omega_probe, omega_conj, area_probe, area_conj)
    if any(np.any(~np.isfinite(value)) or np.any(value <= 0.0)
           for value in values):
        raise ValueError("Mode frequencies and areas must be finite and positive")
    q_probe = np.sqrt(
        2.0 * constants.HBAR * omega_probe
        / (constants.EPS_0 * constants.C_LIGHT * area_probe))
    q_conj = np.sqrt(
        2.0 * constants.HBAR * omega_conj
        / (constants.EPS_0 * constants.C_LIGHT * area_conj))
    Q = np.zeros(q_probe.shape + (2, 2), dtype=float)
    Q[..., 0, 0] = q_probe
    Q[..., 1, 1] = q_conj
    return Q


def canonical_transfer_from_field(
        transfer_field, omega_probe, omega_conj, area_probe, area_conj):
    """Convert an electric-field transfer to the photon-flux canonical basis."""
    transfer_field = np.asarray(transfer_field, dtype=complex)
    if transfer_field.shape[-2:] != (2, 2):
        raise ValueError("transfer_field must end in a 2x2 matrix")
    Q = photon_flux_mode_matrix(
        omega_probe, omega_conj, area_probe, area_conj)
    leading = np.broadcast_shapes(transfer_field.shape[:-2], Q.shape[:-2])
    transfer_field = np.broadcast_to(transfer_field, leading + (2, 2))
    Q = np.broadcast_to(Q, leading + (2, 2))
    q_probe = Q[..., 0, 0]
    q_conj = Q[..., 1, 1]
    transfer_canonical = np.array(transfer_field, copy=True)
    transfer_canonical[..., 0, 1] *= q_conj / q_probe
    transfer_canonical[..., 1, 0] *= q_probe / q_conj
    return transfer_canonical, Q


def canonical_drift_from_field(drift_field, omega_probe, omega_conj, area_probe, area_conj):
    """Convert an electric-field Maxwell drift to photon-flux coordinates.

    ``A = Q^-1 M Q`` with the same ``Q`` as :func:`canonical_transfer_from_field`
    (the transfer of a constant drift transforms by the same similarity, so
    ``expm(A z) = Q^-1 expm(M z) Q``).  Frequencies and mode areas enter once,
    through ``Q``; the diagonal, including the mismatch terms, is unchanged.
    """
    return canonical_transfer_from_field(
        drift_field, omega_probe, omega_conj, area_probe, area_conj)


def canonical_transfer_diagnostics(
        transfer_field, omega_probe, omega_conj, area_probe, area_conj):
    """Canonical gains, photon-flux gap, and bare commutator defect.

    The defect is diagnostic only: a dissipative cell generally needs explicit
    reservoir channels before the complete input-output map is canonical.
    """
    transfer_canonical, Q = canonical_transfer_from_field(
        transfer_field, omega_probe, omega_conj, area_probe, area_conj)
    J = np.diag([1.0, -1.0]).astype(complex)
    defect = (transfer_canonical @ J
              @ np.swapaxes(transfer_canonical.conj(), -1, -2) - J)
    probe_gain = np.abs(transfer_canonical[..., 0, 0])**2
    conjugate_flux = np.abs(transfer_canonical[..., 1, 0])**2
    omega_probe, omega_conj = np.broadcast_arrays(
        np.asarray(omega_probe, dtype=float),
        np.asarray(omega_conj, dtype=float))
    omega_ratio = np.broadcast_to(
        omega_conj / omega_probe, probe_gain.shape)
    conjugate_power = omega_ratio * conjugate_flux
    return {
        "Q": Q,
        "transfer_canonical": transfer_canonical,
        "probe_power_gain": probe_gain,
        "conjugate_photon_flux_gain": conjugate_flux,
        "conjugate_power_gain": conjugate_power,
        "photon_flux_gap": probe_gain - conjugate_flux,
        "commutator_defect": defect,
        "commutator_defect_max": np.max(np.abs(defect), axis=(-2, -1)),
    }


def coincidence_stats(G_s=None, G_c=None, *, ideal_canonical=False, moments=None):
    """
    With moments=TwinBeamMoments, use the detected photon counts, their variances
    and covariance for arm-resolved correlations after the specified channels.

    With gain inputs, equal-time twin-beam (signal/conjugate) photon statistics for the FWM
    parametric process, in the **ideal (lossless) parametric** limit set by the
    gains G_s, G_c — consistent with how `intensity_difference_squeezing_dB`
    idealises the twin beams (propagation loss is not modelled with quantum
    Langevin noise; folding it in via the bare transfer matrix would corrupt the
    photon statistics, so we use the gain directly).

    A two-mode squeezed vacuum with mean photon number n per mode obeys:
        n_pairs = G_s − 1            (signal photons generated from vacuum)
        g²_ss = g²_cc = 2            (each arm thermal)
        g²_sc(0) = 2 + 1/n_pairs     (cross-correlation, > 2)
        Cauchy-Schwarz  R = [g²_sc]² / (g²_ss g²_cc) = (2 + 1/n)²/4  > 1.
    The cross-correlation g²_sc → 2 at high gain and diverges at low pair flux;
    R > 1 everywhere in the gain region is the nonclassical photon-pair signature.
    Only meaningful where there is net gain (G_s > 1); elsewhere set to NaN.

    These arrays are a legacy ideal-law comparison, not evidence that a supplied
    mean-field gain is a physical quantum channel. ``ideal_canonical=True`` is
    an explicit lossless-TMSV fixture assumption; inconsistent gains are rejected.
    It supplies an ideal comparison claim only, never experimental validation.
    """
    if moments is not None:
        if G_s is not None or G_c is not None or ideal_canonical:
            raise ValueError("Choose detected moments or gain inputs for coincidence statistics")
        if not isinstance(moments, TwinBeamMoments):
            raise TypeError("moments must be TwinBeamMoments")
        result = twin_beam_correlations(moments)
        return dict(result, n_s=np.asarray(moments.mean_s), n_c=np.asarray(moments.mean_c),
                    populated_arms=(np.asarray(moments.mean_s) > 0) & (np.asarray(moments.mean_c) > 0))
    if G_s is None or G_c is None:
        raise ValueError("Supply both power gains or a typed set of detected moments")
    G_s = np.asarray(G_s, dtype=float)
    G_c = np.asarray(G_c, dtype=float)
    if ideal_canonical and (not np.all(np.isfinite(G_s))
                            or not np.all(np.isfinite(G_c))
                            or np.any(G_s < 1.0) or np.any(G_c < 0.0)
                            or not np.allclose(G_s - G_c, 1.0, rtol=1e-9, atol=1e-12)):
        raise ValueError("Ideal canonical fixture requires G_s>=1, G_c>=0 and G_s-G_c=1")
    gain = G_s > 1.0
    n_pairs = np.where(gain, G_s - 1.0, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        g2_sc = 2.0 + 1.0 / n_pairs
    g2_auto = np.where(gain, 2.0, np.nan)
    R = g2_sc ** 2 / (g2_auto * g2_auto)
    return {
        "n_s": n_pairs,
        "n_c": np.where(gain, G_c, np.nan),
        "g2_ss": g2_auto, "g2_cc": g2_auto, "g2_sc": g2_sc,
        "cauchy_schwarz": R, "gain_mask": gain,
        "evidence": {
            "origin": "explicit_ideal_canonical_fixture" if ideal_canonical else "legacy_gain_only_comparison",
            "assumptions": "Lossless two-mode squeezed vacuum; thermal auto-correlations g2=2",
            "ideal_fixture_opt_in": bool(ideal_canonical),
            "ideal_nonclassicality_available": bool(ideal_canonical),
            "physical_nonclassicality_available": False,
            "independent_validation": False,
        },
        "ideal_nonclassicality": np.where(gain, R > 1.0, False) if ideal_canonical else None,
        "physical_nonclassicality": None,
    }


def _smooth_same(y, x, fwhm):
    if fwhm is None or fwhm <= 0:
        return y
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size < 3:
        return y
    dx = float(np.median(np.diff(x)))
    if dx <= 0:
        return y
    sigma = fwhm / 2.354820045
    half = max(int(np.ceil(4.0 * sigma / dx)), 1)
    grid = np.arange(-half, half + 1) * dx
    kernel = np.exp(-0.5 * (grid / sigma) ** 2)
    kernel /= np.sum(kernel)
    full = np.convolve(y, kernel, mode="full")
    start = (kernel.size - 1) // 2
    return full[start:start + y.size]


def _biphoton_delay_density(tau, intensity, window_ns, timing_fwhm_ns):
    """Normalize the sampled source and integrate a zero-centred, full-width gate.

    The source density is piecewise linear on the supplied delay domain and zero
    outside it. Gaussian timing tails are retained on the whole real line, even
    when the supplied (usually causal) plotting axis starts at zero. The existing
    scalar filter changes the rate only; it supplies no spectral reshaping.
    """
    from scipy.special import ndtr

    if (tau.ndim != 1 or intensity.shape != tau.shape or tau.size < 2
            or not np.all(np.isfinite(tau))
            or not np.all(np.diff(tau) > 0)
            or not np.all(np.isfinite(intensity))):
        raise ValueError("Biphoton delay samples must be finite and strictly increasing")
    mass = float(np.trapezoid(intensity, tau))
    if mass <= 0:
        return np.zeros_like(tau), 0.0
    pdf = intensity / mass
    width = max(float(window_ns), 0.0)
    low, high = -width / 2.0, width / 2.0
    sigma = max(float(timing_fwhm_ns), 0.0) / 2.354820045
    if sigma == 0.0:
        inner = tau[(tau > low) & (tau < high)]
        edges = np.concatenate(([max(low, tau[0])], inner,
                                [min(high, tau[-1])]))
        capture = (float(np.trapezoid(np.interp(edges, tau, pdf), edges))
                   if edges[-1] > edges[0] else 0.0)
        return pdf, float(np.clip(capture, 0.0, 1.0))

    left, right = tau[:-1], tau[1:]
    slope = np.diff(pdf) / (right - left)
    # The app supplies 481 points, but callers may provide longer traces. Bound
    # the Gaussian work arrays rather than allocating an unbounded N-by-N grid.
    detected = np.empty_like(tau)
    rows_per_chunk = max(1, 65_536 // left.size)
    for start in range(0, tau.size, rows_per_chunk):
        positions = tau[start:start + rows_per_chunk, None]
        z_left = (positions - left) / sigma
        z_right = (positions - right) / sigma
        phi_left = np.exp(-0.5 * z_left**2) / np.sqrt(2.0 * np.pi)
        phi_right = np.exp(-0.5 * z_right**2) / np.sqrt(2.0 * np.pi)
        probability = ndtr(z_left) - ndtr(z_right)
        detected[start:start + rows_per_chunk] = np.sum(
            (pdf[:-1] + slope * (positions - left)) * probability
            + slope * sigma * (phi_left - phi_right), axis=1)

    def cdf_at(edge):
        # Analytic convolution of each linear source segment with a Gaussian CDF.
        z0, z1 = (edge - left) / sigma, (edge - right) / sigma
        p0, p1 = ndtr(z0), ndtr(z1)
        f0 = np.exp(-0.5 * z0**2) / np.sqrt(2.0 * np.pi)
        f1 = np.exp(-0.5 * z1**2) / np.sqrt(2.0 * np.pi)
        h0 = (z0 * p0 + f0) - (z1 * p1 + f1)
        h1 = 0.5 * (((z0**2 - 1.0) * p0 + z0 * f0)
                    - ((z1**2 - 1.0) * p1 + z1 * f1))
        segment = (pdf[:-1] * sigma * h0
                   + slope * (sigma * (edge - left) * h0 - sigma**2 * h1))
        # Avoid cancellation far from the gate and retain full source mass.
        segment = np.where(z1 > 9.0,
                           0.5 * (pdf[:-1] + pdf[1:]) * (right - left), segment)
        segment = np.where(z0 < -9.0, 0.0, segment)
        return float(np.sum(segment))

    capture = cdf_at(high) - cdf_at(low) if width > 0 else 0.0
    return np.maximum(detected, 0.0), float(np.clip(capture, 0.0, 1.0))


def biphoton_stats(tau_axis_ns, waveform, pair_rate_cps, *,
                   signal_eff=0.1, idler_eff=0.1,
                   dark_signal_cps=0.0, dark_idler_cps=0.0,
                   coincidence_window_ns=1.0, timing_jitter_ns=0.0,
                   filter_bandwidth_mhz=None, source_bandwidth_mhz=300.0,
                   target_g2_peak=None):
    """
    Reference-calibrated spontaneous-SFWM biphoton readout.

    `waveform` is the complex velocity-class coherent sum. Rates are a calibrated
    source estimate; detector efficiency, background/dark counts, the net
    signal-idler timing-difference response, coincidence window and finite filter
    bandwidth are folded into the returned count-rate and correlation observables.

    ``coincidence_cps`` and CAR use the symmetric gate ``[-W/2, W/2]``; the
    former all-time coincidence is explicit as ``all_time_coincidence_cps``.
    Histogram g2 uses a normalized delay density and is independent of W.
    The source density is conditional on the supplied finite delay domain, with
    a Gaussian timing response and scalar (non-reshaping) filter throughput.
    ``source_fwhm_ns`` is measured from ``|waveform|^2`` before timing smoothing;
    ``detected_fwhm_ns`` is measured after it. The legacy ``fwhm_ns`` key remains
    an alias for the detected width.
    ``cauchy_schwarz_R`` is a compatibility alias for ``thermal_arm_comparison_R``:
    it assumes g2_SS=g2_II=2 without modelling or measuring those auto-correlations.
    ``physical_cauchy_schwarz_R`` remains unavailable; the comparison is not an
    independently established nonclassicality claim.
    """
    tau_axis_ns = np.asarray(tau_axis_ns, dtype=float)
    waveform = np.asarray(waveform, dtype=complex)
    intensity = np.abs(waveform) ** 2
    if np.nanmax(intensity) > 0:
        intensity = intensity / np.nanmax(intensity)
    source_fwhm_ns = fwhm_interp(tau_axis_ns, intensity)

    if filter_bandwidth_mhz and filter_bandwidth_mhz > 0:
        filter_transmission = min(1.0, float(filter_bandwidth_mhz)
                                  / max(float(source_bandwidth_mhz), 1e-12))
    else:
        filter_transmission = 1.0
    pair_rate = max(float(pair_rate_cps), 0.0) * filter_transmission

    detected_pdf, gate_capture = _biphoton_delay_density(
        tau_axis_ns, intensity, coincidence_window_ns, timing_jitter_ns)
    detected_fwhm_ns = fwhm_interp(tau_axis_ns, detected_pdf)

    eta_s = np.clip(float(signal_eff), 0.0, 1.0)
    eta_i = np.clip(float(idler_eff), 0.0, 1.0)
    singles_signal = pair_rate * eta_s + max(float(dark_signal_cps), 0.0)
    singles_idler = pair_rate * eta_i + max(float(dark_idler_cps), 0.0)
    all_time_coincidence = pair_rate * eta_s * eta_i
    coincidence = all_time_coincidence * gate_capture
    window_s = max(float(coincidence_window_ns), 0.0) * 1e-9
    raw_accidental_density = singles_signal * singles_idler
    peak_density_hz = float(np.max(detected_pdf)) * 1e9
    raw_peak_excess = (all_time_coincidence * peak_density_hz
                       / max(raw_accidental_density, 1e-30))
    accidental_density = raw_accidental_density
    if target_g2_peak is not None:
        target_excess = max(float(target_g2_peak) - 1.0, 0.0)
        if target_excess > 0:
            accidental_density = max(
                accidental_density, all_time_coincidence * peak_density_hz / target_excess)
    raw_accidental = raw_accidental_density * window_s
    accidental = accidental_density * window_s
    added_accidental = (accidental_density - raw_accidental_density) * window_s
    raw_car = coincidence / max(raw_accidental, 1e-30)
    car = coincidence / max(accidental, 1e-30)
    g2_tau = (1.0 + all_time_coincidence * detected_pdf * 1e9
              / max(accidental_density, 1e-30))
    g2_peak = float(np.nanmax(g2_tau)) if g2_tau.size else np.nan
    return {
        "g2_SI_tau": g2_tau,
        "tau_axis_ns": tau_axis_ns,
        "source_fwhm_ns": source_fwhm_ns,
        "detected_fwhm_ns": detected_fwhm_ns,
        "fwhm_ns": detected_fwhm_ns,
        "pair_rate_cps": pair_rate,
        "singles_signal_cps": singles_signal,
        "singles_idler_cps": singles_idler,
        "coincidence_cps": coincidence,
        "all_time_coincidence_cps": all_time_coincidence,
        "gate_captured_coincidence_cps": coincidence,
        "gate_capture_fraction": gate_capture,
        "coincidence_gate_convention": "symmetric [-W/2, W/2] about zero delay",
        "delay_density_normalization": "supplied finite source delay domain; full Gaussian timing tails",
        "detected_delay_density_per_ns": detected_pdf,
        "filter_model": "scalar throughput; no temporal reshaping",
        "accidental_cps": accidental,
        "raw_accidental_cps": raw_accidental,
        "added_accidental_cps": added_accidental,
        "CAR": car,
        "raw_CAR": raw_car,
        "heralding_signal": coincidence / max(singles_idler, 1e-30),
        "heralding_idler": coincidence / max(singles_signal, 1e-30),
        "cauchy_schwarz_R": g2_peak ** 2 / 4.0,
        "thermal_arm_comparison_R": g2_peak ** 2 / 4.0,
        "physical_cauchy_schwarz_R": None,
        "nonclassicality_status": "unavailable_without_auto_correlations",
        "g2_peak": g2_peak,
        "raw_g2_peak": 1.0 + raw_peak_excess,
        "filter_transmission": filter_transmission,
    }


NOISE_STATUS_IDEAL_ZERO = "IDEAL_ZERO"


def noise_ratio_dB(S):
    """10 log10 of a linear SQL-normalized noise ratio, without a numeric floor.

    S > 0 maps to its decibel value. An exact S = 0 (the ideal, lossless,
    noise-free limit of a closure) maps to -inf, reported as
    ``NOISE_STATUS_IDEAL_ZERO`` where a status field exists. A negative or NaN
    S is not a variance and maps to NaN. No finite stand-in such as -300 dB
    is produced.
    """
    S = np.asarray(S, dtype=float)
    positive = S > 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(positive, 10.0 * np.log10(np.where(positive, S, 1.0)),
                       np.where(S == 0.0, -np.inf, np.nan))
    return out[()] if out.ndim == 0 else out


def ideal_twin_beam_noise(G_s, G_c):
    """
    Ideal (lossless) twin-beam intensity-difference noise normalized to the SQL.

    For a lossless seeded FWM amplifier the photon-number difference N_s − N_c is
    a conserved quantity of the Bogoliubov transformation (|u|²−|v|²=1): one finds
    the operator identity (N_s − N_c)|_out = (G_s − G_c)·(N_s − N_c)|_in, so with a
    bright coherent seed (conjugate from vacuum) and SQL = ⟨N_s⟩+⟨N_c⟩,

        S_ideal = (G_s − G_c)² / (G_s + G_c).

    In the lossless domain G_s − G_c = 1 and this reduces to the standard
    1/(G_s + G_c) = 1/(2G − 1) (G_s=G, G_c=G−1; Sim et al., Sci. Rep. 15, 7727
    (2025); McCormick et al., Opt. Lett. 32, 178 (2007)).

    Domain: the identity holds only for a lossless seeded transformation,
    i.e. G_s − G_c = 1 (see :func:`ideal_twin_beam_domain`). Outside it the
    expression is algebra, not a noise prediction. Backend-audit-only helper
    for the lossless limit (DAG XL); never a general product prediction.
    The value is clipped to
    [0, 1], but the clip does not make passive rows valid: pure attenuation
    (0.5, 0) still gives 0.5, i.e. −2.596 dB after η = 0.9 detection, which is
    not sub-SQL light; equal gains give exactly 0 and dark rows (0, 0) give 0
    through the 1e−30 floor. Consumers must check the domain status.
    """
    G_s = np.asarray(G_s, dtype=float)
    G_c = np.asarray(G_c, dtype=float)
    total = np.maximum(G_s + G_c, 1e-30)
    return np.clip((G_s - G_c) ** 2 / total, 0.0, 1.0)


IDEAL_LAW_LOSSLESS_DOMAIN = "LOSSLESS_DOMAIN"
IDEAL_LAW_OUTSIDE_DOMAIN = "OUTSIDE_LOSSLESS_DOMAIN"
IDEAL_LAW_NO_LIGHT = "NO_LIGHT"


def ideal_twin_beam_domain(G_s, G_c, *, rtol=1e-9):
    """Status of each gain pair for :func:`ideal_twin_beam_noise`.

    ``LOSSLESS_DOMAIN`` where ``|G_s − G_c − 1| <= rtol·max(1, G_s + G_c)``,
    ``NO_LIGHT`` where both gains are zero (no bright output: the law's 0
    there is a floor, not an ideal zero), ``OUTSIDE_LOSSLESS_DOMAIN``
    otherwise, including non-finite or negative gains. The law's values are
    not changed; this only states where they mean a lossless prediction.
    """
    G_s, G_c = np.broadcast_arrays(np.asarray(G_s, dtype=float), np.asarray(G_c, dtype=float))
    finite = np.isfinite(G_s) & np.isfinite(G_c) & (G_s >= 0.0) & (G_c >= 0.0)
    scale = np.maximum(1.0, np.where(finite, G_s + G_c, 1.0))
    lossless = finite & (np.abs(np.where(finite, G_s - G_c - 1.0, np.inf)) <= rtol * scale)
    dark = finite & (G_s == 0.0) & (G_c == 0.0)
    status = np.full(G_s.shape, IDEAL_LAW_OUTSIDE_DOMAIN, dtype="<U24")
    status[lossless] = IDEAL_LAW_LOSSLESS_DOMAIN
    status[dark] = IDEAL_LAW_NO_LIGHT
    return status[()] if status.ndim == 0 else status


IDEAL_LAW_AVAILABLE = "AVAILABLE_LOSSLESS_DOMAIN"


def ideal_law_readout(G_s, G_c, eta):
    """Consumer view of :func:`gain_referred_noise_dB` restricted to its domain.

    Returns ``(readout_db, unmasked_db, status)``. ``readout_db`` equals the
    algebra only in the lossless domain and is NaN elsewhere, so pure
    attenuation or equal gains never appear as valid noise. A dark row is
    ``NO_LIGHT`` (NaN), never an ideal zero. An exact zero inside the domain
    keeps ``-inf`` with status ``IDEAL_ZERO`` (zero-ratio utility unchanged).
    """
    unmasked = np.asarray(gain_referred_noise_dB(G_s, G_c, eta), dtype=float)
    domain = np.asarray(ideal_twin_beam_domain(G_s, G_c))
    domain, unmasked = np.broadcast_arrays(domain, unmasked)
    inside = domain == IDEAL_LAW_LOSSLESS_DOMAIN
    status = np.where(inside, IDEAL_LAW_AVAILABLE, domain).astype("<U26")
    status[inside & (unmasked == -np.inf)] = NOISE_STATUS_IDEAL_ZERO
    readout = np.where(inside, unmasked, np.nan)
    if readout.ndim == 0:
        return float(readout), float(unmasked), str(status)
    return readout, unmasked.copy(), status


def gain_proportional_excess_noise(G_s, slope=0.0):
    """Phenomenological source noise N = a*max(G_s-1, 0), in linear SQL units.

    G_s is the displayed seed power gain, including any gain correction or
    depletion cap. Passive (G_s < 1) regions must not produce negative noise.
    """
    slope = float(slope)
    if not np.isfinite(slope) or slope < 0.0:
        raise ValueError("excess noise slope a must be finite and non-negative")
    G_s = np.asarray(G_s, dtype=float)
    if not np.all(np.isfinite(G_s)) or np.any(G_s < 0.0):
        raise ValueError("seed gain must be finite and non-negative")
    return slope * np.maximum(G_s - 1.0, 0.0)


def add_source_excess_noise_dB(noise_dB, eta, excess_noise=0.0):
    """Add source excess noise N in linear SQL units, before detection loss.

    N describes unresolved noise in the same collected spatial mode as the
    FWM beams. Its detected contribution is eta*N, so S = S_baseline + eta*N.
    N may be a scalar or an array broadcastable to the baseline noise curve.
    This phenomenological input does not supply microscopic atomic covariance.
    """
    excess_noise = np.asarray(excess_noise, dtype=float)
    if not np.all(np.isfinite(excess_noise)) or np.any(excess_noise < 0.0):
        raise ValueError("excess noise N must be finite and non-negative")
    noise_dB, excess_noise = np.broadcast_arrays(
        np.asarray(noise_dB, dtype=float), excess_noise)
    if np.all(excess_noise == 0.0):
        return noise_dB
    S = 10.0 ** (noise_dB / 10.0) + np.asarray(eta) * excess_noise
    return noise_ratio_dB(S)


def gain_referred_noise_dB(G_s, G_c, eta, *, excess_noise=0.0):
    """Algebraic gain-referred intensity-difference diagnostic in dB.

    This completes a mean-field gain pair with the ideal lossless twin-beam
    identity and symmetric detection efficiency η:
        S_ideal = (G_s − G_c)² / (G_s + G_c)      [see `ideal_twin_beam_noise`]
        S(η, N) = η · (S_ideal + N) + (1 − η)

    For G_s=G, G_c=G−1 this is (1−η) + η[1/(2G−1) + N]. N is a
    non-negative source excess noise in linear SQL units, sharing the FWM
    collection path. It can raise the result above SQL (0 dB).

    A negative result is *not* a physical squeezing prediction unless the
    frequency-dependent atomic Langevin diffusion and collected-mode covariance
    are supplied independently.  The seeded-FWM path does not yet supply them.
    The ideal term is meaningful only in the lossless domain reported by
    :func:`ideal_twin_beam_domain`; this function returns the algebra anywhere.
    """
    S_ideal = ideal_twin_beam_noise(G_s, G_c)
    S = eta * S_ideal + (1.0 - eta)
    return add_source_excess_noise_dB(noise_ratio_dB(S), eta, excess_noise)


def intensity_difference_squeezing_dB(G_s, G_c, eta, *, excess_noise=0.0):
    """Backward-compatible alias for :func:`gain_referred_noise_dB`.

    The historical name is retained for callers, but it must not be interpreted
    as a physical squeezing spectrum without a microscopic noise covariance.
    """
    return gain_referred_noise_dB(G_s, G_c, eta, excess_noise=excess_noise)


# Origin of a twin-beam covariance. Only measured or microscopically propagated
# covariances can support a physical (not ideal-fixture) nonclassicality claim.
COVARIANCE_IDEAL_CANONICAL = "explicit_ideal_canonical_fixture"
COVARIANCE_EFFECTIVE = "assumed_effective_closure"
COVARIANCE_MEASURED = "measured"
COVARIANCE_MICROSCOPIC = "microscopic_propagated"
_COVARIANCE_ORIGINS = (COVARIANCE_IDEAL_CANONICAL, COVARIANCE_EFFECTIVE,
                       COVARIANCE_MEASURED, COVARIANCE_MICROSCOPIC)


class CovarianceUnavailable(ValueError):
    """The requested covariance class has no implementation or record."""


@dataclass(frozen=True)
class TwinBeamMoments:
    """Photon-number moments of the detected signal (s) and conjugate (c) arms.

    Counts are per detection interval. ``source`` names the input state and
    ``environment`` the channel after the source; ``covariance_origin`` is one
    of the ``COVARIANCE_*`` classes. A moment set built in the bright-seed limit
    holds the coefficients of the seed photon number n0 (n0 → ∞).
    """
    mean_s: np.ndarray
    mean_c: np.ndarray
    var_s: np.ndarray
    var_c: np.ndarray
    cov: np.ndarray
    source: str
    environment: str
    covariance_origin: str
    bright_seed_limit: bool = False

    def __post_init__(self):
        if self.covariance_origin not in _COVARIANCE_ORIGINS:
            raise ValueError(f"Unknown covariance origin {self.covariance_origin!r}")


def ideal_twin_beam_moments(gain, eta_s=1.0, eta_c=1.0, *, seed_photons=0.0,
                            env_photons_s=0.0, env_photons_c=0.0,
                            bright_seed_limit=False):
    """Detected moments of an explicitly ideal canonical twin-beam source.

    Source: the phase-insensitive amplifier a_s → √G a_s + √(G−1) a_c†,
    a_c → √G a_c + √(G−1) a_s† (G_s = G, G_c = G−1), with a coherent seed of
    ``seed_photons`` in the signal and vacuum in the conjugate. Without a seed
    this is the two-mode squeezed vacuum (thermal marginals, n̄ = G−1); with
    one, each marginal is displaced thermal.

    Channel: each arm passes a beam splitter of power transmission η whose
    open port carries a thermal state of ``env_photons`` (0 = pure loss, i.e.
    conditional binomial thinning), so n_out = η n_in + (1−η) n_E.

    The Gaussian quadrature covariance (vacuum = 1/2) gives, with
    ν = η(2G−1) + (1−η)(2n_E+1):

        <n_s> = n0 η_s G + (ν_s − 1)/2,       Var n_s = (ν_s² − 1)/4 + n0 η_s G ν_s
        <n_c> = n0 η_c (G−1) + (ν_c − 1)/2,   Var n_c = (ν_c² − 1)/4 + n0 η_c (G−1) ν_c
        Cov   = η_s η_c G (G−1) (1 + 2 n0).

    ``bright_seed_limit=True`` returns the coefficients of n0. With pure loss
    they are η_s G, η_c (G−1), η_s² A(A+B) + η_s(1−η_s)A,
    η_c² B(A+B) + η_c(1−η_c)B and 2 η_s η_c AB (A = G, B = G−1).

    This is an ideal fixture. It is not a covariance of the noncanonical,
    absorbing production FWM transfer.
    """
    G = np.asarray(gain, dtype=float)
    eta_s = np.asarray(eta_s, dtype=float)
    eta_c = np.asarray(eta_c, dtype=float)
    n_s = np.asarray(env_photons_s, dtype=float)
    n_c = np.asarray(env_photons_c, dtype=float)
    n0 = np.asarray(seed_photons, dtype=float)
    for name, value, low, high in (("gain", G, 1.0, np.inf), ("eta_s", eta_s, 0.0, 1.0),
                                   ("eta_c", eta_c, 0.0, 1.0),
                                   ("env_photons_s", n_s, 0.0, np.inf),
                                   ("env_photons_c", n_c, 0.0, np.inf),
                                   ("seed_photons", n0, 0.0, np.inf)):
        if not np.all(np.isfinite(value)) or np.any(value < low) or np.any(value > high):
            raise ValueError(f"{name} must be finite and within [{low}, {high}]")
    B = G - 1.0
    nu_s = eta_s * (2.0 * G - 1.0) + (1.0 - eta_s) * (2.0 * n_s + 1.0)
    nu_c = eta_c * (2.0 * G - 1.0) + (1.0 - eta_c) * (2.0 * n_c + 1.0)
    if bright_seed_limit:
        mean_s, mean_c = eta_s * G, eta_c * B
        var_s, var_c = mean_s * nu_s, mean_c * nu_c
        cov = 2.0 * eta_s * eta_c * G * B
        source = "coherent_seeded_bright_limit"
    else:
        mean_s = n0 * eta_s * G + 0.5 * (nu_s - 1.0)
        mean_c = n0 * eta_c * B + 0.5 * (nu_c - 1.0)
        var_s = 0.25 * (nu_s * nu_s - 1.0) + n0 * eta_s * G * nu_s
        var_c = 0.25 * (nu_c * nu_c - 1.0) + n0 * eta_c * B * nu_c
        cov = eta_s * eta_c * G * B * (1.0 + 2.0 * n0)
        source = ("vacuum_input_tmsv" if np.all(n0 == 0.0)
                  else "coherent_seeded_displaced_thermal")
    pure = np.all(n_s == 0.0) and np.all(n_c == 0.0)
    return TwinBeamMoments(
        mean_s=np.asarray(mean_s), mean_c=np.asarray(mean_c),
        var_s=np.asarray(var_s), var_c=np.asarray(var_c), cov=np.asarray(cov),
        source=source,
        environment="pure_loss_vacuum" if pure else "thermal_attenuation",
        covariance_origin=COVARIANCE_IDEAL_CANONICAL, bright_seed_limit=bright_seed_limit)


def optimal_difference_weight(moments):
    """Weight w > 0 minimizing Var(K_s − w K_c) / (<K_s> + w²<K_c>).

    Setting the derivative of the ratio to zero gives
    C m_c w² + (V_c m_s − V_s m_c) w − C m_s = 0, whose positive root is
    returned. The weight therefore depends on the full covariance and the SQL
    denominator. It equals sqrt(m_s/m_c) only when V_c m_s = V_s m_c, for
    example Poissonian arms or the ideal canonical source with equal arm
    efficiencies.
    """
    ms, mc = np.asarray(moments.mean_s, float), np.asarray(moments.mean_c, float)
    vs, vc = np.asarray(moments.var_s, float), np.asarray(moments.var_c, float)
    c = np.asarray(moments.cov, float)
    if np.any(c <= 0.0) or np.any(ms <= 0.0) or np.any(mc <= 0.0):
        raise ValueError("An optimal difference weight needs positive means and covariance")
    b = vc * ms - vs * mc
    disc = np.sqrt(b * b + 4.0 * c * c * ms * mc)
    # Stable root: avoid cancelling b against disc.
    return np.where(b >= 0.0, 2.0 * c * ms / (b + disc), (disc - b) / (2.0 * c * mc))


def _difference_weight(reference_weight, mean_s, mean_c, moments=None):
    if not isinstance(reference_weight, str):
        return np.asarray(reference_weight, dtype=float)
    mode = reference_weight.lower()
    if mode == "raw":
        return np.asarray(1.0)
    if mode == "dc":
        return mean_s / np.maximum(mean_c, 1e-30)
    if mode == "shot":
        return np.sqrt(mean_s / np.maximum(mean_c, 1e-30))
    if mode in ("optimal", "opt"):
        if moments is None:
            raise ValueError("An optimal weight needs the arm covariance")
        return optimal_difference_weight(moments)
    raise ValueError("reference_weight must be scalar, raw, dc, shot or optimal")


def difference_noise(moments, reference_weight=1.0):
    """Var(K_s − w K_c) normalized to the shot noise <K_s> + w²<K_c>.

    ``reference_weight`` is a scalar, "raw" (w=1), "dc" (cancels the mean
    currents), "shot" (sqrt of the mean ratio) or "optimal"
    (:func:`optimal_difference_weight`).
    """
    w = _difference_weight(reference_weight, moments.mean_s, moments.mean_c, moments)
    var = moments.var_s + w * w * moments.var_c - 2.0 * w * moments.cov
    shot = moments.mean_s + w * w * moments.mean_c
    return var / np.maximum(shot, 1e-30)


def twin_beam_correlations(moments):
    """g² functions and the Cauchy–Schwarz ratio of a typed moment set.

    g²_ii = 1 + (Var n_i − <n_i>)/<n_i>² and g²_sc = 1 + Cov/(<n_s><n_c>), so
    a seeded (displaced-thermal) marginal is not forced to g² = 2. Only a
    measured or microscopically propagated covariance supports a physical
    nonclassicality claim; the ideal fixture supports an ideal claim only.
    """
    if moments.bright_seed_limit:
        raise ValueError("Coincidence correlations require absolute photon-count moments, "
                         "not coefficients per bright-seed photon")
    ms, mc = np.asarray(moments.mean_s, float), np.asarray(moments.mean_c, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        g2_ss = np.where(ms > 0, 1.0 + (moments.var_s - ms) / ms**2, np.nan)
        g2_cc = np.where(mc > 0, 1.0 + (moments.var_c - mc) / mc**2, np.nan)
        g2_sc = np.where((ms > 0) & (mc > 0), 1.0 + moments.cov / (ms * mc), np.nan)
        ratio = g2_sc ** 2 / (g2_ss * g2_cc)
    origin = moments.covariance_origin
    violated = np.asarray(ratio > 1.0)
    return {
        "g2_ss": g2_ss, "g2_cc": g2_cc, "g2_sc": g2_sc, "cauchy_schwarz": ratio,
        "evidence": {"origin": origin, "source": moments.source,
                     "environment": moments.environment},
        "ideal_nonclassicality": violated if origin == COVARIANCE_IDEAL_CANONICAL else None,
        "physical_nonclassicality": (
            violated if origin in (COVARIANCE_MEASURED, COVARIANCE_MICROSCOPIC) else None),
    }


def balanced_twin_beam_noise(
        G_s, G_c, eta_s=1.0, eta_c=1.0, *, reference_weight=1.0,
        source_noise=None, covariance=None,
        seed_excess_noise=0.0, reference_excess_noise=0.0, coherent_background_fraction=0.0):
    """
    Twin-beam intensity-difference noise with explicit arm efficiencies.

    The returned value is linear noise power normalized to the coherent-state
    shot-noise level of the same weighted photocurrent difference,

        D = I_s - w I_c,      S = Var(D) / (I_s + w^2 I_c).

    `eta_s` and `eta_c` are external intensity efficiencies after the FWM
    source (path loss and detector QE). Absorption inside the cell belongs to
    the source propagation and must not be passed here a second time.
    `reference_weight` is a scalar electronic gain or "raw", "dc", "shot"
    (w = sqrt(<I_s>/<I_c>)) or "optimal" (derived from the covariance; see
    :func:`optimal_difference_weight`).

    `covariance` selects the closure. Two mean gains do not determine it:

    - None or "effective" (default): an assumed effective closure. Each arm is
      treated as Poissonian and the covariance is chosen so that w=1 with
      equal efficiencies gives (G_s − G_c)²/(G_s + G_c). It serves
      noncanonical production gains. With unequal efficiencies or w ≠ 1 it is
      an approximation: for an ideal canonical source it can differ from the
      exact result by order unity. "shot" is optimal only inside this closure.
    - "ideal_canonical": the exact bright-seed covariance of
      :func:`ideal_twin_beam_moments`. It requires G_s − G_c = 1.
    - "microscopic": raises :class:`CovarianceUnavailable`; the seeded path
      has no distributed Langevin covariance.

    `source_noise`, when provided, is a measured or paper-anchored source
    intensity-difference noise in linear units for the symmetric raw
    difference. Unequal efficiencies or a weight other than 1 then need the
    effective closure declared explicitly (``covariance="effective"``).

    At the analysis frequency, seed_excess_noise is the incident seed's classical
    excess PSD in units of its own shot PSD (total input PSD/SNL - 1). It propagates
    as common intensity fluctuations of the two amplified fields. An independent
    coherent background contributes coherent_background_fraction of the total
    detected, weighted shot noise. reference_excess_noise is an additional
    electronics/background PSD divided by that total detected shot noise.
    A source_noise input should exclude any separately specified seed noise.

    For eta_s == eta_c == eta, w == 1 and source_noise is None both closures
    reduce exactly to `intensity_difference_squeezing_dB(..., eta)` in linear
    units at G_s − G_c = 1.
    """
    G_s = np.asarray(G_s, dtype=float)
    G_c = np.asarray(G_c, dtype=float)
    eta_s = np.clip(np.asarray(eta_s, dtype=float), 0.0, 1.0)
    eta_c = np.clip(np.asarray(eta_c, dtype=float), 0.0, 1.0)
    seed = np.asarray(seed_excess_noise, dtype=float)
    electronics = np.asarray(reference_excess_noise, dtype=float)
    background = np.asarray(coherent_background_fraction, dtype=float)
    if np.any(~np.isfinite(seed) | (seed < 0) | ~np.isfinite(electronics) | (electronics < 0)):
        raise ValueError("Excess noise PSDs must be finite and nonnegative")
    if np.any(~np.isfinite(background) | (background < 0) | (background > 1)):
        raise ValueError("The coherent background fraction must be in [0, 1]")

    if covariance == "microscopic":
        raise CovarianceUnavailable(
            "No microscopically propagated twin-beam covariance is available; "
            "the seeded FWM path lacks the distributed Langevin solve.")
    if covariance == "ideal_canonical":
        if source_noise is not None:
            raise ValueError("source_noise replaces the source covariance; "
                             "it cannot be combined with the ideal canonical fixture")
        if (not np.all(np.isfinite(G_s)) or not np.all(np.isfinite(G_c))
                or np.any(G_s < 1.0) or np.any(G_c < 0.0)
                or not np.allclose(G_s - G_c, 1.0, rtol=1e-9, atol=1e-12)):
            raise ValueError("Ideal canonical fixture requires G_s>=1, G_c>=0 and G_s-G_c=1")
        moments = ideal_twin_beam_moments(G_s, eta_s, eta_c, bright_seed_limit=True)
    elif covariance in (None, "effective"):
        moments = _effective_balanced_moments(G_s, G_c, eta_s, eta_c, reference_weight,
                                              source_noise, covariance)
        if (not np.any(seed) and isinstance(reference_weight, str)
                and reference_weight.lower() in ("optimal", "opt")):
            # For the Poisson-arm effective closure this is also a minimizer
            # when the covariance is zero and all positive weights are equivalent.
            reference_weight = "shot"
    else:
        raise ValueError("covariance must be None, 'effective', 'ideal_canonical' or 'microscopic'")

    ms, mc = moments.mean_s, moments.mean_c
    weight_moments = moments
    if np.any(seed) and isinstance(reference_weight, str) and reference_weight.lower() in ("opt", "optimal"):
        # For optimization the input fluctuations are a rank-one addition
        # to the arm covariance, proportional to (ms, mc) (ms, mc)^T.
        weight_moments = replace(moments, var_s=moments.var_s + seed * ms**2,
                                 var_c=moments.var_c + seed * mc**2,
                                 cov=moments.cov + seed * ms * mc)
    w = _difference_weight(reference_weight, ms, mc, weight_moments)
    twin_noise = difference_noise(moments, w)
    # Project that rank-one term before squaring, so even very large common
    # input RIN cancels at the DC-balanced weight without numerical subtraction.
    if np.any(seed):
        twin_noise = twin_noise + seed * (ms - w * mc)**2 / np.maximum(ms + w*w*mc, 1e-30)
    return np.maximum((1.0 - background) * twin_noise + background + electronics, 0.0)


def _effective_balanced_moments(G_s, G_c, eta_s, eta_c, reference_weight, source_noise, covariance):
    if source_noise is None:
        # Source intensity-difference covariance consistent with the conserved
        # (N_s − N_c) result: at w=1, eta_s=eta_c this gives exactly
        # Var/SQL = (G_s − G_c)²/(G_s + G_c) = `ideal_twin_beam_noise` (lossless
        # → 1/(2G−1)). cov0 = [(G_s + G_c) − (G_s − G_c)²]/2 (= G_c at G_s−G_c=1),
        # clipped to the Cauchy-Schwarz bound √(G_s G_c) and ≥ 0.
        cov0 = 0.5 * ((G_s + G_c) - (G_s - G_c) ** 2)
        cov0 = np.clip(cov0, 0.0, np.sqrt(np.maximum(G_s * G_c, 0.0)))
    else:
        if isinstance(reference_weight, str):
            unit_weight = reference_weight.lower() == "raw"
        else:
            unit_weight = bool(np.all(np.asarray(reference_weight, dtype=float) == 1.0))
        if not (unit_weight and np.all(eta_s == eta_c)) and covariance != "effective":
            raise ValueError(
                "A scalar source_noise describes the symmetric raw difference; unequal "
                "efficiencies or a weight other than 1 need covariance='effective'")
        S0 = np.clip(np.asarray(source_noise, dtype=float), 0.0, None)
        cov0 = 0.5 * (G_s + G_c) * (1.0 - S0)
        cov0 = np.clip(cov0, 0.0, np.sqrt(np.maximum(G_s * G_c, 0.0)))
    mean_s, mean_c = eta_s * G_s, eta_c * G_c
    return TwinBeamMoments(mean_s, mean_c, mean_s, mean_c, eta_s * eta_c * cov0,
                           "bright_seed_poisson_arm_closure", "external_pure_loss",
                           COVARIANCE_EFFECTIVE, bright_seed_limit=True)


@dataclass(frozen=True)
class SeededDCReadout:
    diagnostic_db: np.ndarray
    readout_db: np.ndarray
    available: np.ndarray
    status: np.ndarray


def _seeded_poisson_correlation(gs, gc):
    """Compute the clipped Poisson-arm correlation without huge products."""
    scale = np.maximum(gs, gc)
    root_ratio = np.sqrt(np.minimum(gs, gc)) / np.sqrt(scale)
    # At a normalized gap >= sqrt(2) the nonnegative covariance is zero.
    # Calculate the gain difference first so a small, resolved gap stays resolved.
    gap = np.minimum(np.abs(gs - gc) / np.sqrt(scale), np.sqrt(2.0))
    covariance_over_scale = np.clip(0.5 * (1.0 + root_ratio**2 - gap**2), 0.0, root_ratio)
    return covariance_over_scale / root_ratio


def seeded_dc_readout(G_s, G_c, eta_s, eta_c, *, reference_excess_noise=0.0,
                      upstream_valid=True):
    """Return an effective DC-balanced noise readout and a separate diagnostic.

    The effective source is the existing bright-seed Poisson-arm closure with
    inferred nonnegative covariance. This function accepts already-propagated
    power gains, external efficiencies, and additive PSD in detected SQL units.
    It covers neither measured/microscopic source covariance nor other weights.

    Positive means are evaluated even if the raw weighted SQL would underflow.
    A zero arm has no defined finite DC-balanced normalized observable here.
    `upstream_valid` is independent of noise arithmetic and defaults to true
    for already-qualified inputs. Supply the appropriate energy/eligibility
    mask when evaluating raw propagation output. A rejected row keeps the
    arithmetic diagnostic, with NaN in the reported readout.
    """
    physical = np.asarray(upstream_valid)
    if physical.dtype.kind != "b":
        raise TypeError("upstream_valid must be a boolean mask")
    gs, gc, es, ec, extra, physical = np.broadcast_arrays(
        np.asarray(G_s, dtype=float), np.asarray(G_c, dtype=float),
        np.asarray(eta_s, dtype=float), np.asarray(eta_c, dtype=float),
        np.asarray(reference_excess_noise, dtype=float), physical,
    )
    valid_input = (np.isfinite(gs) & np.isfinite(gc) & (gs >= 0.0) & (gc >= 0.0)
                   & np.isfinite(es) & np.isfinite(ec) & (es >= 0.0) & (es <= 1.0)
                   & (ec >= 0.0) & (ec <= 1.0) & np.isfinite(extra) & (extra >= 0.0))
    balanced = valid_input & (gs > 0.0) & (gc > 0.0) & (es > 0.0) & (ec > 0.0)
    root_eta_s, root_eta_c = np.sqrt(es[balanced]), np.sqrt(ec[balanced])
    root_ms = root_eta_s * np.sqrt(gs[balanced])
    root_mc = root_eta_c * np.sqrt(gc[balanced])
    t = np.minimum(root_ms, root_mc) / np.maximum(root_ms, root_mc)
    source_rho = _seeded_poisson_correlation(gs[balanced], gc[balanced])
    detection_rho = root_eta_s * root_eta_c
    rho = detection_rho * source_rho
    # With DC weight w=m_s/m_c, S=1-rho*2*t/(1+t^2). The equivalent
    # positive sum avoids a cancellation when the arms and rho approach one.
    eta_s_valid, eta_c_valid = es[balanced], ec[balanced]
    detection_deficit = (
        (1.0 - eta_s_valid) + eta_s_valid * (1.0 - eta_c_valid)
    ) / (1.0 + detection_rho)
    ratio = (detection_deficit + detection_rho * (1.0 - source_rho)
             + rho * (1.0 - t)**2 / (1.0 + t**2))
    diagnostic = np.full(gs.shape, np.nan)
    diagnostic[balanced] = noise_ratio_dB(ratio + extra[balanced])

    available = balanced & physical
    status = np.full(gs.shape, "INVALID_INPUT", dtype="<U32")
    status[valid_input & ~balanced] = "UNAVAILABLE_DC_SQL"
    status[valid_input & ~physical] = "UPSTREAM_REJECTED"
    status[available] = "AVAILABLE_EFFECTIVE_ONLY"
    status[available & (diagnostic == -np.inf)] = NOISE_STATUS_IDEAL_ZERO
    return SeededDCReadout(diagnostic, np.where(available, diagnostic, np.nan), available, status)


def balanced_twin_beam_squeezing_dB(
        G_s, G_c, eta_s=1.0, eta_c=1.0, *, reference_weight=1.0,
        source_noise=None, covariance=None,
        seed_excess_noise=0.0, reference_excess_noise=0.0, coherent_background_fraction=0.0):
    """dB wrapper for `balanced_twin_beam_noise`."""
    S = balanced_twin_beam_noise(
        G_s, G_c, eta_s, eta_c, reference_weight=reference_weight,
        source_noise=source_noise, covariance=covariance,
        seed_excess_noise=seed_excess_noise,
        reference_excess_noise=reference_excess_noise,
        coherent_background_fraction=coherent_background_fraction)
    return noise_ratio_dB(S)


def segmented_loss_noise_squeezing_dB(
        G_s, G_c, eta, *, in_cell_loss_frac=0.0,
        seed_excess_noise=0.0, pump_scatter_noise=0.0,
        eom_residual_noise=0.0):
    """Legacy gain-referred fixture. All three excess PSD terms use detected SNL."""
    S_ideal = ideal_twin_beam_noise(G_s, G_c)
    tau_cell = 1.0 - np.clip(float(in_cell_loss_frac), 0.0, 1.0)
    S_cell = tau_cell * S_ideal + (1.0 - tau_cell)
    tech = (max(float(seed_excess_noise), 0.0)
            + max(float(pump_scatter_noise), 0.0)
            + max(float(eom_residual_noise), 0.0))
    S = eta * S_cell + (1.0 - eta) + tech
    return noise_ratio_dB(S)


# =========================================================
# Absorption-cluster observables (OD / AT / EIT / CPT)
# =========================================================
def chi_phys(chi_bar, N_atoms, dipole=None, line_strength=None):
    """
    Physical linear susceptibility from the dimensionless χ̄ = ρ_probe / Ω_probe.

    Same coupling convention as `gain_from_chi`:
        χ_phys = −2 N · LINE_STRENGTH_FACTOR · |d|² / (ε₀ ℏ) · χ̄
    so a passive transition is absorptive (Im χ_phys > 0 on resonance) and the
    line-strength factor is the same calibration knob used by the FWM path.
    """
    if dipole is None:
        dipole = constants.DIPOLE_D1
    if line_strength is None:
        line_strength = constants.LINE_STRENGTH_FACTOR
    coupling = -2.0 * N_atoms * line_strength * dipole**2 / (constants.EPS_0 * constants.HBAR)
    return coupling * chi_bar


def absorption_coefficient(chi_bar, k, N_atoms, dipole=None, line_strength=None):
    """α = k · Im(χ_phys)  [1/m].  Returns (α, χ_phys)."""
    xp = chi_phys(chi_bar, N_atoms, dipole=dipole, line_strength=line_strength)
    return k * np.imag(xp), xp


def pump_refractive_mismatch(k_pump, chi_pump_phys):
    """Pump-index term ``k_p Re(chi_pump)`` [1/m] added to the vacuum mismatch.

    A pump phase phi(z) multiplies the parametric vertices by exp(+-2i*phi).
    Removing it from the vertices adds this term to ``2k_p-k_s-k_c`` and leaves
    the probe and conjugate diagonal susceptibilities unchanged. The pump chi
    must come from the same steady state as the weak chi.
    """
    return float(k_pump * np.real(chi_pump_phys))


def transmission(alpha, L):
    """Beer-Lambert intensity transmission T = exp(−αL)."""
    return np.exp(-alpha * L)


def optical_depth(alpha, L):
    """Natural-log intensity attenuation τ = −ln(T) = αL (dimensionless).

    Evaluate from the attenuation coefficient, rather than taking a logarithm
    of the transmission, so the result remains finite when T underflows to zero.
    For a collected nonlinear beam, alpha is its effective attenuation
    coefficient and τ describes the collected power transmission.
    """
    return alpha * L


def optical_depth_from_transmission(transmission):
    """Measured depth from absolute intensity ratios. Missing values remain gaps.

    Non-positive samples have no finite logarithm. Ratios above unity are
    valid, including noisy points above the measured reference. For model
    predictions use optical_depth(alpha, L) to preserve opaque samples.
    """
    values = np.asarray(transmission, dtype=float)
    valid = np.isfinite(values) & (values > 0)
    return -np.log(values, out=np.full_like(values, np.nan), where=valid)


def decadic_absorbance_from_depth(depth):
    """Base-10 absorbance from natural-log intensity attenuation."""
    return depth / np.log(10.0)


def decadic_absorbance(alpha, L):
    """Decadic absorbance A10 = −log10(T) = αL / ln(10), dimensionless."""
    return decadic_absorbance_from_depth(optical_depth(alpha, L))


def optical_density(alpha, L):
    """Compatibility name for decadic absorbance, preserving its base-10 value.

    Use ``optical_depth`` for the distinct natural-log quantity τ = αL.
    """
    return decadic_absorbance(alpha, L)


def refractive_index(chi_phys_axis):
    """*Phase* refractive index n ≈ 1 + Re(χ)/2 (dilute vapor, |χ| ≪ 1).

    The single place the dilute-vapor convention lives: `group_index` and every
    scheme-level dispersion readout call this instead of re-deriving n.
    """
    return 1.0 + 0.5 * np.real(chi_phys_axis)


def single_pass_phase(chi_phys_axis, k, L):
    """Single-pass phase shift relative to vacuum, φ = k·(n − 1)·L  [rad].

    A *phase* quantity (not a group delay); pair it with `group_index` when the
    envelope velocity is what matters.
    """
    return k * (refractive_index(chi_phys_axis) - 1.0) * L


def group_index(chi_phys_axis, detuning_axis, omega0):
    """
    Group index n_g = n + ω dn/dω with n ≈ 1 + Re(χ)/2 (dilute vapor).
    `detuning_axis` is the probe detuning (rad/s); ω ≈ omega0 near resonance.
    Returned per point via a centred gradient of Re(χ).
    """
    n_re = refractive_index(chi_phys_axis)
    dn_dw = np.gradient(n_re, detuning_axis)
    return n_re + omega0 * dn_dw
