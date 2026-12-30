"""Photodetection: photon energy and flux, responsivity, shot noise, detectors.

One implementation, for every scheme, of the conversions between optical power,
photon flux and photocurrent and of coherent-light shot noise:

    E = h nu,   Phi = eta P / (h nu),   R = eta e lambda / (h c),
    S_i = 2 e I  [A^2/Hz],   S_P = 2 hbar omega P  [W^2/Hz],

all one-sided.  It also holds the balanced-detector budget: two photodiode arms,
common-mode RIN with a correlation coefficient, and input-referred electronics
noise of the difference output.  Noise amplitudes are one-sided ASDs per
sqrt(Hz); an RMS needs the electrical equivalent noise bandwidth (asd_to_rms).

Squeezing has one readout law for every scheme (user decision, 2026-12-24):

    S = 1 + 2 u^dagger C u / I0 + eps.

``C = V - I/2`` is the symmetrised field covariance at the cell output minus
vacuum; the conjugate enters as a creation operator.  ``u_i = eta_i w_i`` with
``w`` the mean output field (or the LO) times the electronic weight and delay.
``I0 = sum |u_i|^2/eta_i = sum eta_i |w_i|^2`` is the shot noise of the signal
light only.  ``eps`` is everything else over ``I0``: electronics, dark current,
pump leakage, unpaired sidebands.  A shot-noise reference that already contains
part of ``eps`` divides ``S`` by one plus that part (referenced_ratio).
"""

from dataclasses import dataclass

import numpy as np

from . import constants


def _require_finite_nonnegative(name, value):
    value = float(value)
    if not np.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return value


def _require_finite_positive(name, value):
    value = float(value)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def photon_energy(frequency_hz):
    """Photon energy h*nu [J] at optical frequency nu [Hz]."""
    return constants.PLANCK * frequency_hz


def photon_flux(power_w, frequency_hz, efficiency=1.0):
    """Detected photon flux eta*P/(h*nu) [1/s]."""
    return efficiency * power_w / photon_energy(frequency_hz)


def shot_noise_current_psd(current_a):
    """One-sided Schottky current-noise PSD S_i = 2 e I [A^2/Hz]."""
    return 2.0 * constants.ELEMENTARY_CHARGE * current_a


def weighted_shot_noise_current_psd(probe_current_a, conjugate_current_a=0.0, *,
                                    weight=1.0, probe_response=1.0,
                                    conjugate_response=1.0):
    """One-sided weighted balanced shot-noise PSD 2 e (|a|^2 I_p + |b|^2 I_c).

    Here ``a = probe_response`` and ``b = weight * conjugate_response``.
    Reuses ``shot_noise_current_psd`` as the single source of truth for ``2 e I``.
    """
    i_p = _require_finite_nonnegative("probe_current_a", probe_current_a)
    i_c = _require_finite_nonnegative("conjugate_current_a", conjugate_current_a)
    w = complex(weight)
    h_p = complex(probe_response)
    h_c = complex(conjugate_response)
    if not (np.isfinite(w.real) and np.isfinite(w.imag)):
        raise ValueError("weight must be finite")
    if not (np.isfinite(h_p.real) and np.isfinite(h_p.imag)):
        raise ValueError("probe_response must be finite")
    if not (np.isfinite(h_c.real) and np.isfinite(h_c.imag)):
        raise ValueError("conjugate_response must be finite")
    a2 = (h_p.real * h_p.real) + (h_p.imag * h_p.imag)
    b = w * h_c
    b2 = (b.real * b.real) + (b.imag * b.imag)
    return shot_noise_current_psd(a2 * i_p + b2 * i_c)


def excess_covariance(symmetrised_covariance):
    """``C = V - I/2``: zero for vacuum and for coherent light on any mean field."""
    v = np.asarray(symmetrised_covariance, dtype=complex)
    if v.ndim < 2 or v.shape[-1] != v.shape[-2]:
        raise ValueError("square symmetrised covariance required")
    return v - 0.5 * np.eye(v.shape[-1])


def squeezing_ratio(excess, field_weights, efficiencies, *, added=0.0):
    """The readout law ``S = 1 + 2 u^dagger C u / I0 + eps`` (shot noise = 1).

    ``excess`` is ``C`` with shape ``(..., n, n)``, ``field_weights`` is ``w``
    ``(..., n)`` and ``efficiencies`` is ``eta`` ``(n,)`` in [0, 1].  The photo-
    current amplitude is ``w^dagger`` times the detected field.  A list that
    names each beam twice (annihilation and creation part) counts it twice in
    both ``u^dagger C u`` and ``I0``.  ``added`` is ``eps``.
    """
    c = np.asarray(excess, dtype=complex)
    w = np.asarray(field_weights, dtype=complex)
    eta = np.asarray(efficiencies, dtype=float)
    n = c.shape[-1] if c.ndim >= 2 else 0
    if not n or c.shape[-2] != n or w.shape[-1:] != (n,) or eta.shape != (n,):
        raise ValueError("matching covariance, field weights and efficiencies required")
    if not (np.isfinite(c).all() and np.isfinite(w).all()):
        raise ValueError("finite covariance and field weights required")
    if not np.isfinite(eta).all() or np.any((eta < 0.0) | (eta > 1.0)):
        raise ValueError("efficiencies must lie between 0 and 1")
    extra = np.asarray(added, dtype=float)
    if not np.isfinite(extra).all() or np.any(extra < 0.0):
        raise ValueError("added noise must be finite and non-negative")
    u = eta * w
    signal_shot = np.sum(eta * np.abs(w) ** 2, axis=-1)
    if np.any(signal_shot <= 0.0):
        raise ValueError("no detected signal light; shot-noise units are undefined")
    projected = np.einsum("...i,...ij,...j->...", u.conj(), c, u)
    size = np.einsum("...i,...ij,...j->...", np.abs(u), np.abs(c), np.abs(u))
    if np.any(np.abs(projected.imag) > 1e-9 * size):
        raise ValueError("covariance must be Hermitian")
    return 1.0 + 2.0 * projected.real / signal_shot + extra


def intensity_difference_weights(carriers, current_response, balance):
    """``w`` of the current ``i_probe - g i_conjugate`` for bright carriers.

    Component order ``(a_p(W), a_c(W), a_p^dagger(-W), a_c^dagger(-W))``.
    ``carriers`` are the two mean output fields before loss and
    ``current_response`` is ``(..., 2)``, the complex response of each arm.
    """
    beta = np.asarray(carriers, dtype=complex)
    h = np.asarray(current_response, dtype=complex)
    if beta.shape != (2,) or h.shape[-1:] != (2,):
        raise ValueError("two carriers and two arm responses required")
    gains = np.conj(h) * np.array([1.0, -float(balance)])
    return np.concatenate([gains * beta, gains * beta.conj()], axis=-1)


def homodyne_weights(phase_rad):
    """``w`` of ``exp(-i phase) a(W) + exp(i phase) a^dagger(-W)``, unit LO amplitude."""
    phase = np.asarray(phase_rad, dtype=float)
    return np.stack([np.exp(1j * phase), np.exp(-1j * phase)], axis=-1)


def amplifier_noise_psd(frequency_hz, white_a2_per_hz, quadratic_a2_per_hz3=0.0):
    """Input-referred transimpedance noise ``A + B f^2`` [A^2/Hz], one-sided.

    ``A`` is the thermal and current noise. ``B`` is the amplifier voltage noise
    across the input capacitance, ``(2 pi C e_n)^2``. Both are declared or
    measured with the light off; neither is fitted to a squeezing trace.
    """
    frequency = np.asarray(frequency_hz, dtype=float)
    if not np.isfinite(frequency).all():
        raise ValueError("finite frequencies required")
    white = _require_finite_nonnegative("white_a2_per_hz", white_a2_per_hz)
    quadratic = _require_finite_nonnegative("quadratic_a2_per_hz3", quadratic_a2_per_hz3)
    return white + quadratic * frequency ** 2


def noise_equivalent_current(nep_w_per_rthz, responsivity_a_per_w):
    """Amplifier current noise ``R NEP`` [A/sqrt(Hz)] of a noise-equivalent power.

    A data-sheet NEP belongs to the responsivity it was stated with. The caller
    says which responsivity that is.
    """
    return responsivity_a_per_w * nep_w_per_rthz


def delayed_arm_response(frequency_hz, delays_s, gains=(1.0, 1.0)):
    """Arm responses ``g_j exp(2 pi i f tau_j)``, shape ``(frequency, 2)``.

    ``tau_j > 0`` delays that current, in the spectral convention
    ``i(f) = int i(t) exp(2 pi i f t) dt`` of the sideband readout. Only the
    difference of the two delays changes an intensity-difference spectrum.
    """
    frequency = np.atleast_1d(np.asarray(frequency_hz, dtype=float))
    delays, gain = np.asarray(delays_s, dtype=float), np.asarray(gains, dtype=complex)
    if frequency.ndim != 1 or delays.shape != (2,) or gain.shape != (2,) or not (
            np.isfinite(frequency).all() and np.isfinite(delays).all() and np.isfinite(gain).all()):
        raise ValueError("finite frequency axis and one delay and gain per arm required")
    return gain * np.exp(2j * np.pi * frequency[:, None] * delays)


def photodiode_arm_response(frequency_hz, delays_s=(0.0, 0.0), time_constants_s=(0.0, 0.0),
                            gains=(1.0, 1.0)):
    """Arm responses ``g_j exp(2 pi i f tau_j)/(1 - 2 pi i f R_j C_j)``, shape ``(frequency, 2)``.

    ``R_j C_j`` is the series resistance times the junction capacitance of photodiode
    ``j`` into a shared input node. Same spectral sign as delayed_arm_response. The
    response is an electronic weight: it adds no vacuum noise, unlike a loss.
    """
    constants_s = np.asarray(time_constants_s, dtype=float)
    if constants_s.shape != (2,) or not np.isfinite(constants_s).all() or np.any(constants_s < 0.0):
        raise ValueError("one finite non-negative time constant per arm required")
    response = delayed_arm_response(frequency_hz, delays_s, gains)
    if not constants_s.any():
        return response
    frequency = np.atleast_1d(np.asarray(frequency_hz, dtype=float))
    return response / (1.0 - 2j * np.pi * frequency[:, None] * constants_s)


def common_mode_rejection(current_response, currents_a, balance=1.0):
    """``|h_p I_p| / |h_p I_p - g h_c I_c|``: common-mode rejection, the probe arm as reference.

    An amplitude ratio per frequency (``20 log10`` for dB), infinite for an exact match.
    One blocked arm against the balanced output, as detector data sheets define it.
    """
    h, current, weight = _two_arm_currents(current_response, currents_a, balance)
    arm = np.abs(h[..., 0] * current[0])
    if np.any(arm <= 0.0):
        raise ValueError("the reference arm carries no signal")
    difference = np.abs(h[..., 0] * current[0] - weight * h[..., 1] * current[1])
    out = np.full(arm.shape, np.inf)
    np.divide(arm, difference, out=out, where=difference > 0.0)
    return out


def split_reference_factor(current_response, currents_a, balance=1.0):
    """Shot noise of two arms over that of the same total current split 50:50.

    One when both arms respond equally, whatever the two currents. referenced_ratio
    takes it as ``signal_over_reference``.
    """
    h, current, weight = _two_arm_currents(current_response, currents_a, balance)
    if current.sum() <= 0.0:
        raise ValueError("no current; the shot-noise reference is undefined")
    squared = np.abs(h) ** 2 * np.array([1.0, weight ** 2])
    reference = squared.sum(axis=-1) * (current.sum() / 2.0)
    if np.any(reference <= 0.0):
        raise ValueError("no response; the shot-noise reference is undefined")
    # Written as one plus the mismatch term, so equal responses give exactly one.
    return 1.0 + (squared[..., 0] - squared[..., 1]) * (current[0] - current[1]) / 2.0 / reference


def _two_arm_currents(current_response, currents_a, balance):
    h, current = np.asarray(current_response, dtype=complex), np.asarray(currents_a, dtype=float)
    weight = _require_finite_nonnegative("balance", balance)
    if h.shape[-1:] != (2,) or current.shape != (2,) or not (
            np.isfinite(h).all() and np.isfinite(current).all()) or np.any(current < 0.0):
        raise ValueError("two finite arm responses and two finite non-negative currents required")
    return h, current, weight


def transimpedance_shape(frequency_hz, natural_frequency_hz, damping):
    """``G(f) = 1/(1 - f^2/f*^2 - i p f/f*)`` of a second-order transimpedance stage.

    The output voltage is ``R_F G(f)`` times the input current. ``p = sqrt(2)`` is
    maximally flat, a smaller ``p`` peaks and a larger one is overdamped.
    """
    frequency = np.asarray(frequency_hz, dtype=float)
    if not np.isfinite(frequency).all():
        raise ValueError("finite frequencies required")
    x = frequency / _require_finite_positive("natural_frequency_hz", natural_frequency_hz)
    return 1.0 / (1.0 - x ** 2 - 1j * _require_finite_positive("damping", damping) * x)


def transimpedance_parameters(feedback_ohm, gain_bandwidth_hz, input_capacitance_f,
                              feedback_capacitance_f):
    """``(f*, p)`` of the stage from its components (Masalov 2017).

    ``f* = sqrt(GBW/(2 pi R_F (C_in + C_F)))`` and ``p = (2 pi R_F C_F + 1/GBW) f*``.
    ``C_in`` is all capacitance on the input node: photodiodes, wiring and amplifier.
    """
    feedback = _require_finite_positive("feedback_ohm", feedback_ohm)
    bandwidth = _require_finite_positive("gain_bandwidth_hz", gain_bandwidth_hz)
    input_c = _require_finite_nonnegative("input_capacitance_f", input_capacitance_f)
    feedback_c = _require_finite_nonnegative("feedback_capacitance_f", feedback_capacitance_f)
    total = _require_finite_positive("total capacitance", input_c + feedback_c)
    natural = np.sqrt(bandwidth / (2.0 * np.pi * feedback * total))
    return float(natural), float((2.0 * np.pi * feedback * feedback_c + 1.0 / bandwidth) * natural)


def transimpedance_figures(natural_frequency_hz, damping):
    """``(-3 dB frequency, peak of |G|, peak frequency)`` in closed form; no peak is ``1, 0``."""
    natural = _require_finite_positive("natural_frequency_hz", natural_frequency_hz)
    p2 = _require_finite_positive("damping", damping) ** 2
    half = 1.0 - p2 / 2.0
    # Positive root y of y^2 - 2 h y - 1 = 0; the second form avoids cancellation for h < 0.
    root = np.hypot(half, 1.0)
    y = half + root if half >= 0.0 else 1.0 / (root - half)
    corner = float(natural * np.sqrt(y))
    if half <= 0.0:
        return corner, 1.0, 0.0
    return corner, float(1.0 / np.sqrt(p2 * (1.0 - p2 / 4.0))), float(natural * np.sqrt(half))


def transimpedance_band_integrals(natural_frequency_hz, damping):
    """``(int |G|^2 df, int f^2 |G|^2 df)`` over all positive frequencies, [Hz] and [Hz^3].

    The mean square output voltage of ``A + B f^2`` is ``R_F^2`` times ``A`` and ``B``
    contracted with these. Any narrower band gives less.
    """
    natural = _require_finite_positive("natural_frequency_hz", natural_frequency_hz)
    flat = 0.5 * np.pi * natural / _require_finite_positive("damping", damping)
    return flat, flat * natural ** 2


def transimpedance_noise_coefficients(feedback_ohm, temperature_k, *, current_noise_a_per_rthz=0.0,
                                      voltage_noise_v_per_rthz=0.0, input_capacitance_f=0.0,
                                      feedback_capacitance_f=0.0):
    """``(A, B)`` of amplifier_noise_psd from the components of the stage.

    ``A = i_A^2 + 4 k T/R_F + e_A^2/R_F^2`` and ``B = (2 pi (C_in + C_F) e_A)^2``.
    """
    feedback = _require_finite_positive("feedback_ohm", feedback_ohm)
    temperature = _require_finite_nonnegative("temperature_k", temperature_k)
    current = _require_finite_nonnegative("current_noise_a_per_rthz", current_noise_a_per_rthz)
    voltage = _require_finite_nonnegative("voltage_noise_v_per_rthz", voltage_noise_v_per_rthz)
    capacitance = (_require_finite_nonnegative("input_capacitance_f", input_capacitance_f)
                   + _require_finite_nonnegative("feedback_capacitance_f", feedback_capacitance_f))
    white = current ** 2 + 4.0 * constants.KB * temperature / feedback + (voltage / feedback) ** 2
    return white, (2.0 * np.pi * capacitance * voltage) ** 2


def photodiode_compression(power_w, saturation_power_w, exponent=1.0):
    """``(DC loss, small-signal loss)`` of the law ``I = R P (1 - (P/P_s)^n)``.

    The small-signal loss ``(n + 1) (P/P_s)^n`` comes first. Lost carriers are neither
    an electronic weight nor one efficiency, so this belongs in a limit, not in a readout.
    """
    power = np.asarray(power_w, dtype=float)
    if not np.isfinite(power).all() or np.any(power < 0.0):
        raise ValueError("power_w must be finite and non-negative")
    order = _require_finite_positive("exponent", exponent)
    loss = (power / _require_finite_positive("saturation_power_w", saturation_power_w)) ** order
    return loss, (order + 1.0) * loss


def referenced_ratio(ratio, signal_shot_psd, *, in_reference_psd=0.0, outside_psd=0.0,
                     signal_over_reference=1.0):
    """Reading of ``S`` against a reference that holds more than the signal shot noise.

    ``in_reference_psd`` is added noise present in the signal and in the
    reference trace (for example the shot noise of unpaired light);
    ``outside_psd`` is present in the signal only.  With ``eps`` in units of the
    signal shot noise this is ``(S + eps)/(1 + eps_in_reference)``.
    ``signal_over_reference`` is the signal shot noise over that of the coherent
    reference light when the two differ (split_reference_factor).
    """
    reference = signal_shot_psd / signal_over_reference + in_reference_psd
    return (ratio * signal_shot_psd + in_reference_psd) / reference + outside_psd / reference


def optical_shot_power_psd(power_w, angular_frequency_rad_s):
    """One-sided optical-power shot-noise PSD 2 hbar omega P [W^2/Hz] of coherent light."""
    return 2.0 * constants.HBAR * angular_frequency_rad_s * power_w


def optical_shot_rin(power_w, angular_frequency_rad_s):
    """One-sided coherent-light shot RIN 2 hbar omega / P [1/Hz]."""
    return 2.0 * constants.HBAR * angular_frequency_rad_s / power_w


def photodiode_responsivity_a_per_w(quantum_efficiency, wavelength_m):
    """Ideal photodiode responsivity eta*e*lambda/(h*c) [A/W]."""
    eta = float(quantum_efficiency)
    if not np.isfinite(eta) or not 0.0 <= eta <= 1.0:
        raise ValueError("quantum_efficiency must be between 0 and 1")
    wavelength = _require_finite_positive("wavelength_m", wavelength_m)
    return eta * constants.ELEMENTARY_CHARGE * wavelength / (
        constants.PLANCK * constants.C_LIGHT)


def photodiode_quantum_efficiency(responsivity_a_per_w, wavelength_m):
    """Quantum efficiency implied by a responsivity [A/W] and wavelength [m]."""
    return float(responsivity_a_per_w) / photodiode_responsivity_a_per_w(1.0, wavelength_m)


@dataclass(frozen=True)
class PhotodiodeChannel:
    """One photodiode arm represented by measured optical/detector quantities."""

    optical_power_w: float
    responsivity_a_per_w: float
    dark_current_a: float = 0.0

    def __post_init__(self):
        _require_finite_nonnegative("optical_power_w", self.optical_power_w)
        _require_finite_nonnegative(
            "responsivity_a_per_w", self.responsivity_a_per_w)
        _require_finite_nonnegative("dark_current_a", self.dark_current_a)

    @classmethod
    def from_quantum_efficiency(cls, optical_power_w, quantum_efficiency,
                                wavelength_m, *, dark_current_a=0.0):
        return cls(
            optical_power_w=optical_power_w,
            responsivity_a_per_w=photodiode_responsivity_a_per_w(
                quantum_efficiency, wavelength_m),
            dark_current_a=dark_current_a)

    @property
    def photocurrent_a(self):
        return float(self.optical_power_w) * float(self.responsivity_a_per_w)


@dataclass(frozen=True)
class BalancedDetector:
    """Signal-minus-weighted-reference detector configuration.

    ``electronic_noise_current_asd_a_per_sqrt_hz`` is the input-referred noise of
    the *difference output*.  ``relative_intensity_noise_per_sqrt_hz`` is a
    one-sided fractional optical-power ASD common to the two arms, and
    ``rin_correlation`` is their correlation coefficient (-1 to 1).  Dark-current
    shot noise is included, while dark current does not contribute RIN.
    """

    signal: PhotodiodeChannel
    reference: PhotodiodeChannel | None = None
    reference_weight: float = 1.0
    electronic_noise_current_asd_a_per_sqrt_hz: float = 0.0
    relative_intensity_noise_per_sqrt_hz: float = 0.0
    rin_correlation: float = 1.0

    def __post_init__(self):
        weight = float(self.reference_weight)
        if not np.isfinite(weight):
            raise ValueError("reference_weight must be finite")
        _require_finite_nonnegative(
            "electronic_noise_current_asd_a_per_sqrt_hz",
            self.electronic_noise_current_asd_a_per_sqrt_hz)
        _require_finite_nonnegative(
            "relative_intensity_noise_per_sqrt_hz",
            self.relative_intensity_noise_per_sqrt_hz)
        corr = float(self.rin_correlation)
        if not np.isfinite(corr) or not -1.0 <= corr <= 1.0:
            raise ValueError("rin_correlation must lie between -1 and 1")


@dataclass(frozen=True)
class DetectorNoiseBudget:
    """One-sided current-noise ASD budget for a balanced detector."""

    signal_photocurrent_a: float
    reference_photocurrent_a: float
    shot_noise_current_asd_a_per_sqrt_hz: float
    rin_noise_current_asd_a_per_sqrt_hz: float
    electronic_noise_current_asd_a_per_sqrt_hz: float
    technical_noise_current_asd_a_per_sqrt_hz: float
    total_noise_current_asd_a_per_sqrt_hz: float


def balanced_current_noise_asd(i_sig, i_ref, weight, rin, corr, electronic_asd,
                               dark_sig=0.0, dark_ref=0.0):
    """One-sided shot, RIN, technical and total current ASDs, elementwise."""
    # One-sided Schottky current-noise PSD S_i = 2 e I for independent arms.
    shot_variance_density = shot_noise_current_psd(
        i_sig + dark_sig + weight * weight * (i_ref + dark_ref))
    shot_asd = np.sqrt(np.maximum(shot_variance_density, 0.0))

    rin_variance_density = rin * rin * (
        i_sig * i_sig + weight * weight * i_ref * i_ref
        - 2.0 * weight * corr * i_sig * i_ref)
    rin_asd = np.sqrt(np.maximum(rin_variance_density, 0.0))
    technical_asd = np.hypot(rin_asd, electronic_asd)
    total_asd = np.hypot(shot_asd, technical_asd)
    return shot_asd, rin_asd, technical_asd, total_asd


def balanced_detector_noise(detector):
    """Calculate PSN, technical, and total one-sided current-noise ASDs."""
    if not isinstance(detector, BalancedDetector):
        raise TypeError("detector must be a BalancedDetector")
    sig = detector.signal
    ref = detector.reference
    i_sig = sig.photocurrent_a
    i_ref = 0.0 if ref is None else ref.photocurrent_a
    dark_sig = float(sig.dark_current_a)
    dark_ref = 0.0 if ref is None else float(ref.dark_current_a)
    weight = float(detector.reference_weight)

    electronic_asd = float(detector.electronic_noise_current_asd_a_per_sqrt_hz)
    shot_asd, rin_asd, technical_asd, total_asd = balanced_current_noise_asd(
        i_sig, i_ref, weight, float(detector.relative_intensity_noise_per_sqrt_hz),
        float(detector.rin_correlation), electronic_asd, dark_sig, dark_ref)
    return DetectorNoiseBudget(
        signal_photocurrent_a=i_sig,
        reference_photocurrent_a=i_ref,
        shot_noise_current_asd_a_per_sqrt_hz=shot_asd,
        rin_noise_current_asd_a_per_sqrt_hz=rin_asd,
        electronic_noise_current_asd_a_per_sqrt_hz=electronic_asd,
        technical_noise_current_asd_a_per_sqrt_hz=technical_asd,
        total_noise_current_asd_a_per_sqrt_hz=total_asd,
    )


def asd_to_rms(asd_per_sqrt_hz, equivalent_noise_bandwidth_hz):
    """Convert a white-noise ASD to RMS noise over an ENBW."""
    asd = np.asarray(asd_per_sqrt_hz, dtype=float)
    if np.any(~np.isfinite(asd)) or np.any(asd < 0.0):
        raise ValueError("asd_per_sqrt_hz must be finite and non-negative")
    enbw = _require_finite_nonnegative(
        "equivalent_noise_bandwidth_hz", equivalent_noise_bandwidth_hz)
    out = asd * np.sqrt(enbw)
    return float(out) if out.ndim == 0 else out
