"""Bright-carrier linearized direct detection with explicit shot-noise units.

Uses four sidebands at positive RF and a separate coherent carrier solution.
Does not include quadratic fluctuation photocurrent, dark photons or RF-window
convolution. Coherent carrier flux approximates the mean detected photon flux.
"""

from dataclasses import dataclass

import numpy as np

from ..constants import ELEMENTARY_CHARGE
from ..detection import (
    amplifier_noise_psd, delayed_arm_response, excess_covariance, intensity_difference_weights, squeezing_ratio)
from .channels import GaussianChannel, canonical_commutator, covariance_uncertainty_minimum
from .contracts import AnalysisFrequencyAxis, GeneratorFrequencyAxis, readonly_array
from .sidebands import SIDEBAND_MODES, companion_transfer, sideband_channels
from .traveling import NambuTransfer, constant_segment


def _sideband_field_matrix():
    """``(a_p(W), a_c(W), a_p^dagger(-W), a_c^dagger(-W))`` from the ``SIDEBAND_MODES`` quadratures."""
    matrix = np.zeros((4, 8), complex)
    for row, (mode, sign) in enumerate(((0, 1), (3, 1), (2, -1), (1, -1))):
        matrix[row, 2*mode:2*mode+2] = np.array([1, sign*1j])/np.sqrt(2)
    return matrix


_SIDEBAND_FIELD = _sideband_field_matrix()


def coherent_carrier_output(main, analysis_axis, input_amplitudes_sqrt_flux):
    """Propagate DC carrier amplitudes [alpha_probe,alpha_conjugate], in s^-1/2.

    Select actual RF=0, never the first spectrum sample or generator-frame DC.
    Spontaneous mean photons are not included in this bright-carrier mean.
    """
    if not isinstance(main, NambuTransfer) or not isinstance(analysis_axis, AnalysisFrequencyAxis):
        raise TypeError("Nambu transfer and laboratory RF axis required")
    rf = analysis_axis.omega_rad_s
    if len(main.transfer) != len(rf) or main.mode_labels != ("probe", "conjugate") or not np.array_equal(main.signs, [1, -1]):
        raise ValueError("matching main probe/conjugate transfer required")
    offset = main.frequency_axis.omega_rad_s-rf
    if np.max(np.abs(offset-offset[0])) > 64*np.finfo(float).eps*max(1., abs(offset[0])):
        raise ValueError("RF axis does not match the main generator frame")
    zero = np.flatnonzero(rf == 0)
    if zero.size != 1 or not main.audit()["passed"]:
        raise ValueError("valid transfer with an explicit RF=0 carrier sample required")
    alpha = readonly_array(input_amplitudes_sqrt_flux)
    if alpha.shape != (2,):
        raise ValueError("two finite coherent input flux amplitudes required")
    b = main.transfer[int(zero[0])]@np.array([alpha[0], alpha[1].conjugate()])
    return readonly_array([b[0], b[1].conjugate()])


@dataclass(frozen=True)
class DetectorResponse:
    analysis_axis: AnalysisFrequencyAxis
    transmissions: np.ndarray              # optical power transmission times QE, two arms
    current_response: np.ndarray           # shape (frequency,2), calibrated A/A, complex
    balance: float                         # i_probe - balance*i_conjugate; declared, never optimized
    electronics_difference_psd_A2_Hz: np.ndarray # positive-frequency one-sided, after weighting
    source: str

    def __post_init__(self):
        if not isinstance(self.analysis_axis, AnalysisFrequencyAxis) or np.any(self.analysis_axis.omega_rad_s <= 0):
            raise ValueError("strictly positive laboratory RF axis required")
        eta = readonly_array(self.transmissions, real=True)
        h = readonly_array(self.current_response)
        electronics = readonly_array(self.electronics_difference_psd_A2_Hz, real=True)
        nf = len(self.analysis_axis.omega_rad_s)
        if eta.shape != (2,) or np.any((eta < 0) | (eta > 1)):
            raise ValueError("two intensity transmissions/QEs in [0,1] required")
        if h.shape != (nf, 2) or electronics.shape != (nf,) or np.any(electronics < 0):
            raise ValueError("frequency-resolved response and nonnegative electronics PSD required")
        g = float(self.balance)
        if not np.isfinite(g) or g < 0 or not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("finite nonnegative balance and detector provenance required")
        for name, value in (("transmissions", eta), ("current_response", h),
                             ("electronics_difference_psd_A2_Hz", electronics), ("balance", g)):
            object.__setattr__(self, name, value)

    @classmethod
    def from_model(cls, rf_hz, transmissions, *, source, balance=1.0, delays_s=(0.0, 0.0),
                   gains=(1.0, 1.0), white_noise_A2_Hz=0.0, quadratic_noise_A2_Hz3=0.0):
        """Arm delays and ``A+B f^2`` electronics as declared numbers.

        The PSD is that of the subtracted output, referred to the same current
        as ``gains``. The defaults are the flat, noiseless detector.
        """
        axis = AnalysisFrequencyAxis.from_hz(rf_hz)
        return cls(axis, transmissions, delayed_arm_response(axis.frequency_hz, delays_s, gains), balance,
                   amplifier_noise_psd(axis.frequency_hz, white_noise_A2_Hz, quadratic_noise_A2_Hz3), source)


@dataclass(frozen=True)
class IntensityDifferenceSpectrum:
    analysis_axis: AnalysisFrequencyAxis
    quantum_psd_A2_Hz: np.ndarray           # one-sided, positive f
    sql_psd_A2_Hz: np.ndarray               # same currents, balance and electronic response
    electronics_psd_A2_Hz: np.ndarray       # explicitly supplied independent contribution
    quantum_ratio: np.ndarray
    total_ratio: np.ndarray
    detected_carrier_flux_s_inverse: np.ndarray
    minimum_covariance_uncertainty_eigenvalue: float
    maximum_readout_commutator_absolute: float
    source: str

    def __post_init__(self):
        for name in ("quantum_psd_A2_Hz", "sql_psd_A2_Hz", "electronics_psd_A2_Hz",
                     "quantum_ratio", "total_ratio", "detected_carrier_flux_s_inverse"):
            object.__setattr__(self, name, readonly_array(getattr(self, name), real=True))

    @property
    def quantum_db(self):
        return 10*np.log10(self.quantum_ratio)

    @property
    def total_db(self):
        return 10*np.log10(self.total_ratio)

    def detection_record(self):
        """Detected quantities per positive RF, all at the detector plane.

        ``electronics_clearance_db`` is the SQL over the supplied electronics
        PSD (infinite without electronics). Nothing is subtracted or fitted.
        """
        electronics = self.electronics_psd_A2_Hz
        clearance = np.full(electronics.shape, np.inf)
        np.divide(self.sql_psd_A2_Hz, electronics, out=clearance, where=electronics > 0)
        return {
            "rf_hz": self.analysis_axis.frequency_hz.tolist(),
            "quantum_psd_A2_Hz": self.quantum_psd_A2_Hz.tolist(),
            "sql_psd_A2_Hz": self.sql_psd_A2_Hz.tolist(),
            "electronics_psd_A2_Hz": electronics.tolist(),
            "quantum_ratio": self.quantum_ratio.tolist(),
            "total_ratio": self.total_ratio.tolist(),
            "quantum_db": self.quantum_db.tolist(),
            "total_db": self.total_db.tolist(),
            "electronics_clearance_db": (10*np.log10(clearance)).tolist(),
            "detected_carrier_flux_s_inverse": self.detected_carrier_flux_s_inverse.tolist(),
            "minimum_covariance_uncertainty_eigenvalue": self.minimum_covariance_uncertainty_eigenvalue,
            "maximum_readout_commutator_absolute": self.maximum_readout_commutator_absolute,
            "plane": "detector: after transmission x QE per arm, current response and balance",
            "psd_convention": "one-sided at positive RF, A^2/Hz",
            "source": self.source,
        }


def intensity_difference_spectrum(sideband_covariances, output_carrier_amplitudes_sqrt_flux,
                                  detector, *, mode_labels, analysis_axis):
    """Linearized positive-RF current PSD and SQL, one-sided A^2/Hz.

    Mode order is (probe:+,conjugate:-,probe:-,conjugate:+), with (x,p) for each.
    Vacuum fluctuations enter both optical losses and quantum efficiency through
    a loss channel; coherent means get sqrt(eta) once. Electronic gain affects
    the optical PSD and SQL identically. Additive electronics is not subtracted.
    """
    if not isinstance(detector, DetectorResponse) or tuple(mode_labels) != SIDEBAND_MODES:
        raise ValueError("explicit detector response and ordered four-sideband labels required")
    if not isinstance(analysis_axis, AnalysisFrequencyAxis) or not np.array_equal(
            analysis_axis.omega_rad_s, detector.analysis_axis.omega_rad_s):
        raise ValueError("covariance and detector RF axes must match exactly")
    v = readonly_array(sideband_covariances, real=True)
    nf = len(detector.analysis_axis.omega_rad_s)
    if v.shape != (nf, 8, 8):
        raise ValueError("one real four-mode covariance per detector RF sample required")
    beta = readonly_array(output_carrier_amplitudes_sqrt_flux)
    if beta.shape != (2,):
        raise ValueError("two finite output carrier amplitudes required")
    eta = detector.transmissions
    detected_beta = np.sqrt(eta)*beta
    flux = np.abs(detected_beta)**2
    sql_two_sided = ELEMENTARY_CHARGE**2*(
        np.abs(detector.current_response[:, 0])**2*flux[0]
        +detector.balance**2*np.abs(detector.current_response[:, 1])**2*flux[1])
    if np.any(sql_two_sided <= 0) or not np.isfinite(sql_two_sided).all():
        raise ValueError("nonzero finite bright-carrier SQL required at every RF point")
    loss = GaussianChannel.vacuum_attenuator(SIDEBAND_MODES, eta[[0, 1, 0, 1]], source=detector.source)
    j = canonical_commutator(4)
    uncertainty, commutators = [], []
    for covariance, (hp, hc) in zip(v, detector.current_response):
        detected = loss.apply_covariance(covariance)
        uncertainty.append(covariance_uncertainty_minimum(detected))
        bp, bc = detected_beta
        # y(+Omega)=hp(bp* ap+ + bp ap-†)-g hc(bc* ac+ + bc ac-†).
        coefficients = np.array([hp*bp.conjugate(), -detector.balance*hc*bc,
                                 hp*bp, -detector.balance*hc*bc.conjugate()])
        row = np.empty(8, complex)
        row[::2] = coefficients/np.sqrt(2)
        row[1::2] = 1j*np.array([1, -1, -1, 1])*coefficients/np.sqrt(2)
        row *= ELEMENTARY_CHARGE
        commutator = float(abs(row@(1j*j)@row.conj()))
        if commutator > 1e-10*np.linalg.norm(row)**2:
            raise ValueError("four-sideband photocurrent quadratures do not commute")
        commutators.append(commutator)
    sql = 2*sql_two_sided  # S_two_sided_Hz(f)=S_omega(2*pi*f); positive one-sided doubles it.
    # The one readout law. Loss enters through u = eta w; no second vacuum port.
    field = _SIDEBAND_FIELD@v@_SIDEBAND_FIELD.conj().T
    ratio = squeezing_ratio(
        excess_covariance(field),
        intensity_difference_weights(beta, detector.current_response, detector.balance), np.tile(eta, 2))
    if np.any(ratio <= 0):
        raise ValueError("nonpositive photocurrent PSD; no clipping applied")
    return IntensityDifferenceSpectrum(
        detector.analysis_axis, ratio*sql, sql, detector.electronics_difference_psd_A2_Hz,
        ratio, ratio+detector.electronics_difference_psd_A2_Hz/sql,
        flux, float(min(uncertainty)), float(max(commutators)), detector.source)


def _paired_vacuum_spectrum(transfer, mode_labels, carriers, detector, *, keep_channels=False):
    """Bright two-band readout of a full Nambu transfer sampled at laboratory RF."""
    from .periodic_field import _paired_frequency_channels

    axis = transfer.frequency_axis.omega_rad_s

    def index(w):
        i = axis.searchsorted(w)
        if i < len(axis) and axis[i] == w:
            return i
        # Preserve the exact-sample lookup failure, including for a missing mirror.
        return np.flatnonzero(axis == w)[0]

    pairs = ((index(w), index(-w)) for w in detector.analysis_axis.omega_rad_s)
    vacuum = np.eye(8)/2
    covariances, channels = [], []
    minimum_cp = np.inf
    for channel, cp in _paired_frequency_channels(transfer, mode_labels, pairs):
        if not covariances:
            slots = [channel.output_modes.index(label) for label in SIDEBAND_MODES]
            order = [j for i in slots for j in (2*i, 2*i+1)]
        value = channel.apply_covariance(vacuum)
        covariances.append(value[order][:, order])
        minimum_cp = min(minimum_cp, cp)
        if keep_channels:
            channels.append(channel)
    spectrum = intensity_difference_spectrum(
        covariances, carriers, detector, mode_labels=SIDEBAND_MODES, analysis_axis=detector.analysis_axis)
    return spectrum, covariances, tuple(channels), minimum_cp


STATIC_SIDEBAND_FRAME = "static transfer sampled unchanged at +/-RF (narrowband limit)"
# Accepted labels of the same (a, b^dagger) coordinates; the pair is relabelled
# to the sideband convention ("probe", "conjugate").
STATIC_MODE_LABELS = (("probe", "conjugate"), ("probe a", "conjugate b^dagger"))


def static_sideband_pair(static, rf_hz):
    """Main/companion transfers that repeat one static flux transfer at +/-RF and DC.

    ``static`` is a one-frequency probe/conjugate :class:`NambuTransfer` in
    ``(a, b^dagger)`` coordinates, e.g. an ordered passive channel. The same
    transfer and orderings are used at every RF sample: this declares a
    bandwidth much wider than the analysis RF; it is not an RF-dispersion model.
    Returns ``(main, companion, axis)`` with the full signed axis including 0.
    """
    if not isinstance(static, NambuTransfer) or static.mode_labels not in STATIC_MODE_LABELS \
            or not np.array_equal(static.signs, [1, -1]):
        raise ValueError("probe/conjugate (a, b^dagger) static transfer required")
    if len(static.transfer) != 1 or not static.audit()["passed"]:
        raise ValueError("one valid static transfer sample required")
    rf = readonly_array(rf_hz, real=True)
    if rf.ndim != 1 or not rf.size or np.any(rf <= 0) or np.any(np.diff(rf) <= 0):
        raise ValueError("strictly increasing positive RF frequencies required")
    omega = 2*np.pi*np.concatenate([-rf[::-1], [0.0], rf])
    n = len(omega)
    t, greater, lesser = (np.repeat(np.asarray(m)[:1], n, axis=0) for m in (
        static.transfer, static.noise_greater, static.noise_lesser))
    labels = ("probe", "conjugate")
    main = NambuTransfer(GeneratorFrequencyAxis(omega, STATIC_SIDEBAND_FRAME), static.signs,
                         labels, t, greater, lesser)
    companion = NambuTransfer(GeneratorFrequencyAxis(omega, STATIC_SIDEBAND_FRAME), -static.signs,
                              labels, t.conj(), lesser.conj(), greater.conj())
    return main, companion, AnalysisFrequencyAxis(omega)


def bright_seed_input_covariance(seed_amplitude_sqrt_flux, seed_fano=1.0):
    """Four-sideband input covariance of a bright seed with classical amplitude noise.

    Vacuum ``I/2`` on every sideband, plus excess along the seed amplitude
    (intensity) direction so that the input intensity PSD is ``seed_fano`` times
    its shot noise. The conjugate input is vacuum. The excess follows the carrier
    phase, so a common phase of the seed changes nothing detected.
    """
    alpha = complex(seed_amplitude_sqrt_flux)
    fano = float(seed_fano)
    if not np.isfinite(fano) or fano < 1:
        raise ValueError("seed Fano factor >= 1 required (sub-shot seeds are not modelled)")
    v = np.eye(8)/2
    if fano == 1 or alpha == 0:
        return readonly_array(v, real=True)
    phi = np.angle(alpha)
    c, s = np.cos(phi), np.sin(phi)
    # Real modulation eps(t): a(+W) ~ e^{i phi} eps, a(-W) ~ e^{i phi} eps*.
    # Modes probe:+ -> (0,1), probe:- -> (4,5).
    real_part, imag_part = np.zeros(8), np.zeros(8)
    real_part[[0, 1, 4, 5]] = c, s, c, s
    imag_part[[0, 1, 4, 5]] = -s, c, s, -c
    excess = np.outer(real_part, real_part)+np.outer(imag_part, imag_part)
    row = np.zeros(8, complex)
    row[[0, 4]] = alpha.conjugate()/np.sqrt(2), alpha/np.sqrt(2)
    row[[1, 5]] = 1j*alpha.conjugate()/np.sqrt(2), -1j*alpha/np.sqrt(2)
    scale = (fano-1)*(row@v@row.conj()).real/(row@excess@row.conj()).real
    return readonly_array(v+scale*excess, real=True)


def bright_seed_intensity_difference(static, seed_amplitude_sqrt_flux, detector, *,
                                     seed_fano=1.0):
    """Detected intensity-difference PSD of a bright seed through a static channel.

    The seed enters the probe, the conjugate input is vacuum. Carriers come from
    the RF=0 sample of the same transfer; sidebands from the declared static
    repetition (:func:`static_sideband_pair`). Detector loss is applied once,
    in :func:`intensity_difference_spectrum`. Losses already inside ``static``
    are not applied again.
    """
    if not isinstance(detector, DetectorResponse):
        raise TypeError("explicit detector response required")
    main, companion, axis = static_sideband_pair(static, detector.analysis_axis.frequency_hz)
    return _detect_bright_seed(main, companion, axis, seed_amplitude_sqrt_flux, detector, seed_fano)[:2]


def _detect_bright_seed(main, companion, axis, seed_amplitude_sqrt_flux, detector, seed_fano):
    """Seed on the probe, vacuum on the conjugate, then the intensity-difference PSD."""
    carriers = coherent_carrier_output(main, axis, [complex(seed_amplitude_sqrt_flux), 0j])
    channels = sideband_channels(main, companion, axis)
    v_in = bright_seed_input_covariance(seed_amplitude_sqrt_flux, seed_fano)
    outputs = [channel.apply_covariance(v_in) for channel in channels.channels]
    return intensity_difference_spectrum(outputs, carriers, detector, mode_labels=SIDEBAND_MODES,
                                         analysis_axis=channels.analysis_axis), carriers, channels


def bright_seed_cell(local, analysis_axis, length_m, seed_amplitude_sqrt_flux, detector, *, seed_fano=1.0):
    """Uniform cell with a two-coordinate microscopic generator, seeded on the probe.

    ``local`` is sampled on the signed ``analysis_axis`` (RF, zero and the
    reflected RF). Dispersion with RF is therefore kept, unlike the static
    repetition of :func:`bright_seed_intensity_difference`.
    """
    if not isinstance(detector, DetectorResponse):
        raise TypeError("explicit detector response required")
    seed = complex(seed_amplitude_sqrt_flux)
    if not np.isfinite(seed) or seed == 0:
        raise ValueError("a finite nonzero seed amplitude is required for a bright carrier")
    main = constant_segment(local, length_m)
    spectrum, carriers, channels = _detect_bright_seed(
        main, companion_transfer(main, analysis_axis), analysis_axis, seed, detector, seed_fano)
    return {"transfer": main, "spectrum": spectrum, "output_carriers_sqrt_flux": carriers,
            "probe_photon_gain": float(abs(carriers[0])**2/abs(seed)**2),
            "conjugate_photon_gain": float(abs(carriers[1])**2/abs(seed)**2),
            "minimum_channel_cp_eigenvalue": min(ch.audit().minimum_cp_eigenvalue for ch in channels.channels)}
