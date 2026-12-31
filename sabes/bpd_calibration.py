"""What bench traces of a balanced detector fix, and what they leave mixed.

Each function takes one kind of trace and returns the parameters it determines with their
standard uncertainties. `calibrate` puts them together as the tables that the measured
route of `sabes.balanced_detector` reads. All spectra are one-sided voltage densities at
the RF output into a high impedance [V^2/Hz], on one common rising frequency axis. The
DC current of an arm comes from its Monitor output.

    dark                 |Z|^2 (A + B f^2)         Z apart from A and B: open
    one arm, power steps |Z h_j|^2 and the dark noise; R_j with a power meter
    light on both arms   check of the 50:50 reference
    modulation           common-mode rejection, |phase of h_c/h_p|; its sign: open
    known path delay     the sign as well; delay apart from RC: open
    arms exchanged       optical transmission ratio apart from detector ratio
    twin beams, power steps  squeezing ratio apart from the power-independent floor

Nothing is extrapolated: the tables end where the traces end.
"""
from dataclasses import dataclass, field

import numpy as np

from gabes import constants, decibel, fit_covariance, detection as photodetection
from gabes import spectrum_analyzer as sa

from .balanced_detector import MeasuredDetector, SpectrumTable

#: Fewer steps cannot separate shot noise, laser noise and the dark level with a check left.
MIN_POWER_STEPS = 4


def _axis(frequency_hz):
    axis = np.asarray(frequency_hz, dtype=float)
    if axis.ndim != 1 or len(axis) < 2 or np.any(np.diff(axis) <= 0.0) or not np.isfinite(axis).all():
        raise ValueError("two or more finite frequencies in rising order required")
    return axis


def _spectra(name, values, shape):
    array = np.asarray(values, dtype=float)
    if array.shape != shape or not np.isfinite(array).all() or np.any(array < 0.0):
        raise ValueError(f"{name} must be finite, non-negative and of shape {shape}")
    return array


@dataclass(frozen=True)
class ArmSweep:
    """One arm, the other blocked: per frequency ``S_V = dark + 2 e I |Z h|^2 (1 + ...)``.

    ``transfer_v2_per_a2`` is ``|Z h_j|^2`` from the part linear in the current.
    ``laser_rin_per_hz`` is the relative intensity noise from the quadratic part.
    ``dark_v2_per_hz`` is the intercept, to compare with the blocked trace.
    """
    frequency_hz: np.ndarray
    transfer_v2_per_a2: np.ndarray
    transfer_sigma: np.ndarray
    dark_v2_per_hz: np.ndarray
    dark_sigma: np.ndarray
    laser_rin_per_hz: np.ndarray
    responsivity_a_per_w: float | None
    responsivity_sigma: float | None


def _power_fit(current_a, spectra, relative_sigma):
    """``(scale, coefficients, sigmas)`` of ``c0 + c1 x + c2 x^2`` per frequency, ``x = I/scale``."""
    if len(np.unique(current_a)) < MIN_POWER_STEPS or not (
            np.isfinite(current_a).all() and np.all(current_a > 0.0)):
        raise ValueError(f"{MIN_POWER_STEPS} or more different powers with light required")
    scale = current_a.max()
    design = np.vander(current_a / scale, 3, increasing=True)
    if relative_sigma is None:
        weights = np.ones_like(spectra)
    else:
        if not relative_sigma > 0.0:
            raise ValueError("relative_sigma must be positive")
        weights = 1.0 / (relative_sigma * spectra)
    fit, sigma = np.empty((3, spectra.shape[1])), np.empty((3, spectra.shape[1]))
    for k in range(spectra.shape[1]):
        fit[:, k], spread = fit_covariance.qr_solution(
            design * weights[:, k, None], weights[:, k] * spectra[:, k])
        variance = 1.0
        if relative_sigma is None:
            residual = spectra[:, k] - design @ fit[:, k]
            variance = residual @ residual / (len(current_a) - 3)
        sigma[:, k] = np.sqrt(variance * spread)
    return scale, fit, sigma


def arm_sweep(frequency_hz, monitor_v, spectra_v2_per_hz, *, powers_w=None, relative_sigma=None,
              monitor_gain_v_per_a=sa.PDB450A_MONITOR_GAIN_V_PER_A):
    """Fit a power sweep of one arm with coherent light.

    ``spectra_v2_per_hz`` has one row per power. ``relative_sigma`` is the relative
    uncertainty of one spectral point, ``1/sqrt(averages)``. Without it the scatter of the
    points about the fit is used. ``powers_w``, read at the diode window, adds R_j.
    """
    axis = _axis(frequency_hz)
    current = np.atleast_1d(np.asarray(monitor_v, dtype=float)) / float(monitor_gain_v_per_a)
    spectra = _spectra("spectra", spectra_v2_per_hz, (len(current), len(axis)))
    scale, fit, sigma = _power_fit(current, spectra, relative_sigma)
    per_shot = float(photodetection.shot_noise_current_psd(scale))
    transfer = fit[1] / per_shot
    if np.any(transfer <= 0.0):
        raise ValueError("the noise does not rise with the light; no transfer can be fitted")
    responsivity = responsivity_sigma = None
    if powers_w is not None:
        power = np.asarray(powers_w, dtype=float)
        if power.shape != current.shape or not np.all(power > 0.0):
            raise ValueError("one positive power per step required")
        responsivity = float(power @ current / (power @ power))
        residual = current - responsivity * power
        responsivity_sigma = float(np.sqrt(residual @ residual / (len(power) - 1) / (power @ power)))
    return ArmSweep(axis, transfer, sigma[1] / per_shot, fit[0], sigma[0],
                    fit[2] / scale ** 2 / transfer, responsivity, responsivity_sigma)


def twin_sweep(frequency_hz, total_current_a, spectra_v2_per_hz, probe, conjugate, *,
               relative_sigma=None):
    """``(ratio, sigma, floor)`` of twin beams whose power is swept at a fixed gain.

    The ratio is the slope against the total current over that of coherent light split
    50:50, from the two ArmSweep results. The floor does not change with the light: it holds
    the electronics and the scattered pump, which only a dark trace tells apart.
    """
    axis = _axis(frequency_hz)
    current = np.atleast_1d(np.asarray(total_current_a, dtype=float))
    spectra = _spectra("spectra", spectra_v2_per_hz, (len(current), len(axis)))
    scale, fit, sigma = _power_fit(current, spectra, relative_sigma)
    reference = photodetection.shot_noise_current_psd(
        scale * 0.5 * (probe.transfer_v2_per_a2 + conjugate.transfer_v2_per_a2))
    return fit[1] / reference, sigma[1] / reference, fit[0]


@dataclass(frozen=True)
class Modulation:
    """Common intensity modulation. ``rejection`` is an amplitude ratio, the probe arm over both."""
    frequency_hz: np.ndarray
    rejection: np.ndarray
    phase_magnitude_rad: np.ndarray
    magnitude_ratio: np.ndarray             # |h_c I_c| over |h_p I_p|


def common_mode(frequency_hz, probe_only_v2, conjugate_only_v2, both_v2):
    """Tone power at the output with one arm blocked, the other blocked, and none.

    The laser power is the same in the three traces. The three numbers form a triangle, so
    the angle between the arms follows without its sign.
    """
    axis = _axis(frequency_hz)
    p, c, both = (np.sqrt(_spectra(name, values, axis.shape)) for name, values in (
        ("probe_only_v2", probe_only_v2), ("conjugate_only_v2", conjugate_only_v2),
        ("both_v2", both_v2)))
    if np.any(p <= 0.0) or np.any(c <= 0.0):
        raise ValueError("a tone on each arm is required")
    sine = (both - np.abs(p - c)) * (both + np.abs(p - c)) / (4.0 * p * c)
    if np.any(sine > 1.0 + 1e-9):
        raise ValueError("the balanced tone is larger than the sum of the two arms")
    with np.errstate(divide="ignore"):
        rejection = p / both
    # Noise can push a matched pair slightly below zero; the angle is then zero.
    return Modulation(axis, rejection, 2.0 * np.arcsin(np.sqrt(np.clip(sine, 0.0, 1.0))), c / p)


def signed_phase(frequency_hz, phase_magnitude_rad, delayed_magnitude_rad, extra_path_m):
    """Phase of the conjugate arm against the probe arm, with its sign.

    A second modulation trace is taken with a known optical path added to the conjugate
    arm. It turns the phase by ``theta = 2 pi f L/c``, so with ``phi`` the first phase,
    ``phi = (|phi + theta|^2 - |phi|^2 - theta^2)/(2 theta)``.
    """
    axis = _axis(frequency_hz)
    theta = 2.0 * np.pi * axis * float(extra_path_m) / constants.C_LIGHT
    if np.any(theta == 0.0):
        raise ValueError("a non-zero path and non-zero frequencies are required")
    first, second = np.asarray(phase_magnitude_rad, float), np.asarray(delayed_magnitude_rad, float)
    sign = np.sign((second ** 2 - first ** 2 - theta ** 2) / theta)
    return np.where(sign == 0.0, 1.0, sign) * first


def exchanged_arms(direct, exchanged):
    """``(detector ratio, optical ratio)``, each conjugate over probe.

    ``direct`` holds the reading of the probe and the conjugate diode, ``exchanged`` the
    readings of the same two diodes after the beams changed places. The optical ratio is
    that of the beams, the detector ratio that of the diodes with their channel.
    """
    readings = np.array([direct, exchanged], dtype=float)
    if readings.shape != (2, 2) or not (np.isfinite(readings).all() and np.all(readings > 0.0)):
        raise ValueError("four finite positive readings required")
    a, b = readings[:, 1] / readings[:, 0]
    return float(np.sqrt(a * b)), float(np.sqrt(a / b))


def noise_coefficients(frequency_hz, dark_v2_per_hz, transfer_v2_per_a2):
    """``(A, B)`` of ``A + B f^2`` from a dark trace, once the transfer is known."""
    axis = _axis(frequency_hz)
    dark = _spectra("dark_v2_per_hz", dark_v2_per_hz, axis.shape)
    transfer = _spectra("transfer_v2_per_a2", transfer_v2_per_a2, axis.shape)
    psd, top = dark / transfer, axis[-1] ** 2
    design = np.stack([np.ones_like(axis), axis ** 2 / top], axis=1) / psd[:, None]
    white, quadratic = np.linalg.lstsq(design, np.ones_like(axis), rcond=None)[0]
    return float(white), float(quadratic / top)


@dataclass(frozen=True)
class Calibrated:
    """Tables for the measured route, with what the given traces fix and leave open."""
    detector: MeasuredDetector
    probe: ArmSweep | None = None
    conjugate: ArmSweep | None = None
    modulation: Modulation | None = None
    reference_check: np.ndarray | None = None    # balanced trace over its prediction
    fixed: tuple = field(default_factory=tuple)
    open: tuple = field(default_factory=tuple)


def calibrate(frequency_hz, gain_v_per_a, source, *, dark_v2_per_hz=None, probe=None, conjugate=None,
              balanced=None, modulation=None, delayed=None, extra_path_m=None):
    """Tables from the traces that exist.

    ``probe`` and ``conjugate`` are ArmSweep results. ``balanced`` is ``(probe current,
    conjugate current, spectrum)`` of coherent light on both arms. ``modulation`` and
    ``delayed`` are Modulation results without and with ``extra_path_m`` in the conjugate arm.
    """
    axis = _axis(frequency_hz)
    for item in (probe, conjugate, modulation, delayed):
        if item is not None and not np.array_equal(item.frequency_hz, axis):
            raise ValueError("all traces need the same frequency axis")
    table = lambda values: SpectrumTable(axis, values)  # noqa: E731
    fixed, still_open, tables, check = [], [], {}, None
    if dark_v2_per_hz is not None:
        dark = _spectra("dark_v2_per_hz", dark_v2_per_hz, axis.shape)
        tables["dark_v2_per_hz"] = table(dark)
        fixed.append("output dark noise")
    arms = probe is not None and conjugate is not None
    if arms:
        tables.update(probe_v2_per_a2=table(probe.transfer_v2_per_a2),
                      conjugate_v2_per_a2=table(conjugate.transfer_v2_per_a2))
        fixed.append("|Z h| of each arm")
        still_open.append("Z apart from the response common to both arms")
        if probe.responsivity_a_per_w is not None and conjugate.responsivity_a_per_w is not None:
            tables["responsivities_a_per_w"] = (
                probe.responsivity_a_per_w, conjugate.responsivity_a_per_w)
            fixed.append("responsivity of each arm")
        else:
            still_open.append("responsivity, which needs a power meter")
    elif dark_v2_per_hz is not None:
        still_open.append("Z apart from A and B")
    if balanced is not None:
        if not arms or dark_v2_per_hz is None:
            raise ValueError("the balanced trace is compared with the dark trace and both arms")
        i_p, i_c, spectrum = balanced
        expected = photodetection.shot_noise_current_psd(
            probe.transfer_v2_per_a2 * float(i_p) + conjugate.transfer_v2_per_a2 * float(i_c))
        check = (_spectra("balanced spectrum", spectrum, axis.shape) - dark) / expected
        fixed.append("50:50 reference")
    if modulation is not None:
        fixed.append("common-mode rejection")
        if delayed is None:
            fixed.append("size of the phase between the arms")
            still_open.append("sign of the phase between the arms")
        else:
            if extra_path_m is None:
                raise ValueError("the length of the added path is needed")
            tables["phase_rad"] = table(signed_phase(
                axis, modulation.phase_magnitude_rad, delayed.phase_magnitude_rad, extra_path_m))
            fixed.append("phase between the arms")
        still_open.append("path delay apart from the RC of a diode")
    if not fixed:
        raise ValueError("no trace was given")
    return Calibrated(MeasuredDetector(float(gain_v_per_a), source, **tables), probe, conjugate,
                      modulation, check, tuple(fixed), tuple(still_open))


def analyser_trace_v2_per_hz(level_dbm, rbw_hz, *, load_ohm=50.0, output_impedance_ohm=50.0):
    """Open-circuit voltage density at the RF output [V^2/Hz] behind an analyser trace.

    ``level_dbm`` is the power in one resolution bandwidth at the analyser input, its
    noise bandwidth taken as ``rbw_hz``. The divider into the load is the one of
    `gabes.spectrum_analyzer`. A trace holds the analyser's own floor as well.
    """
    level = np.asarray(level_dbm, dtype=float)
    rbw = float(rbw_hz)
    if not (np.isfinite(level).all() and np.isfinite(rbw) and rbw > 0.0):
        raise ValueError("finite levels and a positive resolution bandwidth required")
    per_v2, _ = sa.current_psd_to_loaded_power_psd(
        1.0, 1.0, load_ohm, gain_convention="open_circuit", output_impedance_ohm=output_impedance_ohm)
    return decibel.dbm_to_watt(level) / rbw / float(per_v2)


#: Elec. of Sim et al. (2025) Fig. 3(a), read off the published figure: (MHz, dBm, error dB).
#: PDB450A at 1e5 V/A into the 50 ohm analyser input, RBW 30 kHz, VBW 300 Hz. The trace
#: ends at 4 MHz; the last reading is the mean over 3.9-4.0 MHz.
#: Record: references/balanced_detectors/papers/sim_2025_scirep.json, fig3a_traces.
SIM_2025_FIG3A_ELEC = (
    (0.15, -89.7, 0.4), (0.2, -90.1, 0.4), (0.3, -90.3, 0.3), (0.5, -89.8, 0.3),
    (0.75, -88.6, 0.4), (1.0, -87.5, 0.4), (1.25, -86.1, 0.3), (1.5, -85.0, 0.3),
    (1.75, -84.1, 0.4), (2.0, -83.3, 0.5), (2.25, -82.6, 0.5), (2.5, -82.0, 0.5),
    (2.75, -81.4, 0.5), (3.0, -80.9, 0.5), (3.25, -81.1, 0.6), (3.5, -79.9, 0.5),
    (3.75, -80.0, 0.5), (3.95, -79.9, 0.5),
)
SIM_2025_RBW_HZ = 30e3
SIM_2025_GAIN_V_PER_A = 1e5


def sim_2025_dark():
    """The dark noise of Sim et al. (2025) Fig. 3(a) as a measured table.

    The Elec. trace holds the floor of the analyser: a bench view that uses this table
    adds no analyser floor of its own.
    """
    mhz, level, _ = (np.array(column) for column in zip(*SIM_2025_FIG3A_ELEC))
    return calibrate(
        mhz * 1e6, SIM_2025_GAIN_V_PER_A,
        "Sim et al. 2025 Fig. 3(a) Elec., read off the figure; holds the analyser floor",
        dark_v2_per_hz=analyser_trace_v2_per_hz(level, SIM_2025_RBW_HZ))
