"""Transmission scans of the etalons: one-stage fits and tests between stages.

A scan replaces assumptions by numbers: spacing, width, peak, floor and the
temperature rate of one stage, each with an uncertainty. Nothing here changes the
calibration. `ScanFit.proposal` returns records to look at, and a person decides.

What each measurement can and cannot say
  - One stage, whole scan: its five numbers. A floor above the ideal minimum is
    then a property of that stage, whatever its cause.
  - One stage, carrier against peak: the same question at one point. It needs no
    knowledge of the EOM drive, because both numbers are transmissions.
  - One stage never shows light returning between stages. That takes two stages and
    a change of the gap, the relative tilt or an isolator.
"""
from dataclasses import dataclass

import csv
import io
import math

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import chi2

from gabes import etalon, fit_covariance
from gabes._csv_numeric import decode_csv_text

from .calibration import Coefficient

RATE_WINDOW_HZ_PER_K = (-6.0e9, 0.5e9)
CHANGES = ("gap", "relative tilt", "isolator")


class ScanRefused(ValueError):
    """The data cannot support the fit that was asked for."""


@dataclass(frozen=True)
class Estimate:
    value: float
    sigma: float


@dataclass(frozen=True)
class StageScan:
    """One stage, transmission against optical frequency at one temperature.

    ``frequency_hz`` may count from any fixed optical reference. ``sigma`` is the
    noise per point; without it the noise is taken from neighbouring points.
    """
    frequency_hz: np.ndarray
    transmission: np.ndarray
    temperature_c: float
    sigma: np.ndarray | float | None = None


@dataclass(frozen=True)
class ScanFit:
    """Fit of one stage. ``rate_candidates`` [Hz/K] holds every rate the scans allow.

    Scans at separate temperatures leave open how many peaks went by in between. If
    more than one count fits, ``temperature_rate`` is None and all are listed.
    """
    fsr_hz: Estimate
    fwhm_hz: Estimate
    peak_transmission: Estimate
    floor: Estimate
    centers_hz: tuple
    temperatures_c: tuple
    rate_candidates: tuple
    reduced_chi_square: float
    points: int

    @property
    def temperature_rate(self):
        return self.rate_candidates[0] if len(self.rate_candidates) == 1 else None

    def proposal(self, dataset):
        """Records proposed for the calibration, by coefficient name.

        They are returned and applied nowhere. Every one is marked as a proposal
        whose use is not decided.
        """
        note = ("Proposed from a transmission scan of one etalon. Not applied: "
                "replacing the shipped value is a separate decision.")
        values = dict(etalon_fsr_hz=(self.fsr_hz, "Hz"), etalon_fwhm_hz=(self.fwhm_hz, "Hz"),
                      etalon_peak_transmission=(self.peak_transmission, "fraction"),
                      etalon_leak=(self.floor, "fraction"))
        return {name: Coefficient(name, estimate.value, unit, "fitted", note, dict(
            source=dataset, uncertainty=estimate.sigma,
            uncertainty_distribution="normal, one standard deviation",
            applicability=dict(status="unknown", scope="the scanned stage"),
            role="proposal",
            fit=dict(dataset=dataset, objective="exact Airy profile with a floor")))
            for name, (estimate, unit) in values.items()}


# ---- Reading ----

def read_columns(data):
    """Numeric array of the first two or three columns of CSV bytes or text.

    Lines that do not start with two numbers are skipped as headers.
    """
    text = data if isinstance(data, str) else decode_csv_text(data)[0]
    rows = []
    for cells in csv.reader(io.StringIO(text.replace(";", ",").replace("\t", ","))):
        try:
            rows.append([float(cell) for cell in cells[:3] if cell.strip()])
        except ValueError:
            continue
    rows = [row for row in rows if len(row) >= 2]
    if not rows:
        raise ScanRefused("no numeric rows in the scan")
    width = min(len(row) for row in rows)
    return np.array([row[:width] for row in rows])


def read_scan(data, temperature_c, *, frequency_unit_hz=1e9, percent=False):
    """`StageScan` from CSV bytes or text: frequency, transmission, optional sigma."""
    table = read_columns(data)
    scale = 0.01 if percent else 1.0
    return StageScan(table[:, 0] * frequency_unit_hz, table[:, 1] * scale, temperature_c,
                     table[:, 2] * scale if table.shape[1] == 3 else None)


# ---- One stage ----

def _noise(scan):
    if scan.sigma is not None:
        return np.broadcast_to(np.asarray(scan.sigma, dtype=float), scan.transmission.shape)
    # The third difference removes a smooth curve and keeps white noise (x sqrt 20).
    steps = np.diff(scan.transmission, 3) / math.sqrt(20.0)
    level = 1.4826 * float(np.median(np.abs(steps)))
    if level <= 0.0:
        raise ScanRefused("noise per point is unknown: give sigma")
    return np.full(scan.transmission.shape, level)


def _model(frequency, fsr, fwhm, peak, floor, center):
    shape = etalon.airy(np.pi * (frequency - center) / fsr,
                        etalon.coefficient_from_fwhm(fwhm, fsr))
    return (peak - floor) * shape + floor


def _trial_power(x, level, trials):
    """Two harmonics of the profile at each trial spacing. They tell it from its multiples.

    A long trace is averaged down first, and the trials go in blocks, so that memory
    does not grow with the trace. This serves the starting value only.
    """
    group = -(-x.size // 2000)
    if group > 1:
        order, starts = np.argsort(x), np.arange(0, x.size, group)
        sizes = np.diff(np.append(starts, x.size))
        x, level = (np.add.reduceat(values[order], starts) / scale for values, scale in (
            (x, sizes), (level, 1.0)))
    power = []
    for block in np.array_split(trials, 16):
        turns = np.exp(2j * np.pi * x[None, :] / block[:, None])
        power.append(np.abs((turns * level).sum(axis=1))
                     + np.abs((turns ** 2 * level).sum(axis=1)))
    return np.concatenate(power)


def _start(scan, fsr_hz):
    """Spacing, width and centre to start from, by projection on a trial period."""
    x, y = scan.frequency_hz, scan.transmission
    level = np.clip(y - np.median(y), 0.0, None)
    span = float(x.max() - x.min())
    if fsr_hz is None:
        # The sharpest folded profile among trial spacings with two peaks in view.
        trials = 1.0 / np.linspace(1.0 / span, 40.0 / span, 4000)
        fsr_hz = float(trials[int(np.argmax(_trial_power(x, level, trials)))])
    center = float(x[int(np.argmax(y))])
    top, bottom = float(np.max(y)), float(np.min(y))
    open_part = float(np.mean(y > (top + bottom) / 2.0))
    return fsr_hz, float(np.clip(open_part, 0.005, 0.8)) * fsr_hz, top, bottom, center


def fit_stage(scans, *, stages=1, fsr_hz=None, rate_window_hz_per_k=RATE_WINDOW_HZ_PER_K):
    """Fit spacing, width, peak, floor and temperature rate of one stage.

    ``scans`` share the stage and differ in temperature. Each needs two peaks in
    view, or ``fsr_hz`` as a starting value for the spacing. Two stages in a row
    have another line shape and are refused, whether declared by ``stages`` or found
    by the goodness of fit.
    """
    if stages != 1:
        raise ScanRefused("this fit describes one stage: scan the stages separately")
    scans = tuple(scans)
    sigmas = [_noise(scan) for scan in scans]
    fsr, fwhm, top, bottom, _ = _start(scans[0], fsr_hz)
    centers = [_start(scan, fsr)[4] for scan in scans]
    start = np.array([fsr, fwhm, top, bottom, *centers])
    scale = np.array([fsr, fwhm, 1.0, 1.0, *([fwhm] * len(scans))])

    def residuals(scaled):
        shared, places = np.split(scaled * scale, [4])
        return np.concatenate([
            (scan.transmission - _model(scan.frequency_hz, *shared, place)) / sigma
            for scan, sigma, place in zip(scans, sigmas, places)])

    low = np.array([0.5 * fsr, 1e-4 * fsr, 0.0, -1.0, *(c - fsr for c in centers)])
    high = np.array([2.0 * fsr, 0.95 * fsr, 2.0, 1.0, *(c + fsr for c in centers)])
    first = np.clip(start, low + 1e-9 * scale, high - 1e-9 * scale)
    # Two widths to start from: a floor hides part of the measured one.
    solutions = [least_squares(residuals, np.concatenate(
        [first[:1], first[1:2] * factor, first[2:]]) / scale,
        bounds=(low / scale, high / scale), x_scale="jac") for factor in (1.0, 0.5)]
    best = min(solutions, key=lambda result: result.cost)
    freedom = best.fun.size - best.x.size
    chi_square = 2.0 * best.cost
    if chi2.sf(chi_square, freedom) < 1e-6:
        raise ScanRefused(
            "the scan does not have the line shape of one etalon with a floor "
            f"(reduced chi-square {chi_square / freedom:.2f})")
    values = best.x * scale
    covariance = fit_covariance.normal_covariance(best.jac) * np.outer(scale, scale)
    estimates = [Estimate(float(v), float(math.sqrt(c)))
                 for v, c in zip(values, np.diag(covariance))]
    temperatures = tuple(float(scan.temperature_c) for scan in scans)
    if max(np.ptp(scan.frequency_hz) for scan in scans) < values[0]:
        raise ScanRefused("less than one spacing in view: the spacing is not measured")
    places = [0, *range(4, values.size)]
    rates = _rates(np.array(temperatures), values[places],
                   covariance[np.ix_(places, places)], rate_window_hz_per_k)
    return ScanFit(*estimates[:4], tuple(estimates[4:]), temperatures, rates,
                   chi_square / freedom, best.fun.size)


def fit_temperature_scan(temperature_c, transmission, fsr_hz, *, sigma=None, stages=1):
    """Fit one stage from transmission against temperature at one laser frequency.

    The scan gives the temperature between two peaks. ``fsr_hz`` is the measured or
    specified spacing as an `Estimate`, which turns kelvin into Hz. Peaks are counted
    one by one here, so the size of the rate is unique. Its sign is not visible in such
    a scan and is taken as that of a glass: heating lowers the peak frequency.
    """
    temperature_c = np.asarray(temperature_c, dtype=float)
    kelvin = fit_stage([StageScan(temperature_c, transmission, 0.0, sigma)], stages=stages)
    period, width = kelvin.fsr_hz, kelvin.fwhm_hz
    per_kelvin = fsr_hz.value / period.value
    relative = math.hypot(fsr_hz.sigma / fsr_hz.value, period.sigma / period.value)
    return ScanFit(
        fsr_hz, Estimate(width.value * per_kelvin, width.value * per_kelvin * math.hypot(
            relative, width.sigma / width.value)),
        kelvin.peak_transmission, kelvin.floor, (), (),
        (Estimate(-per_kelvin, per_kelvin * relative),),
        kelvin.reduced_chi_square, kelvin.points)


def _rates(temperatures, values, covariance, window):
    """Every straight line through the centres modulo the spacing, within a window.

    ``values`` and ``covariance`` hold the spacing first and then the centres.
    """
    fsr, centers = values[0], values[1:]
    if np.ptp(temperatures) == 0.0:
        return ()
    order = np.argsort(temperatures)
    t, y = temperatures[order], centers[order]
    weight = np.linalg.inv(covariance[1:, 1:][np.ix_(order, order)])
    design = np.column_stack([np.ones_like(t), t - t[0]])
    normal = np.linalg.inv(design.T @ weight @ design)
    steps, jumps = t - t[0], y - y[0]
    low, high = (np.array(window) * steps[-1] - jumps[-1]) / fsr
    found = []
    for last in range(math.ceil(low), math.floor(high) + 1):
        # The outer scans fix the slope, which then counts the peaks in between.
        slope = (jumps[-1] + last * fsr) / steps[-1]
        turns = np.rint((slope * steps - jumps) / fsr)
        shifted = y + turns * fsr
        line = normal @ design.T @ weight @ shifted
        miss = shifted - design @ line
        # The spacing enters through the counted turns.
        share = normal[1] @ design.T @ weight
        lever = np.array([share @ turns, *share[np.argsort(order)]])
        variance = lever @ covariance @ lever
        if window[0] <= line[1] <= window[1]:
            found.append((float(miss @ weight @ miss),
                          Estimate(float(line[1]), float(math.sqrt(variance)))))
    if not found:
        return ()
    least = min(misfit for misfit, _ in found)
    kept = [rate for misfit, rate in found if misfit <= least + 9.0]
    return tuple(sorted(kept, key=lambda rate: abs(rate.value)))


# ---- One point of one stage ----

@dataclass(frozen=True)
class CarrierRatio:
    """T(carrier)/T(peak) of one stage and the descriptions it leaves standing."""
    ratio: Estimate
    is_upper_limit: bool
    compatible: tuple
    predicted: dict


def carrier_ratio(carrier, peak, stage, offset_hz, *, instrument_floor=0.0, limit=3.0):
    """Compare a measured T(carrier)/T(peak) of one stage with its descriptions.

    ``carrier`` and ``peak`` are `Estimate` transmissions of the same line of light
    with the stage tuned off and on, or of two lines whose input was measured.
    ``stage`` is the calibrated `EtalonFilter` with its fitted floor. The answer is
    about this stage only. It never says that light returns between stages.
    """
    ratio = carrier.value / peak.value
    sigma = abs(ratio) * math.hypot(carrier.sigma / max(abs(carrier.value), 1e-300),
                                    peak.sigma / peak.value)
    limited = carrier.value <= instrument_floor + limit * carrier.sigma
    if limited:
        ratio = (instrument_floor + limit * carrier.sigma) / peak.value
    offset = stage.center_offset_hz + offset_hz
    predicted = {
        "ideal Airy": stage.airy_shape(offset),
        "fitted floor": stage.transmission(offset) / stage.peak_transmission}
    compatible = tuple(
        name for name, value in predicted.items()
        if (value <= ratio if limited else abs(value - ratio) <= limit * sigma))
    return CarrierRatio(Estimate(ratio, sigma), limited, compatible, predicted)


# ---- Two stages ----

@dataclass(frozen=True)
class TwoStageTest:
    """Carrier over seed behind two stages, before and after one change."""
    change: str
    difference: Estimate
    returning_light: str
    share: float | None


def two_stage_test(before, after, change, *, stages=2, instrument_floor=0.0, limit=3.0):
    """Does the light that passes two stages depend on what lies between them?

    ``before`` and ``after`` are `Estimate` carrier-over-seed ratios with the stages
    themselves untouched. ``instrument_floor`` is the smallest ratio the instrument
    can show. ``returning_light`` is "seen", "not seen" or "not testable".
    """
    if stages != 2:
        raise ScanRefused("returning light needs a test with two stages")
    if change not in CHANGES:
        raise ValueError(f"change must be one of {CHANGES}")
    difference = Estimate(before.value - after.value, math.hypot(before.sigma, after.sigma))
    if max(before.value, after.value) <= instrument_floor + limit * max(
            before.sigma, after.sigma):
        return TwoStageTest(change, difference, "not testable", None)
    if abs(difference.value) <= limit * difference.sigma:
        return TwoStageTest(change, difference, "not seen", None)
    largest = max(before.value, after.value)
    return TwoStageTest(change, difference, "seen", abs(difference.value) / largest)
