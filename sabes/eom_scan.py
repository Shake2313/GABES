"""Fits of modulator measurements: a drive scan and the lines of a scanning cavity.

They turn a generator display into a drive and tell which kind of modulator it feeds.
Nothing here changes the calibration: `DriveFit.proposal` returns records to look at,
and a person decides.

What each measurement can and cannot say
  - Seed power against the generator reading follows J₁(β)². Where it turns over, it
    fixes V_π referred to the reading and, apart from it, the loss. A scan that stays
    below the turn still gives both, with a larger and strongly shared error.
  - Line powers at one drive, before any etalon: β without any knowledge of V_π, cable
    or loss, and whether the odd and even lines share one scale as those of a phase
    modulator do. Orders 0, 1 and 2 alone leave opposite arms and a single driven arm
    open. The third order separates them.
"""
from dataclasses import dataclass

import math

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import chi2

from gabes import decibel, electro_optic, fit_covariance
from gabes.electro_optic import CARRIER_NULL, FIRST_ORDER_MAXIMUM, DriveScale

from .calibration import Coefficient
from .etalon_scan import Estimate, ScanRefused, read_columns

#: Which orders share one scale in each kind of modulator, and the largest index for
#: which its lines give only one answer.
_KINDS = {
    "phase": (lambda n: 0, 3.8),
    "opposite arms": (lambda n: n % 2, CARRIER_NULL),
    "single arm": (lambda n: int(n != 0), 3.8),
}
_REJECT = 1e-6


def _fit_shape(shape, values, sigma, grid):
    """Least squares of values = shape(x)·scales, linear in all but x.

    ``shape`` returns one column per scale. Gives x, the scales, their joint covariance
    (x first) and chi-square, or None if the best x lies at an end of the grid.
    """
    target = values / sigma

    def solve(x):
        columns = shape(x) / sigma[:, None]
        scales = np.linalg.lstsq(columns, target, rcond=None)[0]
        miss = target - columns @ scales
        return scales, columns, float(miss @ miss)

    costs = [solve(x)[2] for x in grid]
    place = int(np.argmin(costs))
    if place in (0, len(grid) - 1):
        return None
    x = float(minimize_scalar(lambda value: solve(value)[2], method="bounded",
                              bounds=(grid[place - 1], grid[place + 1]),
                              options=dict(xatol=1e-10)).x)
    scales, columns, cost = solve(x)
    step = 1e-5
    slope = (shape(x + step) - shape(x - step)) @ scales / (2.0 * step * sigma)
    jacobian = np.column_stack([slope, columns])
    return x, scales, fit_covariance.normal_covariance(jacobian), cost


def _sigmas(sigma, values):
    sigma = np.broadcast_to(np.asarray(sigma, dtype=float), values.shape)
    if not np.all(sigma > 0.0):
        raise ScanRefused("every point needs a positive standard deviation")
    return sigma


# ---- Drive scan ----

@dataclass(frozen=True)
class DriveScan:
    """Power of one first-order line against the RF reading.

    ``power`` may be taken anywhere behind the modulator, as long as the light is the
    seed line alone and nothing but the RF changes. ``sigma`` is the noise per point.
    ``chain`` names the generator, amplifier and cable.
    """
    reading_dbm: np.ndarray
    power: np.ndarray
    sigma: np.ndarray | float
    frequency_hz: float
    chain: str = ""


def read_drive_scan(data, frequency_hz, *, sigma=None, relative_sigma=None, chain=""):
    """`DriveScan` from CSV bytes or text: reading in dBm, power, optional sigma."""
    table = read_columns(data)
    if table.shape[1] == 3:
        sigma = table[:, 2]
    elif relative_sigma is not None:
        sigma = relative_sigma * table[:, 1]
    if sigma is None:
        raise ScanRefused("noise per point is unknown: give sigma or relative_sigma")
    return DriveScan(table[:, 0], table[:, 1], sigma, frequency_hz, chain)


@dataclass(frozen=True)
class DriveFit:
    """V_π referred to the reading, and the seed power at the top of J₁².

    ``turned`` says whether the scan went past the first-order maximum. ``loss_db`` is
    the loss between the place of ``input_power`` and that of the scan with J₁² taken
    out. For a two-arm device it also holds what the bias takes from the odd lines.
    """
    scale: DriveScale
    v_pi_v: Estimate
    top_power: Estimate
    loss_db: Estimate | None
    turned: bool
    largest_index: float
    reduced_chi_square: float

    def proposal(self, dataset):
        """Records proposed for the calibration, by coefficient name. Applied nowhere."""
        note = ("Proposed from a drive scan, referred to the RF reading of that scan "
                f"({self.scale.chain or 'chain not named'}). Not applied: replacing the "
                "shipped value is a separate decision.")
        values = dict(eom_v_pi_v=(self.v_pi_v, "V"))
        if self.loss_db is not None:
            values["eom_insertion_loss_db"] = (self.loss_db, "dB")
        return {name: Coefficient(name, estimate.value, unit, "fitted", note, dict(
            source=dataset, uncertainty=estimate.sigma,
            uncertainty_distribution="normal, one standard deviation",
            applicability=dict(status="unknown", scope="the scanned modulator and RF chain "
                               f"at {self.scale.frequency_hz / 1e9:.6g} GHz"),
            role="proposal",
            fit=dict(dataset=dataset, objective="J1(beta)^2 with one power scale")))
            for name, (estimate, unit) in values.items()}


def fit_drive_scan(scan, *, input_power=None):
    """Fit V_π and the power scale of a `DriveScan`.

    ``input_power`` is an `Estimate` of the power before the modulator, in the unit of
    the scan. It is needed for the loss only.
    """
    reading, power = (np.asarray(v, dtype=float) for v in (scan.reading_dbm, scan.power))
    if reading.size < 4 or np.ptp(reading) <= 0.0:
        raise ScanRefused("a drive scan needs four or more points at different drives")
    sigma = _sigmas(scan.sigma, power)
    volts = np.array([electro_optic.rf_peak_volts(value) for value in reading])

    def shape(log_index):
        # x is ln β at the largest reading.
        betas = math.exp(log_index) * volts / volts.max()
        return np.array([[electro_optic.bessel_j(1, beta) ** 2] for beta in betas])

    # β at the largest reading from 0.1 to 6.
    found = _fit_shape(shape, power, sigma, np.linspace(math.log(0.1), math.log(6.0), 400))
    if found is None or found[1][0] <= 0.0:
        raise ScanRefused("the scan does not bend: V_pi and the loss cannot be told apart")
    log_index, (scale_power,), covariance, chi_square = found
    freedom = power.size - 2
    if chi2.sf(chi_square, freedom) < _REJECT:
        raise ScanRefused(
            "the seed power does not follow J1 squared (reduced chi-square "
            f"{chi_square / freedom:.2f}): look for a compressed amplifier, a harmonic or "
            "other light on the detector")
    beta, error = math.exp(log_index), math.sqrt(covariance[0, 0])
    scale = DriveScale.from_index(
        beta, float(reading.max()), scan.frequency_hz, "scan",
        20.0 / math.log(10.0) * error, chain=scan.chain)
    top = electro_optic.bessel_j(1, FIRST_ORDER_MAXIMUM) ** 2
    relative = math.sqrt(covariance[1, 1]) / scale_power
    loss = None if input_power is None else Estimate(
        decibel.power_db(input_power.value / scale_power),
        10.0 / math.log(10.0) * math.hypot(relative, input_power.sigma / input_power.value))
    return DriveFit(
        scale, Estimate(scale.v_pi_v, scale.v_pi_v * error),
        Estimate(top * scale_power, top * scale_power * relative), loss,
        beta > FIRST_ORDER_MAXIMUM, beta, chi_square / freedom)


# ---- Line powers ----

@dataclass(frozen=True)
class LineFit:
    """One description of a set of lines.

    ``phase_difference`` [rad] is set for opposite arms only. ``apparent`` marks one
    found without the extinction ratio, see `electro_optic.ThreeLines`.
    """
    beta: Estimate
    chi_square: float
    freedom: int
    phase_difference: Estimate | None = None
    apparent: bool = False


@dataclass(frozen=True)
class LineTest:
    """Which kinds of modulator a set of line powers allows.

    ``compatible`` is empty when none fits. A phase modulator is also opposite arms at
    half transmission, so "phase" never stands there alone.
    """
    compatible: tuple
    fits: dict

    @property
    def is_phase_modulator(self):
        """False only if the lines exclude it."""
        return "phase" in self.compatible


def fit_line_powers(powers, sigma, *, extinction_db=None):
    """Compare line powers with the kinds of modulator, drive below the carrier null.

    ``powers`` maps the order to the power in any common unit, ``sigma`` to its standard
    deviation. Orders 0, 1 and 2 are needed, on one side or both.
    """
    orders = np.array(sorted(powers))
    if not {0, 1, 2} <= set(np.abs(orders).tolist()):
        raise ScanRefused("the lines of order 0, 1 and 2 are needed")
    values = np.array([powers[n] for n in orders], dtype=float)
    errors = _sigmas([sigma[n] for n in orders], values)
    fits, compatible = {}, []
    for kind, (group, largest) in _KINDS.items():
        groups = np.array([group(abs(n)) for n in orders])
        count = groups.max() + 1

        def shape(beta):
            columns = np.zeros((orders.size, count))
            columns[np.arange(orders.size), groups] = [
                electro_optic.bessel_j(n, beta) ** 2 for n in orders]
            return columns

        found = _fit_shape(shape, values, errors, np.linspace(0.02, largest, 400))
        if found is None or found[1].min() < 0.0:
            continue
        beta, scales, covariance, chi_square = found
        freedom = int(orders.size - 1 - count)
        fit = dict(beta=Estimate(beta, math.sqrt(covariance[0, 0])),
                   chi_square=chi_square, freedom=freedom)
        if kind == "opposite arms":
            fit.update(phase_difference=_bias(scales, covariance[1:, 1:], extinction_db),
                       apparent=extinction_db is None)
        fits[kind] = LineFit(**fit)
        if (chi2.sf(chi_square, freedom) if freedom else float(chi_square < 1e-6)) >= _REJECT:
            compatible.append(kind)
    return LineTest(tuple(compatible), fits)


def _bias(scales, covariance, extinction_db):
    """θ from the scales of the even and the odd lines, with its standard deviation."""
    even, odd = scales
    lever = np.array([-odd / even ** 2, 1.0 / even])
    ratio, error = odd / even, math.sqrt(lever @ covariance @ lever)
    angle = lambda value: electro_optic.bias_from_odd_over_even(value, extinction_db)
    # Half the difference over two standard deviations also works at either end.
    return Estimate(angle(ratio), 0.5 * (angle(ratio + error)
                                         - angle(max(ratio - error, 0.0))))
