"""Fits of amplifier measurements: output against current and input power, and ASE share.

They turn bench data into the numbers of `gabes.optical_amplifier` and say which law the
data allow. Nothing here changes the calibration: `proposal` returns records to look at,
and a person decides.

What each measurement can and cannot say
  - Output against current at one input power: threshold and the slope at that input. The
    saturation power of the one-pole law stays open, whatever the number of currents.
    The distributed law reads its three numbers from the bend of the curve, but only if
    that law holds, which the same curve cannot show.
  - Output at three or more input powers and one current: which saturation law holds, if
    the inputs span a factor of 8 or more and start below the saturation power. For this
    test every current has its own maximum, so that heating or a bent current dependence
    is not taken for the wrong saturation.
  - Light behind an opaque resonant cell: the broad share of all light. Other modes of
    the laser pass as well, so it is an upper bound of the ASE.
"""
from dataclasses import dataclass

import math

import numpy as np
from scipy.optimize import least_squares, minimize_scalar
from scipy.special import wrightomega
from scipy.stats import chi2

from gabes import fit_covariance
from gabes.optical_amplifier import DistributedLaw, OnePoleLaw

from .amplifier_stage import OutputTable
from .calibration import Coefficient
from .etalon_scan import Estimate, ScanRefused, read_columns

LAWS = {"one-pole": OnePoleLaw, "distributed": DistributedLaw}
MIN_INPUT_SPAN = 8.0
_EXCLUDED = 1e-3  # probability below which a law does not describe the data
_SAME_INPUT = 0.01


@dataclass(frozen=True)
class OutputScan:
    """Output of all light [W] at pairs of current [A] and input power [W].

    ``sigma`` is the noise per point [W], one number or one per point. An error that all
    points share, such as that of the power meter, does not belong into it.
    """
    current_a: np.ndarray
    input_w: np.ndarray
    output_w: np.ndarray
    sigma: np.ndarray | float

    def __post_init__(self):
        for name in ("current_a", "input_w", "output_w"):
            object.__setattr__(self, name, np.asarray(getattr(self, name), dtype=float))
        if not self.current_a.shape == self.input_w.shape == self.output_w.shape:
            raise ScanRefused("every output needs its current and its input power")
        sigma = np.broadcast_to(np.asarray(self.sigma, dtype=float), self.output_w.shape)
        if not np.all(sigma > 0.0):
            raise ScanRefused("every point needs a positive standard deviation")
        object.__setattr__(self, "sigma", sigma)
        if not (np.all(self.input_w > 0.0) and np.all(self.current_a >= 0.0)
                and np.all(np.isfinite(self.output_w))):
            raise ScanRefused("inputs must be positive and outputs finite")

    @property
    def inputs(self):
        """Distinct input powers. Readings within 1 % count as one."""
        found = []
        for value in np.sort(self.input_w):
            if not found or value > found[-1] * (1.0 + _SAME_INPUT):
                found.append(float(value))
        return tuple(found)

    def as_table(self, source):
        """`OutputTable` of a scan that has every current with every input once."""
        currents, inputs = np.unique(self.current_a), np.unique(self.input_w)
        cells = dict(zip(zip(self.current_a, self.input_w), self.output_w))
        if len(cells) != self.output_w.size or len(cells) != currents.size * inputs.size:
            raise ScanRefused("a table needs every current with every input power, once")
        return OutputTable(currents, inputs,
                           [[cells[i, p] for p in inputs] for i in currents], source)


def read_output_scan(data, relative_sigma, *, unit_w=1e-3):
    """`OutputScan` from CSV bytes or text: current [A], input and output [mW]."""
    table = read_columns(data)
    if table.shape[1] != 3:
        raise ScanRefused("three columns are needed: current, input power, output power")
    output = table[:, 2] * unit_w
    return OutputScan(table[:, 0], table[:, 1] * unit_w, output, relative_sigma * output)


# ---- Laws over arrays, in the order (current at zero gain, slope, saturation power) ----

def _one_pole(current, power, start, slope, saturation):
    return slope * np.maximum(current - start, 0.0) * power / (power + saturation)


def _distributed_from_gain(power, log_gain, saturation):
    x = power / saturation
    return saturation * np.real(wrightomega(np.log(x) + log_gain + x))


def _distributed(current, power, start, slope, saturation):
    return _distributed_from_gain(power, slope * (current - start) / saturation, saturation)


_OUTPUT = {"one-pole": _one_pole, "distributed": _distributed}


@dataclass(frozen=True)
class LawFit:
    """One law over currents and inputs.

    ``start_a`` is the threshold or the transparency current. ``slope`` and
    ``saturation_w`` are None where the data leave them open, and ``slope_at_input`` then
    holds what they do give, the slope at the one input power that was used.
    """
    name: str
    start_a: Estimate
    slope: Estimate | None
    saturation_w: Estimate | None
    slope_at_input: Estimate | None
    chi_square: float
    freedom: int

    @property
    def describes_the_data(self):
        """False if currents and inputs together exclude this law."""
        return self.freedom == 0 or chi2.sf(self.chi_square, self.freedom) >= _EXCLUDED

    @property
    def law(self):
        """The fitted law, None if a number is missing."""
        if self.saturation_w is None:
            return None
        return LAWS[self.name](self.start_a.value, self.slope.value, self.saturation_w.value)

    def proposal(self, dataset):
        """Records proposed for the calibration, by coefficient name. Applied nowhere.

        The calibration holds the numbers of the one-pole law, so no other fit has any.
        """
        if self.name != "one-pole" or self.saturation_w is None:
            return {}
        note = ("Proposed from outputs at several currents and input powers. Not applied: "
                "replacing the shipped value is a separate decision.")
        values = dict(ta_threshold_a=(self.start_a, "A"), ta_slope_w_per_a=(self.slope, "W/A"),
                      ta_saturation_w=(self.saturation_w, "W"))
        return {name: _record(name, estimate, unit, note, dataset,
                              "one-pole law over current and input power")
                for name, (estimate, unit) in values.items()}


def _record(name, estimate, unit, note, dataset, objective):
    return Coefficient(name, estimate.value, unit, "fitted", note, dict(
        source=dataset, uncertainty=estimate.sigma,
        uncertainty_distribution="normal, one standard deviation",
        applicability=dict(status="unknown", scope="the scanned amplifier"),
        role="proposal", fit=dict(dataset=dataset, objective=objective)))


@dataclass(frozen=True)
class SaturationTest:
    """Which saturation law the inputs allow, every current with its own maximum.

    ``verdict`` is "one-pole", "distributed", "neither" or "not decided", and ``reason``
    says why nothing was decided. ``chi_square`` holds both laws, for one ``freedom``.
    """
    verdict: str
    reason: str
    chi_square: dict
    saturation_w: dict
    freedom: int


@dataclass(frozen=True)
class OutputFit:
    fits: dict
    test: SaturationTest


def fit_output(scan):
    """Fit both laws to an `OutputScan` and test which of them the inputs allow."""
    if np.unique(scan.current_a).size < 3:
        raise ScanRefused("threshold and slope need outputs at three or more currents")
    if np.ptp(scan.output_w) <= 0.0:
        raise ScanRefused("the output does not change")
    single = len(scan.inputs) == 1
    fits = {name: _fit_law(scan, name, single and name == "one-pole") for name in LAWS}
    return OutputFit(fits, saturation_test(scan))


def _fit_law(scan, name, product_only):
    output = _OUTPUT[name]
    current, power = scan.current_a, scan.input_w
    largest = float(scan.output_w.max())
    slope = largest / max(0.7 * float(current.max()), 1e-9)
    # Logarithms keep slope and saturation positive, the errors are turned back below.
    if product_only:
        curve = lambda q: math.exp(q[1]) * np.maximum(current - q[0], 0.0)
        starts = [(f * current.max(), math.log(slope)) for f in (0.0, 0.2, 0.4)]
    else:
        curve = lambda q: output(current, power, q[0], math.exp(q[1]), math.exp(q[2]))
        scales = (np.array([0.1, 1.0, 10.0]) * np.median(power) if name == "one-pole"
                  else np.array([0.03, 0.3, 3.0]) * largest)
        starts = [(f * current.max(), math.log(slope * 1.2), math.log(s))
                  for f in (0.05, 0.25) for s in scales]
    residual = lambda q: (curve(q) - scan.output_w) / scan.sigma
    if current.size < len(starts[0]):
        raise ScanRefused("fewer points than numbers to find")
    best = min((least_squares(residual, start, x_scale=0.1, xtol=1e-14, ftol=1e-14,
                              gtol=1e-14, max_nfev=2000) for start in starts),
               key=lambda found: found.cost)
    if np.linalg.cond(fit_covariance.normal_matrix(best.jac)) > 1e12:
        raise ScanRefused("the points do not fix threshold, slope and saturation")
    sigma = np.sqrt(np.diag(fit_covariance.normal_covariance(best.jac)))
    start = Estimate(float(best.x[0]), float(sigma[0]))
    positive = [Estimate(math.exp(x), math.exp(x) * s) for x, s in zip(best.x[1:], sigma[1:])]
    shared = dict(name=name, start_a=start, chi_square=2.0 * best.cost,
                  freedom=int(current.size - best.x.size))
    if product_only:
        return LawFit(slope=None, saturation_w=None, slope_at_input=positive[0], **shared)
    return LawFit(slope=positive[0], saturation_w=positive[1], slope_at_input=None, **shared)


# ---- Which saturation ----

def saturation_test(scan):
    """`SaturationTest` from every current that has two or more inputs."""
    groups = []
    for value in np.unique(scan.current_a):
        rows = (scan.current_a == value) & (scan.output_w > 0.0)
        if np.unique(scan.input_w[rows]).size >= 2:
            groups.append((scan.input_w[rows], scan.output_w[rows], scan.sigma[rows]))
    freedom = sum(p.size for p, _, _ in groups) - len(groups) - 1
    if freedom < 1:
        return SaturationTest("not decided", "it needs three or more input powers at one "
                              "current, or two at several currents", {}, {}, max(freedom, 0))
    costs, saturations = {}, {}
    span = max(float(o.max()) for _, o, _ in groups)
    for name, (low, high) in {"one-pole": (1e-3 * scan.input_w.min(), 1e3 * scan.input_w.max()),
                              "distributed": (1e-3 * span, 1e3 * span)}.items():
        cost = lambda x: sum(_level_cost(name, math.exp(x), *group) for group in groups)
        grid = np.linspace(math.log(low), math.log(high), 80)
        place = int(np.argmin([cost(x) for x in grid]))
        ends = grid[max(place - 1, 0)], grid[min(place + 1, grid.size - 1)]
        found = minimize_scalar(cost, method="bounded", bounds=ends, options=dict(xatol=1e-9))
        costs[name], saturations[name] = float(found.fun), math.exp(found.x)
    used = [p for p, _, _ in groups]
    low, high = min(p.min() for p in used), max(p.max() for p in used)
    verdict = lambda text, reason="": SaturationTest(text, reason, costs, saturations, freedom)
    if high < MIN_INPUT_SPAN * low * (1.0 - _SAME_INPUT):
        return verdict("not decided", f"the inputs span a factor of {high / low:.2g}, and "
                       f"{MIN_INPUT_SPAN:g} is needed")
    if low >= saturations["one-pole"]:
        return verdict("not decided", "no input lies below the saturation power of "
                       f"{saturations['one-pole'] * 1e3:.2g} mW")
    allowed = [name for name in LAWS if chi2.sf(costs[name], freedom) >= _EXCLUDED]
    if len(allowed) == 2:
        return verdict("not decided", "both laws describe the points within their noise")
    return verdict(allowed[0] if allowed else "neither")


def _level_cost(name, saturation, power, output, sigma):
    """Chi-square of one current with its own maximum or small-signal gain."""
    if name == "one-pole":
        shape = power / (power + saturation) / sigma
        level = (shape @ (output / sigma)) / (shape @ shape)
        return float(np.sum((level * shape - output / sigma) ** 2))
    # ln G0 lies between the values that the single points give.
    guesses = np.log(output / power) + (output - power) / saturation
    cost = lambda gain: float(np.sum(((_distributed_from_gain(
        power, gain, saturation) - output) / sigma) ** 2))
    low, high = float(guesses.min()), float(guesses.max())
    if high - low < 1e-12:
        return cost(low)
    return float(minimize_scalar(cost, method="bounded", bounds=(low, high),
                                 options=dict(xatol=1e-10)).fun)


# ---- ASE share ----

@dataclass(frozen=True)
class ResidualShare:
    """Broad share of all light, from the light behind an opaque cell.

    It is an upper bound of the ASE share, because other laser modes pass as well.
    ``line_left`` is the part of the line that the stated optical depth lets through.
    """
    share: Estimate
    line_left: float

    def proposal(self, dataset):
        """The ASE coefficient as a record. Applied nowhere."""
        return {"ta_ase_fraction": _record(
            "ta_ase_fraction", self.share, "fraction",
            "Proposed from the light behind an opaque resonant cell, an upper bound. Not "
            "applied: replacing the shipped value is a separate decision.", dataset,
            "residual transmission of an opaque cell")}


def residual_share(transmission, optical_depth):
    """`ResidualShare` from the transmission `Estimate` of a cell at resonance.

    ``transmission`` compares the light behind the cell on resonance and far off it, so
    that the windows cancel. ``optical_depth`` is that of the line at resonance.
    """
    left = math.exp(-optical_depth)
    if not left < transmission.value < 1.0:
        raise ScanRefused(
            f"a transmission of {transmission.value:.3g} is not above the {left:.3g} that an "
            f"optical depth of {optical_depth:.3g} leaves of the line itself")
    scale = 1.0 / (1.0 - left)
    return ResidualShare(Estimate((transmission.value - left) * scale,
                                  transmission.sigma * scale), left)
