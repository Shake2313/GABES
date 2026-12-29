"""
Saturated optical amplifier: output of one line, and what drives it.

SI units, nothing about any apparatus. Two laws, each with three numbers. P_in is the
line power that reaches the gain medium.

One-pole. P_sat is an **input** power, the gain rises linearly with the current I:

    P_out = P_max·P_in/(P_in + P_sat)        P_max = slope·(I − I_th)       G₀ = P_max/P_sat

Distributed, dP/dz = g₀P/(1 + P/P_s), no taper and no internal loss. P_s is an **output**
power that does not depend on I, and ln G₀ rises linearly with I:

    ln(G₀/G) = (P_out − P_in)/P_s            ln G₀ = slope·(I − I_tr)/P_s
    P_out = P_s·ω(ln(P_in/P_s) + ln G₀ + P_in/P_s)        ω: Wright omega function

The slope is the largest added power per current in both. They differ in the current at
which it is reached and in how the output reacts to a weaker input, so a set of numbers
fitted with one law must not be used in the other.

One output against current, at one input power, fixes neither P_sat nor P_s. Outputs at
two input powers and one current do.

References
  [1] W. W. Rigrod, J. Appl. Phys. 36, 2487 (1965).
  [2] A. E. Siegman, Lasers, University Science Books 1986, chapter 7.
Evidence and long-term notes: references/tapered_amplifiers/.
"""
import math
from dataclasses import dataclass

from scipy.special import wrightomega

from . import constants, detection

__all__ = [
    "one_pole_output", "OnePoleLaw", "DistributedLaw", "power_per_current_limit",
    "one_pole_from_two_points", "distributed_from_two_points",
]


def power_per_current_limit(frequency_hz):
    """hν/e [W/A]: one photon per electron, the limit of any slope."""
    return detection.photon_energy(frequency_hz) / constants.ELEMENTARY_CHARGE


# ---- Output of the line ----

def one_pole_output(input_w, max_power_w, saturation_input_w):
    """P_max·P_in/(P_in + P_sat), zero without light at the input."""
    input_w = max(float(input_w), 0.0)
    if input_w <= 0.0:
        return 0.0
    return max_power_w * input_w / (input_w + saturation_input_w)


def _check(slope_w_per_a, saturation_w, current_a):
    if not 0.0 < slope_w_per_a < math.inf or not 0.0 < saturation_w < math.inf:
        raise ValueError("the slope and the saturation power must be positive and finite")
    if not 0.0 <= current_a < math.inf:
        raise ValueError("the threshold or transparency current must not be negative")


@dataclass(frozen=True)
class OnePoleLaw:
    """Hyperbolic saturation. No output below ``threshold_a``."""
    threshold_a: float
    slope_w_per_a: float
    saturation_input_w: float

    def __post_init__(self):
        _check(self.slope_w_per_a, self.saturation_input_w, self.threshold_a)

    def max_power_w(self, current_a):
        """Output for unlimited input. The output itself stays below it."""
        return self.slope_w_per_a * max(current_a - self.threshold_a, 0.0)

    def small_signal_gain(self, current_a):
        return self.max_power_w(current_a) / self.saturation_input_w

    def output_w(self, current_a, input_w):
        return one_pole_output(input_w, self.max_power_w(current_a), self.saturation_input_w)

    def input_sensitivity(self, current_a, input_w):
        """d ln P_out/d ln P_in, the share of a small input change that passes."""
        return self.saturation_input_w / (max(input_w, 0.0) + self.saturation_input_w)

    def current_sensitivity(self, current_a, input_w):
        """d ln P_out/dI [1/A], infinite at the threshold."""
        above = current_a - self.threshold_a
        return 1.0 / above if above > 0.0 else math.inf


@dataclass(frozen=True)
class DistributedLaw:
    """Saturation along the chip. Below ``transparency_a`` the medium absorbs."""
    transparency_a: float
    slope_w_per_a: float
    saturation_output_w: float

    def __post_init__(self):
        _check(self.slope_w_per_a, self.saturation_output_w, self.transparency_a)

    def max_added_power_w(self, current_a):
        """P_s·ln G₀. The added power P_out − P_in stays below it."""
        return self.slope_w_per_a * (current_a - self.transparency_a)

    def _log_gain(self, current_a):
        return self.max_added_power_w(current_a) / self.saturation_output_w

    def small_signal_gain(self, current_a):
        return math.exp(self._log_gain(current_a))

    def output_w(self, current_a, input_w):
        if input_w <= 0.0:
            return 0.0
        x = input_w / self.saturation_output_w
        return self.saturation_output_w * float(
            wrightomega(math.log(x) + self._log_gain(current_a) + x))

    def input_sensitivity(self, current_a, input_w):
        """d ln P_out/d ln P_in, the share of a small input change that passes."""
        x = max(input_w, 0.0) / self.saturation_output_w
        y = self.output_w(current_a, input_w) / self.saturation_output_w
        return (1.0 + x) / (1.0 + y)

    def current_sensitivity(self, current_a, input_w):
        """d ln P_out/dI [1/A]."""
        return self.slope_w_per_a / (
            self.saturation_output_w + self.output_w(current_a, input_w))


def _falling_gain(input_1_w, output_1_w, input_2_w, output_2_w):
    """The two points with the weaker input first, if they show saturation."""
    points = sorted(((input_1_w, output_1_w), (input_2_w, output_2_w)))
    (p1, o1), (p2, o2) = points
    if not (0.0 < p1 < p2 and 0.0 < o1 < o2):
        raise ValueError("need two different inputs and an output that rises with them")
    if not o1 / p1 > o2 / p2:
        raise ValueError("the gain does not fall with the input: these points hold no "
                         "saturation power")
    return p1, o1, p2, o2


def one_pole_from_two_points(input_1_w, output_1_w, input_2_w, output_2_w):
    """(P_sat, P_max) of the one-pole law from two inputs at one current."""
    p1, o1, p2, o2 = _falling_gain(input_1_w, output_1_w, input_2_w, output_2_w)
    saturation = p1 * p2 * (o2 - o1) / (o1 * p2 - o2 * p1)
    return saturation, o1 * (p1 + saturation) / p1


def distributed_from_two_points(input_1_w, output_1_w, input_2_w, output_2_w):
    """(P_s, G₀) of the distributed law from two inputs at one current."""
    p1, o1, p2, o2 = _falling_gain(input_1_w, output_1_w, input_2_w, output_2_w)
    more_added = (o2 - p2) - (o1 - p1)
    if more_added <= 0.0:
        raise ValueError("the added power does not rise with the input: these points do "
                         "not follow the distributed law")
    saturation = more_added / math.log((o1 / p1) / (o2 / p2))
    return saturation, o1 / p1 * math.exp((o1 - p1) / saturation)
