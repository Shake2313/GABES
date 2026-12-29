"""
Saturated optical amplifier: output of one line, its spontaneous emission and noise.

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

Amplified spontaneous emission (ASE) is a continuum many nm wide that also lies under
the line. It is carried as a density per line power, r = ρ_ASE(ν₀)/P₀ [1/Hz], in the
polarisation and the spatial mode of the line. At large gain

    r = NF·hν/(2·P_in)            independent of gain and current
    x = r·B_eff = a/(1 − a)       x: broad power over line power, a: share of all light

A filter that passes the line passes its surroundings with it, so r stays while x falls.
A phase modulator leaves a flat continuum flat and gives a line only the share P₁ of the
light, so r of that line becomes r/P₁. Beat of a line with its continuum, one-sided, far
below the optical widths:

    S_RIN = 4r·κ                         directly behind the amplifier
    S_RIN = 4r·[κ + (1 − P₁)/P₁]         one line behind a phase modulator

κ says how much of the beat survives in a saturated amplifier, (d ln P_out/d ln P_in)² ≤
κ ≤ 1. Without a value the functions take 1 and mark the result as an upper bound. The
beat of the continuum with itself is x/2 of 4r and is not included.

All noise densities here are one-sided. Outside this model: beam shape, temperature
tuning, self-oscillation, feedback, damage, gain dynamics above 100 MHz, two lines in one
amplifier, and quantum covariance.

References
  [1] W. W. Rigrod, J. Appl. Phys. 36, 2487 (1965).
  [2] A. E. Siegman, Lasers, University Science Books 1986, chapter 7.
Evidence and long-term notes: references/tapered_amplifiers/.
"""
import math
from dataclasses import dataclass, replace

import numpy as np
from scipy.special import wrightomega

from . import constants, detection

__all__ = [
    "one_pole_output", "OnePoleLaw", "DistributedLaw", "power_per_current_limit",
    "one_pole_from_two_points", "distributed_from_two_points",
    "Density", "density_from_noise_figure", "density_in_band", "density_from_share",
    "ratio_from_share", "share_from_ratio", "effective_width_hz", "photons_per_mode",
    "behind_phase_modulator", "beat_rin", "excess_over_shot", "excess_in_difference",
    "equal_comb_mean", "Continuum", "continuum_transmission",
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


# ---- Spontaneous emission ----

@dataclass(frozen=True)
class Density:
    """A number per hertz with its origin, for ASE over line power or for a RIN.

    ``is_bound`` marks an upper bound. ``from_lower_estimate`` marks a value that rests
    on one that may be too small, and such a value is never an upper bound. Both pass on
    to everything derived from it.
    """
    per_hz: float
    origin: str
    is_bound: bool = False
    from_lower_estimate: bool = False

    def __post_init__(self):
        if self.from_lower_estimate:
            object.__setattr__(self, "is_bound", False)
        if not 0.0 <= self.per_hz < math.inf:
            raise ValueError("a density must be finite and not negative")
        if not self.origin:
            raise ValueError("a density needs its origin")

    @classmethod
    def from_db(cls, db_per_hz, origin, is_bound=False):
        return cls(10.0 ** (db_per_hz / 10.0), origin, is_bound)

    @property
    def db_per_hz(self):
        return 10.0 * math.log10(self.per_hz) if self.per_hz > 0.0 else -math.inf

    def times(self, factor, is_bound=False):
        return replace(self, per_hz=self.per_hz * factor,
                       is_bound=self.is_bound or is_bound)

    def plus(self, other):
        """Sum of two independent parts."""
        return Density(self.per_hz + other.per_hz, f"{self.origin} + {other.origin}",
                       self.is_bound or other.is_bound,
                       self.from_lower_estimate or other.from_lower_estimate)


def density_from_noise_figure(noise_figure_db, input_w, frequency_hz, input_coupling=None):
    """r of an amplifier of large gain, a quantum estimate for the guided mode.

    ``input_w`` is the power in front of the chip and ``input_coupling`` the part of it
    that enters. Without a coupling 1 is assumed. Less light enters than that, so the
    true density is larger and the result is marked as a lower estimate.
    """
    if not 3.0 <= noise_figure_db < math.inf:
        raise ValueError("the noise figure of a high-gain amplifier is at least 3 dB")
    if not 0.0 < input_w < math.inf:
        raise ValueError("the density per line power needs light at the input")
    if input_coupling is not None and not 0.0 < input_coupling <= 1.0:
        raise ValueError("the input coupling lies between 0 and 1")
    entering = input_w * (1.0 if input_coupling is None else input_coupling)
    return Density(
        10.0 ** (noise_figure_db / 10.0) * detection.photon_energy(frequency_hz)
        / (2.0 * entering),
        "noise figure" + (", full input coupling assumed" if input_coupling is None else ""),
        from_lower_estimate=input_coupling is None)


def density_in_band(power_over_line, band_hz, origin="measured", is_bound=False):
    """r from ASE power inside a small band next to the line, over the line power."""
    if not band_hz > 0.0:
        raise ValueError("the band must be positive")
    return Density(power_over_line / band_hz, origin, is_bound)


def ratio_from_share(share):
    """x, ASE over line power, from the share a of all light."""
    if not 0.0 <= share < 1.0:
        raise ValueError("an ASE share lies between 0 and 1")
    return share / (1.0 - share)


def share_from_ratio(ratio):
    return ratio / (1.0 + ratio)


def density_from_share(share, width_hz=None):
    """r from the ASE share of all light, None unless an effective width is stated.

    The estimate holds for ASE in the mode of the line. Light in other spatial modes
    makes it too large.
    """
    ratio = ratio_from_share(share)
    if width_hz is None:
        return None
    if not width_hz > 0.0:
        raise ValueError("the effective width must be positive")
    return Density(ratio / width_hz, "estimate from share and width")


def effective_width_hz(ratio, density):
    """B_eff = x/r. It is defined by this equation, not by a visible width."""
    return ratio / density.per_hz


def photons_per_mode(density, line_power_w, frequency_hz):
    """ASE photons per second and hertz in the mode of the line, r·P/hν."""
    return density.per_hz * line_power_w / detection.photon_energy(frequency_hz)


def behind_phase_modulator(density, line_share):
    """r of one line behind a phase modulator that gives it ``line_share`` of the light."""
    if not 0.0 < line_share <= 1.0:
        raise ValueError("the share of a line lies between 0 and 1")
    return density.times(1.0 / line_share)


def beat_rin(density, kappa=None, line_share=1.0):
    """RIN of a line from the beat with its own continuum.

    ``density`` is r directly behind the amplifier. ``line_share`` is the share of the
    light that a phase modulator behind it leaves in the line.
    """
    if kappa is not None and not 0.0 <= kappa <= 1.0:
        raise ValueError("kappa lies between 0 and 1")
    if not 0.0 < line_share <= 1.0:
        raise ValueError("the share of a line lies between 0 and 1")
    kept = 1.0 if kappa is None else kappa
    return density.times(4.0 * (kept + (1.0 - line_share) / line_share),
                         is_bound=kappa is None)


def excess_over_shot(rin_per_hz, power_w, frequency_hz, efficiency=1.0):
    """𝓕 − 1 = η·P·S_RIN/(2hν): noise above shot noise of one beam on one detector."""
    return efficiency * rin_per_hz / detection.optical_shot_rin(
        power_w, 2.0 * math.pi * frequency_hz)


def excess_in_difference(excess, gains, efficiencies=(1.0, 1.0), slopes=(1.0, 1.0)):
    """What an excess that both arms share leaves in the difference of twin beams.

    In units of the shot noise of both arms, with g = ``slopes``, the logarithmic change
    of an arm per relative change of the light that carries the excess:

        ΔS = (𝓕 − 1)·(η_s·G_s·g_s − η_c·G_c·g_c)²/(η_s·G_s + η_c·G_c)

    ``excess`` is 𝓕 − 1 of the seed power at the cell. For noise of the seed itself both
    slopes are 1, for noise of the pump they are d ln G/d ln P.
    """
    signal, idler = (eta * gain for eta, gain in zip(efficiencies, gains))
    if not signal + idler > 0.0:
        raise ValueError("the difference needs detected light")
    return excess * (signal * slopes[0] - idler * slopes[1]) ** 2 / (signal + idler)


# ---- Continuum behind filters ----

def equal_comb_mean(coefficient, stages):
    """Mean over peak transmission of 1, 2 or 3 equal etalons on one centre.

    ``coefficient`` is F of [1 + F·sin²φ]⁻¹. For a continuum over many orders this is an
    upper bound: stages whose spacings differ walk apart, see `continuum_transmission`.
    """
    f = coefficient
    if f < 0.0:
        raise ValueError("the coefficient of finesse must not be negative")
    if stages == 1:
        return 1.0 / math.sqrt(1.0 + f)
    if stages == 2:
        return (2.0 + f) / (2.0 * (1.0 + f) ** 1.5)
    if stages == 3:
        return (8.0 + 8.0 * f + 3.0 * f * f) / (8.0 * (1.0 + f) ** 2.5)
    raise ValueError("closed forms are given for 1, 2 and 3 stages")


@dataclass(frozen=True)
class Continuum:
    """Shape of a continuum around a line at offset 0.

    ``width_hz`` is the full width at half maximum of the "gaussian" and the whole width
    of the "flat" one. ``centre_hz`` is where its middle lies.
    """
    shape: str
    width_hz: float
    centre_hz: float = 0.0

    def __post_init__(self):
        if self.shape not in ("flat", "gaussian"):
            raise ValueError(f"unknown continuum shape: {self.shape!r}")
        if not 0.0 < self.width_hz < math.inf:
            raise ValueError("the width of a continuum must be positive")

    @classmethod
    def from_nm(cls, shape, width_nm, wavelength_m, centre_nm=0.0):
        """Width and centre in nm of wavelength, the centre positive towards the red."""
        per_nm = constants.C_LIGHT * 1e-9 / wavelength_m ** 2
        return cls(shape, width_nm * per_nm, -centre_nm * per_nm)

    @property
    def half_range_hz(self):
        return self.width_hz * (0.5 if self.shape == "flat" else 3.0)

    def density(self, offset_hz):
        """Density over its largest value."""
        distance = np.asarray(offset_hz, dtype=float) - self.centre_hz
        if self.shape == "flat":
            return np.where(np.abs(distance) <= 0.5 * self.width_hz, 1.0, 0.0)
        return np.exp(-4.0 * math.log(2.0) * (distance / self.width_hz) ** 2)


def continuum_transmission(transmissions, continuum, step_hz):
    """Share of a continuum that passes filters in a row, each with its own spacing.

    ``transmissions`` are functions of an array of offsets [Hz]. ``step_hz`` must resolve
    the narrowest one: a twentieth of its width is enough.
    """
    points = int(math.ceil(2.0 * continuum.half_range_hz / step_hz))
    if not 10 <= points <= 20_000_000:
        raise ValueError("the step does not suit the width of the continuum")
    offsets = continuum.centre_hz + continuum.half_range_hz * (
        (2.0 * np.arange(points) + 1.0) / points - 1.0)
    weights = continuum.density(offsets)
    passed = weights.copy()
    for transmission in transmissions:
        passed *= transmission(offsets)
    return float(passed.sum() / weights.sum())
