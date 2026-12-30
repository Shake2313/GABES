"""
Electro-optic modulator optics: line amplitudes and what drives them.

SI units, nothing about any apparatus. Light at ν leaves a modulator driven by a tone
Ω as a row of lines at ν + nΩ/2π, relative to the input field:

    E = E₀·e^{−2πiνt}·Σ_n c_n·e^{−inΩt}        P_n = |c_n|²
    c_n = J_n(β)        β = π·V_peak/V_π        V_peak = √(2·Z·P_RF)

β is always the index of one optical path. The first order is largest at β = 1.8412
and the carrier vanishes at β = 2.4048, for every V_π, impedance and cable. The two
drives are therefore 2.3197 dB apart on any generator, which makes them markers.

The carrier-to-first-order ratio J₀²/J₁² takes every value once below the carrier null
and once more above it, so it gives β only together with the side.

Beyond one clean tone the module covers three things, x = −Ωt throughout:

  - A second tone at 2Ω, field factor exp{i[β·sin x + β₂·sin(2x + φ)]}:
        c_n = Σ_m J_{n−2m}(β)·J_m(β₂)·e^{imφ}
    It breaks the equality of +n and −n. Reversing it (φ + π) mirrors the lines, and at
    the carrier null it leaves a carrier 4·J₂(β)²·J₁(β₂)²·sin²φ.
  - The other polarisation of the crystal, driven κ times as deeply where the guide
    carries it at all. It stays in its own polarisation, as separate lines.
  - Two arms with a static phase difference θ and an amplitude imbalance
    ε = 10^{−ER/20}, normalised to 1 at maximum transmission:
        c_n = ½(1 + ε)·e^{iθ/2}·J_n(β_a) + ½(1 − ε)·e^{−iθ/2}·J_n(β_b)

Drive calibration. A generator display says little about the voltage at the electrode.
`DriveScale` therefore holds V_π **referred to the reading**: cable, connector and
mismatch loss are inside it, so it needs no separate knowledge of them. It belongs to
one frequency and one RF chain.

All lines follow one drive. `Lines.power_slopes` holds dP_n/d ln β with its sign, from
which drive changes of several lines add up before anything is squared. All noise
densities here are one-sided.

Outside this model: photorefractive drift, drift of the bias in time, residual
amplitude modulation of a phase modulator, acoustic resonances, serrodyne and IQ
drive, heating, and the quantum covariance between lines.

References
  [1] A. Yariv and P. Yeh, Photonics, 6th ed., chapter 9.
Evidence and long-term notes: references/eom_modulators/.
"""
import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import jv

from . import decibel

__all__ = [
    "bessel_j", "dbm_to_watt", "rf_peak_volts", "modulation_index",
    "FIRST_ORDER_MAXIMUM", "CARRIER_NULL", "MARKER_SPACING_DB", "drive_distance_db",
    "Lines", "phase_order", "phase_lines", "index_from_carrier_ratio",
    "two_tone_lines", "harmonic_index", "other_polarisation_ratio", "PolarisedLines",
    "split_polarisations", "two_arm_lines", "arm_indices", "ThreeLines", "three_line_test",
    "bias_from_odd_over_even",
    "MARKERS", "DriveScale", "MarkerCheck", "check_markers", "marker_sigma_db",
    "scale_from_marker", "scale_from_ratio", "scale_from_port",
    "electrode_factor", "estimate_v_pi_at_wavelength", "estimate_v_pi_at_frequency",
    "line_frequency_noise", "beat_current_psd",
]

# Zeros of J₁′, J₀ and J₁.
FIRST_ORDER_MAXIMUM = 1.8411837813406593
CARRIER_NULL = 2.404825557695773
_FIRST_ORDER_ZERO = 3.8317059702075125
MARKER_SPACING_DB = 20.0 * math.log10(CARRIER_NULL / FIRST_ORDER_MAXIMUM)
MARKERS = {"first_order_maximum": FIRST_ORDER_MAXIMUM, "carrier_null": CARRIER_NULL}

_LARGEST_ORDER = 64
_TAIL = 1.0e-12  # power beyond the last order kept


# ---- Drive ----

def dbm_to_watt(dbm):
    return decibel.dbm_to_watt(float(dbm))


def rf_peak_volts(dbm, impedance_ohm=50.0):
    """Peak voltage of a sinusoid delivering `dbm` into `impedance_ohm`."""
    return math.sqrt(2.0 * float(impedance_ohm) * dbm_to_watt(dbm))


def modulation_index(peak_volts, v_pi_v):
    """β = π·V_peak/V_π, with V_π of the same path and at the drive frequency."""
    return math.pi * peak_volts / v_pi_v


def drive_distance_db(beta, marker=FIRST_ORDER_MAXIMUM):
    """RF power [dB] still missing to reach ``marker``. Negative beyond it."""
    if beta <= 0.0:
        return math.inf
    return 20.0 * math.log10(marker / beta)


# ---- Lines ----

def bessel_j(order, x):
    """J_n(x) for integer n (``scipy.special.jv``)."""
    return float(jv(int(order), float(x)))


@dataclass(frozen=True)
class Lines:
    """Complex amplitudes c_{−N} … c_N for a unit input field.

    ``slopes`` holds dc_n/d ln β: what a relative change of the drive voltage does to
    each amplitude, all indices moving in proportion.
    """
    amplitudes: tuple
    slopes: tuple

    @property
    def max_order(self):
        return len(self.amplitudes) // 2

    @property
    def orders(self):
        return range(-self.max_order, self.max_order + 1)

    def _by_order(self, values):
        return dict(zip(self.orders, values))

    def amplitude(self, order):
        """c_n, zero beyond the last order kept."""
        return self._by_order(self.amplitudes).get(order, 0j)

    @property
    def powers(self):
        """``{n: |c_n|²}`` as fractions of the input power."""
        return self._by_order(c.real ** 2 + c.imag ** 2 for c in self.amplitudes)

    @property
    def power_slopes(self):
        """``{n: dP_n/d ln β}``, signed."""
        return self._by_order(
            2.0 * (c.real * d.real + c.imag * d.imag)
            for c, d in zip(self.amplitudes, self.slopes))

    @property
    def total(self):
        return math.fsum(self.powers.values())

    def log_sensitivity(self, order):
        """d ln P_n/d ln β. Infinite where the line itself vanishes, NaN where the
        slope does too, as for an order beyond the last one kept."""
        power = self.powers.get(order, 0.0)
        slope = self.power_slopes.get(order, 0.0)
        if power == 0.0:
            return math.copysign(math.inf, slope) if slope else math.nan
        return slope / power

    def intensity_harmonic(self, k):
        """Σ_n c_{n+k}·c_n*, the intensity modulation at kΩ. Zero for pure phase."""
        return sum(self.amplitude(n + k) * self.amplitude(n).conjugate()
                   for n in self.orders)


def phase_order(beta, tail_tolerance=_TAIL):
    """Smallest order N for which Σ_{|n| ≤ N} J_n(β)² misses at most the tolerance."""
    represented = bessel_j(0, beta) ** 2
    for order in range(1, _LARGEST_ORDER + 1):
        represented += 2.0 * bessel_j(order, beta) ** 2
        if max(1.0 - represented, 0.0) <= tail_tolerance:
            return order
    raise RuntimeError(
        "EOM sideband ladder did not converge by order 64; reduce the RF "
        "drive or supply an explicit max_order")


def phase_lines(beta, max_order=None):
    """Lines of one path driven by one tone: c_n = J_n(β)."""
    top = phase_order(beta) if max_order is None else int(max_order)
    orders = range(-top, top + 1)
    return Lines(
        tuple(complex(bessel_j(n, beta)) for n in orders),
        tuple(complex(0.5 * beta * (bessel_j(n - 1, beta) - bessel_j(n + 1, beta)))
              for n in orders))


def index_from_carrier_ratio(ratio, *, side=None):
    """β of one phase path from P₀/P₁.

    ``side`` says where the drive is, "below" or "above" the carrier null. It has to be
    stated, because both sides hold a β for every ratio.
    """
    if side not in ("below", "above"):
        raise ValueError(
            "a carrier ratio fits one drive below and one above the carrier null: "
            "state side='below' or side='above'")
    if not 0.0 <= ratio < math.inf:
        raise ValueError("the carrier ratio must be finite and not negative")
    root, sign = math.sqrt(ratio), 1.0 if side == "below" else -1.0
    span = (0.0, CARRIER_NULL) if side == "below" else (CARRIER_NULL, _FIRST_ORDER_ZERO)
    if ratio == 0.0:
        return CARRIER_NULL
    return float(brentq(lambda beta: sign * bessel_j(0, beta) - root * bessel_j(1, beta),
                        *span, xtol=1e-15, rtol=1e-15))


# ---- Second harmonic of the drive ----

def harmonic_index(beta, level_dbc):
    """β₂ of a second harmonic ``level_dbc`` below the tone, for equal V_π at both."""
    return beta * 10.0 ** (level_dbc / 20.0)


def two_tone_lines(beta, harmonic_beta, harmonic_phase, max_order=None):
    """Lines of one path driven by a tone and its second harmonic.

    The slopes let both indices move in proportion, as amplitude noise of the
    amplifier or generator would.
    """
    # Eight orders beyond the power tail, so that amplitudes are exact as well.
    reach = phase_order(harmonic_beta) + 8
    top = max(phase_order(beta) + 2 * reach, max_order or 0)
    orders = np.arange(-top, top + 1)
    amplitudes = np.zeros(orders.size, dtype=complex)
    for m in range(-reach, reach + 1):
        amplitudes += (jv(orders - 2 * m, beta) * bessel_j(m, harmonic_beta)
                       * np.exp(1j * m * harmonic_phase))
    padded = np.pad(amplitudes, 2)
    turn = np.exp(1j * harmonic_phase)
    slopes = (0.5 * beta * (padded[1:-3] - padded[3:-1])
              + 0.5 * harmonic_beta * (turn * padded[:-4] - padded[4:] / turn))
    keep = max_order
    if keep is None:
        powers = np.abs(amplitudes) ** 2
        keep = next(n for n in range(1, top + 1)
                    if 1.0 - powers[top - n:top + n + 1].sum() <= _TAIL)
    window = slice(top - keep, top + keep + 1)
    return Lines(tuple(amplitudes[window].tolist()), tuple(slopes[window].tolist()))


# ---- Second polarisation ----

def other_polarisation_ratio(n_ordinary, n_extraordinary, r13_over_r33):
    """κ = (n_o/n_e)³·r₁₃/r₃₃, for equal overlap of both polarisations with the drive.

    About 0.35 for bulk lithium niobate at 795 nm. Published devices give 0.31 to 0.36.
    """
    return (n_ordinary / n_extraordinary) ** 3 * r13_over_r33


@dataclass(frozen=True)
class PolarisedLines:
    """Line powers of both polarisations as fractions of the total input power."""
    axis: dict
    other: dict
    rejected: float

    @property
    def total(self):
        return math.fsum((*self.axis.values(), *self.other.values(), self.rejected))


def split_polarisations(aligned, axis_lines, other_lines=None):
    """Power of an input of which the fraction ``aligned`` is on the modulator axis.

    ``other_lines`` are the lines of the other polarisation, None for a guide that does
    not carry it. Its light is then rejected.
    """
    if not 0.0 <= aligned <= 1.0:
        raise ValueError("the aligned fraction lies between 0 and 1")
    rest = 1.0 - aligned
    scaled = lambda lines, part: {n: part * power for n, power in lines.powers.items()}
    return PolarisedLines(
        scaled(axis_lines, aligned),
        {} if other_lines is None else scaled(other_lines, rest),
        rest if other_lines is None else 0.0)


# ---- Two arms ----

def _imbalance(extinction_db):
    """ε, the difference of the arm amplitudes over their sum."""
    if not extinction_db > 0.0:
        raise ValueError("the extinction ratio must be a positive number of dB")
    return 10.0 ** (-extinction_db / 20.0)


def two_arm_lines(beta_a, beta_b, phase_difference, extinction_db=math.inf):
    """Lines of a Mach–Zehnder modulator with arm indices ``beta_a`` and ``beta_b``.

    ``phase_difference`` θ is 0 at maximum transmission of the undriven modulator and π
    at its minimum. ``extinction_db`` is the ratio of the two. Opposite arms have
    β_b = −β_a, a single driven arm β_b = 0. The slopes scale both arms together and
    leave the bias alone.
    """
    imbalance = _imbalance(extinction_db)
    turn = complex(math.cos(phase_difference / 2.0), math.sin(phase_difference / 2.0))
    weight_a = 0.5 * (1.0 + imbalance) * turn
    weight_b = 0.5 * (1.0 - imbalance) * turn.conjugate()
    top = max(phase_order(beta_a), phase_order(beta_b))
    arm_a, arm_b = phase_lines(beta_a, top), phase_lines(beta_b, top)
    mix = lambda a, b: tuple(weight_a * x + weight_b * y for x, y in zip(a, b))
    return Lines(mix(arm_a.amplitudes, arm_b.amplitudes), mix(arm_a.slopes, arm_b.slopes))


def arm_indices(peak_volts, v_pi_v, *, v_pi_refers_to, drive):
    """(β_a, β_b) of a two-arm modulator.

    ``v_pi_refers_to`` is "phase difference", as data sheets of intensity modulators
    mean it, or "single path". It has no default: for opposite arms the two differ by
    a factor of two. ``drive`` is "opposite arms" or "single arm".
    """
    if v_pi_refers_to not in ("phase difference", "single path"):
        raise ValueError(
            "say what V_pi refers to: 'phase difference' or 'single path'")
    if drive not in ("opposite arms", "single arm"):
        raise ValueError(f"unknown two-arm drive: {drive!r}")
    beta = modulation_index(peak_volts, v_pi_v)
    if drive == "single arm":
        return beta, 0.0
    if v_pi_refers_to == "phase difference":
        beta *= 0.5
    return beta, -beta


@dataclass(frozen=True)
class ThreeLines:
    """What the powers of orders 0, 1 and 2 say about a modulator.

    ``odd_over_even`` compares the odd with the even lines, each against its J_n². It is
    1 for a phase modulator, and also for opposite arms at half transmission, which
    three powers cannot tell apart. ``apparent`` marks a ``phase_difference`` that was
    found without the extinction ratio. It is right near half transmission, and close
    to either end it stays off by up to 2·10^{−ER/20} rad.
    """
    applicable: bool
    beta: float | None = None
    odd_over_even: float | None = None
    phase_difference: float | None = None
    apparent: bool = False


def three_line_test(carrier, first, second, *, drive="opposite arms",
                    extinction_db=None):
    """Index and bias from three line powers in any common unit, drive below the null.

    P₂/P₀ does not depend on the bias of opposite arms and gives β. With s = sin(θ/2)
    and c = cos(θ/2) the odd line then gives the bias θ through

        odd/even = (s² + ε²c²) / (c² + ε²s²)

    where ε comes from ``extinction_db``. Three powers cannot give both ε and θ, so
    without a known extinction ratio the angle is an apparent one. For a single driven
    arm none of this holds: not applicable.
    """
    if min(carrier, first, second) < 0.0 or carrier + second <= 0.0:
        raise ValueError("line powers must not be negative, nor both even lines zero")
    if drive == "single arm":
        return ThreeLines(applicable=False)
    if drive != "opposite arms":
        raise ValueError(f"unknown two-arm drive: {drive!r}")
    if second == 0.0:
        raise ValueError("the second order is needed to find the index")
    beta = CARRIER_NULL
    if carrier > 0.0:
        root = math.sqrt(second / carrier)
        beta = float(brentq(lambda b: bessel_j(2, b) - root * bessel_j(0, b),
                            0.0, CARRIER_NULL, xtol=1e-15, rtol=1e-15))
    ideal = phase_lines(beta, 2).powers
    # Both even lines together, so that the carrier null is no special case.
    ratio = first / ideal[1] / ((carrier + second) / (ideal[0] + ideal[2]))
    return ThreeLines(True, beta, ratio, bias_from_odd_over_even(ratio, extinction_db),
                      apparent=extinction_db is None)


def bias_from_odd_over_even(ratio, extinction_db=None):
    """θ in 0 … π of opposite arms from their odd over even lines.

    Without ``extinction_db`` the arms count as equal and θ is an apparent angle. A ratio
    beyond what the extinction allows gives the nearer end, 0 or π.
    """
    leak = 0.0 if extinction_db is None else _imbalance(extinction_db) ** 2
    sine_squared = (ratio - leak) / ((1.0 + ratio) * (1.0 - leak))
    return 2.0 * math.asin(math.sqrt(min(max(sine_squared, 0.0), 1.0)))


# ---- Drive calibration ----

_DB_PER_LOG = 20.0 / math.log(10.0)


@dataclass(frozen=True)
class DriveScale:
    """V_π referred to an RF power reading: β = π·V_peak(reading)/v_pi_v.

    ``source`` is "marker", "ratio", "port" or "scan". ``sigma_db`` is one standard
    deviation of the reading that belongs to a given index. ``chain`` names the
    generator, amplifier and cable for which the number holds. V_π is that of one
    optical path.
    """
    v_pi_v: float
    frequency_hz: float
    source: str
    sigma_db: float
    chain: str = ""
    impedance_ohm: float = 50.0

    def __post_init__(self):
        if not (0.0 < self.v_pi_v < math.inf and 0.0 < self.frequency_hz < math.inf
                and 0.0 < self.impedance_ohm < math.inf):
            raise ValueError("V_pi, frequency and impedance must be positive and finite")
        if self.source not in ("marker", "ratio", "port", "scan"):
            raise ValueError(f"unknown source of a drive scale: {self.source!r}")
        if not 0.0 <= self.sigma_db < math.inf:
            raise ValueError("sigma_db must be finite and not negative")

    @classmethod
    def from_index(cls, beta, reading_dbm, frequency_hz, source, sigma_db, **details):
        """The scale for which this reading drives the index ``beta``."""
        if not beta > 0.0:
            raise ValueError("a drive scale needs a positive modulation index")
        volts = rf_peak_volts(reading_dbm, details.get("impedance_ohm", 50.0))
        return cls(math.pi * volts / beta, frequency_hz, source, sigma_db, **details)

    def index(self, reading_dbm):
        return modulation_index(rf_peak_volts(reading_dbm, self.impedance_ohm),
                                self.v_pi_v)

    def reading_dbm(self, beta):
        """Reading that drives the index ``beta``."""
        return drive_distance_db(self.index(0.0), beta)

    def frequency_error(self, frequency_hz):
        """Relative distance of a frequency from the one of the calibration."""
        return abs(frequency_hz / self.frequency_hz - 1.0)


def marker_sigma_db(marker, resolution):
    """How far off a marker can be set when a line is judged to ``resolution``.

    For the first-order maximum the resolution is a fraction of its top, for the
    carrier null a fraction of the input power. Leading order in the drive error.
    """
    if not 0.0 < resolution < 1.0:
        raise ValueError("the resolution is a fraction between 0 and 1")
    if marker == "first_order_maximum":
        error = math.sqrt(resolution / (FIRST_ORDER_MAXIMUM ** 2 - 1.0))
    elif marker == "carrier_null":
        error = math.sqrt(resolution) / (CARRIER_NULL * bessel_j(1, CARRIER_NULL))
    else:
        raise ValueError(f"unknown marker: {marker!r}")
    return _DB_PER_LOG * error


def scale_from_marker(marker, reading_dbm, frequency_hz, sigma_db, **details):
    """Drive scale from the reading at the first-order maximum or the carrier null.

    Both hold for a phase modulator. The first-order maximum is also that of either
    kind of two-arm drive, the carrier null only that of opposite arms.
    """
    if marker not in MARKERS:
        raise ValueError(f"unknown marker: {marker!r}")
    return DriveScale.from_index(MARKERS[marker], reading_dbm, frequency_hz, "marker",
                                 sigma_db, **details)


def scale_from_ratio(ratio, reading_dbm, frequency_hz, *, side, relative_sigma,
                     **details):
    """Drive scale of a phase modulator from P₀/P₁ at one reading."""
    if not relative_sigma >= 0.0:
        raise ValueError("relative_sigma must not be negative")
    beta = index_from_carrier_ratio(ratio, side=side)
    if ratio == 0.0:
        raise ValueError("a vanishing carrier is the carrier null: use scale_from_marker")
    lines = phase_lines(beta)
    steepness = abs(lines.log_sensitivity(0) - lines.log_sensitivity(1))
    return DriveScale.from_index(beta, reading_dbm, frequency_hz, "ratio",
                                 _DB_PER_LOG * relative_sigma / steepness, **details)


def scale_from_port(v_pi_v, loss_db, frequency_hz, sigma_db, **details):
    """Drive scale from V_π at the connector and the loss between reading and connector.

    V_π must be that at ``frequency_hz`` and of one optical path (`arm_indices` says
    what a data sheet may mean). ``loss_db`` is positive for a loss.
    """
    return DriveScale(v_pi_v * 10.0 ** (loss_db / 20.0), frequency_hz, "port", sigma_db,
                      **details)


@dataclass(frozen=True)
class MarkerCheck:
    """Distance between two markers against the fixed one, all in dB."""
    spacing_db: float
    deviation_db: float
    sigma_db: float
    consistent: bool


def check_markers(maximum_dbm, null_dbm, maximum_sigma_db, null_sigma_db, coverage=2.0):
    """Are both readings those of one modulator with a linear, clean drive?

    A distance that is off by more than ``coverage`` standard deviations points to a
    compressed amplifier, a harmonic or a single driven arm. Opposite arms show the same
    distance as a phase modulator, so this does not tell the two apart.
    """
    spacing, sigma = null_dbm - maximum_dbm, math.hypot(maximum_sigma_db, null_sigma_db)
    deviation = spacing - MARKER_SPACING_DB
    # The margin is for readings that agree but for rounding.
    return MarkerCheck(spacing, deviation, sigma,
                       abs(deviation) <= coverage * sigma + 1e-9)


# ---- Planning estimates. A V_π at the operating frequency replaces all of them. ----

def electrode_factor(loss_db, walk_off_rad=0.0):
    """V_π(0)/V_π(f) of a travelling-wave electrode, at most 1.

    ``loss_db`` is the RF loss from end to end and ``walk_off_rad`` the phase by which
    the RF wave slips against the light over the length. Published V_π of one device
    does not follow such a smooth curve.
    """
    if loss_db < 0.0:
        raise ValueError("the electrode loss must not be negative")
    gamma = complex(loss_db / _DB_PER_LOG, walk_off_rad)
    if gamma == 0.0:
        return 1.0
    return float(abs(np.expm1(-gamma) / gamma))


def estimate_v_pi_at_wavelength(v_pi_v, from_m, to_m):
    """Estimate, V_π ∝ λ. The index and overlap change it by a further percent or so."""
    return v_pi_v * to_m / from_m


def estimate_v_pi_at_frequency(v_pi_low_v, loss_db, walk_off_rad=0.0):
    """Estimate from the low-frequency V_π and the electrode loss at the frequency."""
    return v_pi_low_v / electrode_factor(loss_db, walk_off_rad)


# ---- Noise that the drive or a second path adds ----

def line_frequency_noise(ssb_dbc_per_hz, analysis_hz, order=1):
    """Frequency noise [Hz²/Hz] that RF phase noise puts on order n: n²·f²·S_φ.

    ``ssb_dbc_per_hz`` is the single-sideband L(f) of the data sheet, S_φ = 2L.
    """
    return order ** 2 * analysis_hz ** 2 * 2.0 * 10.0 ** (ssb_dbc_per_hz / 10.0)


def beat_current_psd(power_a_w, power_b_w, responsivity_a_per_w, *, overlap, delay_s,
                     frequency_noise_hz2_per_hz, analysis_hz, sine_squared=1.0):
    """Estimate of the current noise [A²/Hz] where two fields of one laser interfere.

    Both fields have the same frequency, and one arrives ``delay_s`` later, so that laser
    frequency noise S_ν turns into noise of their relative phase:

        S_I = 4·R²·P_a·P_b·η·sin²φ₀·(2·sin(πfτ)/f)²·S_ν

    η is the ``overlap`` of polarisation and spatial mode, 0 to 1. ``sine_squared`` is
    sin²φ₀ of the static phase, 1 at its worst. Valid for a small relative phase noise.
    """
    if not (0.0 <= overlap <= 1.0 and 0.0 <= sine_squared <= 1.0):
        raise ValueError("overlap and sine_squared lie between 0 and 1")
    if min(power_a_w, power_b_w, delay_s, frequency_noise_hz2_per_hz) < 0.0:
        raise ValueError("powers, delay and noise density must not be negative")
    if not analysis_hz > 0.0:
        raise ValueError("the analysis frequency must be positive")
    transfer = 2.0 * math.sin(math.pi * analysis_hz * delay_s) / analysis_hz
    return (4.0 * responsivity_a_per_w ** 2 * power_a_w * power_b_w * overlap
            * sine_squared * transfer ** 2 * frequency_noise_hz2_per_hz)
