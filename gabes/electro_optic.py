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

Drive calibration. A generator display says little about the voltage at the electrode.
`DriveScale` therefore holds V_π **referred to the reading**: cable, connector and
mismatch loss are inside it, so it needs no separate knowledge of them. It belongs to
one frequency and one RF chain.

All lines follow one drive. `Lines.power_slopes` holds dP_n/d ln β with its sign, from
which drive changes of several lines add up before anything is squared.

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

__all__ = [
    "bessel_j", "dbm_to_watt", "rf_peak_volts", "modulation_index",
    "FIRST_ORDER_MAXIMUM", "CARRIER_NULL", "MARKER_SPACING_DB", "drive_distance_db",
    "Lines", "phase_order", "phase_lines", "index_from_carrier_ratio",
    "MARKERS", "DriveScale", "MarkerCheck", "check_markers", "marker_sigma_db",
    "scale_from_marker", "scale_from_ratio", "scale_from_port",
    "electrode_factor", "estimate_v_pi_at_wavelength", "estimate_v_pi_at_frequency",
]

# Zeros of J₁′, J₀ and J₁.
FIRST_ORDER_MAXIMUM = 1.8411837813406593
CARRIER_NULL = 2.404825557695773
_FIRST_ORDER_ZERO = 3.8317059702075125
MARKER_SPACING_DB = 20.0 * math.log10(CARRIER_NULL / FIRST_ORDER_MAXIMUM)
MARKERS = {"first_order_maximum": FIRST_ORDER_MAXIMUM, "carrier_null": CARRIER_NULL}

_LARGEST_ORDER = 64


# ---- Drive ----

def dbm_to_watt(dbm):
    return 10.0 ** (float(dbm) / 10.0) * 1e-3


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
        """d ln P_n/d ln β. Infinite where the line itself vanishes."""
        power, slope = self.powers[order], self.power_slopes[order]
        if power == 0.0:
            return math.copysign(math.inf, slope) if slope else math.nan
        return slope / power

    def intensity_harmonic(self, k):
        """Σ_n c_{n+k}·c_n*, the intensity modulation at kΩ. Zero for pure phase."""
        return sum(self.amplitude(n + k) * self.amplitude(n).conjugate()
                   for n in self.orders)


def phase_order(beta, tail_tolerance=1.0e-12):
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
    """Are both readings of one phase modulator with a linear, clean drive?

    A distance that is off by more than ``coverage`` standard deviations points to a
    compressed amplifier, a harmonic or a two-arm device.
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
