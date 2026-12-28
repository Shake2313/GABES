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

from scipy.optimize import brentq
from scipy.special import jv

__all__ = [
    "bessel_j", "dbm_to_watt", "rf_peak_volts", "modulation_index",
    "FIRST_ORDER_MAXIMUM", "CARRIER_NULL", "MARKER_SPACING_DB", "drive_distance_db",
    "Lines", "phase_order", "phase_lines", "index_from_carrier_ratio",
]

# Zeros of J₁′, J₀ and J₁.
FIRST_ORDER_MAXIMUM = 1.8411837813406593
CARRIER_NULL = 2.404825557695773
_FIRST_ORDER_ZERO = 3.8317059702075125
MARKER_SPACING_DB = 20.0 * math.log10(CARRIER_NULL / FIRST_ORDER_MAXIMUM)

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
