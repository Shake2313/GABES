"""
Fabry–Perot etalon optics: fields, widths, tuning, real beams and cascades.

Plane-parallel optics in SI units, with nothing about any apparatus.
Reflectivities and losses are power fractions. ``phase`` is the single-pass phase
φ = 2πνnd·cosθ′/c [rad]; the transmission peaks sit at φ = mπ.

    t = t₁t₂·√τ·e^{iφ} / (1 − ρe^{2iφ})        ρ = √(R₁R₂)·τ
    r = −r₁ + t₁²·r₂·τ·e^{2iφ} / (1 − ρe^{2iφ})
    |t|² = T_peak / (1 + F·sin²φ)              F = 4ρ/(1 − ρ)²

τ is the single-pass power transmission of the spacer. ρ carries all of the width:
unequal mirrors and loss change only the peak.

    FSR = c/(2·n_g·d) near normal incidence
    dν/dT = −ν(nα + dn/dT)/n_g        ν(θ) = ν(0)·[1 + θ²/(2·n·n_g)]

Thickness and material never place a peak: a 1 % thickness tolerance spans tens of
orders. They give shifts and spacings, and one measured peak gives the position.

A real beam or surface spreads the phase. With E(m) = ⟨e^{imδφ}⟩ over the spread:

    ⟨|t|²⟩ = T₀/(1 − ρ²)·[1 + 2·Σ_k ρ^k·Re(E(2k)·e^{2ikφ})]        total power
    |⟨t⟩|² = T₀·|Σ_k ρ^k·E(2k + 1)·e^{i(2k+1)φ}|²                   single-mode fibre

Stages in a row multiply only when light reflected by one cannot return to it.
`cascade` names the four assumptions one can make about that light.

Outside this model: curved mirrors and transverse modes, stress birefringence,
self-heating by the laser, dispersion of the coatings, and the quantum covariance
of light behind a dispersive filter.

References
  [1] M. Born and E. Wolf, Principles of Optics, 7th ed., section 7.6.
  [2] N. Ismail et al., Opt. Express 24, 16366 (2016), doi:10.1364/OE.24.016366.
  [3] I. H. Malitson, J. Opt. Soc. Am. 55, 1205 (1965), doi:10.1364/JOSA.55.001205.
  [4] SCHOTT data sheet N-BK7 517642.251.
  [5] D. B. Leviton and B. J. Frey, arXiv:0805.0091.
  [6] LightMachinery etalon tuning table, read 2026-12-28.
Evidence and long-term notes: references/etalon_optics/.
"""
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq

from .constants import C_LIGHT

__all__ = [
    "BeamTransmission", "PhaseSpread", "surface_phase", "walk_off_loss",
    "quadrature_finesse", "defect_finesses",
    "CASCADE_RULES", "CascadeStage", "CascadeResult", "cascade",
    "coherent_transmission", "Passband", "coincident_passbands",
    "Material", "FUSED_SILICA", "N_BK7", "air_gap", "TuningRate", "Spacer",
    "FWHM_MIN_REFLECTIVITY", "MirrorPair", "PowerSplit", "airy", "log_slope",
    "coefficient_from_reflectivity", "reflectivity_from_coefficient",
    "coefficient_from_fwhm", "fwhm_from_coefficient", "finesse", "reflectivity_range",
]

# Below this ρ the transmission between two peaks never falls to one half.
FWHM_MIN_REFLECTIVITY = (math.sqrt(2.0) - 1.0) ** 2


# ---- Reflectivity, coefficient of finesse and width ----

def coefficient_from_reflectivity(rho):
    """Coefficient of finesse F = 4ρ/(1 − ρ)² for the round-trip reflectivity ρ."""
    if not 0.0 <= rho < 1.0:
        raise ValueError("require 0 <= rho < 1")
    return 4.0 * rho / (1.0 - rho) ** 2


def reflectivity_from_coefficient(coefficient):
    """Round-trip reflectivity ρ, the inverse of `coefficient_from_reflectivity`."""
    if coefficient < 0.0:
        raise ValueError("coefficient must not be negative")
    # ((F + 2) − 2√(F + 1))/F, rewritten so that it does not cancel at small F.
    return coefficient / (1.0 + math.sqrt(1.0 + coefficient)) ** 2


def coefficient_from_fwhm(fwhm_hz, fsr_hz):
    """Exact F = 1/sin²(π·FWHM/2FSR) of an Airy profile.

    (2·finesse/π)² is only its narrow-line approximation.
    """
    angle = math.pi * fwhm_hz / (2.0 * fsr_hz)
    return 1.0 / math.sin(angle) ** 2


def fwhm_from_coefficient(coefficient, fsr_hz):
    """Full width at half maximum [Hz]. Refused where no half maximum exists (F < 1)."""
    if coefficient < 1.0:
        raise ValueError(
            "no half maximum: the round-trip reflectivity is below "
            f"{FWHM_MIN_REFLECTIVITY:.6f}")
    return 2.0 * fsr_hz / math.pi * math.asin(1.0 / math.sqrt(coefficient))


def finesse(rho):
    """FSR/FWHM of the exact Airy profile. Refused where no half maximum exists."""
    return 1.0 / fwhm_from_coefficient(coefficient_from_reflectivity(rho), 1.0)


# ---- Airy profile ----

def airy(phase, coefficient):
    """Normalized profile 1/(1 + F·sin²φ): one on resonance, 1/(1 + F) between peaks.

    A float uses ``math.sin``, because NumPy's sine may differ in the last bit and
    stored SABES results depend on it.
    """
    if isinstance(phase, float):
        return 1.0 / (1.0 + coefficient * math.sin(phase) ** 2)
    return 1.0 / (1.0 + coefficient * np.sin(phase) ** 2)


def log_slope(detuning_hz, fsr_hz, coefficient):
    """d ln T/dν [1/Hz] of an Airy profile at ``detuning_hz`` from its peak."""
    phase = np.pi * np.asarray(detuning_hz, dtype=float) / fsr_hz
    return (-np.pi / fsr_hz * coefficient * np.sin(2.0 * phase)
            * airy(phase, coefficient))


# ---- Mirrors, fields and powers ----

@dataclass(frozen=True)
class PowerSplit:
    """Where the incident power goes. The three fractions add up to one."""
    transmitted: np.ndarray
    reflected: np.ndarray
    absorbed: np.ndarray


@dataclass(frozen=True)
class MirrorPair:
    """Two mirrors and the spacer between them, light entering through mirror 1.

    ``loss_1`` and ``loss_2`` are the power lost at each mirror per encounter
    (1 − R − T). ``spacer_transmission`` is the single-pass power transmission.
    """
    reflectivity_1: float
    reflectivity_2: float
    loss_1: float = 0.0
    loss_2: float = 0.0
    spacer_transmission: float = 1.0

    def __post_init__(self):
        for reflectivity, loss in ((self.reflectivity_1, self.loss_1),
                                   (self.reflectivity_2, self.loss_2)):
            if not (0.0 <= reflectivity < 1.0 and 0.0 <= loss
                    and reflectivity + loss <= 1.0):
                raise ValueError("require 0 <= R < 1, loss >= 0 and R + loss <= 1")
        if not 0.0 < self.spacer_transmission <= 1.0:
            raise ValueError("require 0 < spacer_transmission <= 1")

    @property
    def rho(self):
        """Round-trip reflectivity √(R₁R₂)·τ."""
        return (math.sqrt(self.reflectivity_1 * self.reflectivity_2)
                * self.spacer_transmission)

    @property
    def coefficient(self):
        return coefficient_from_reflectivity(self.rho)

    @property
    def finesse(self):
        return finesse(self.rho)

    @property
    def peak_transmission(self):
        through = ((1.0 - self.reflectivity_1 - self.loss_1)
                   * (1.0 - self.reflectivity_2 - self.loss_2))
        return through * self.spacer_transmission / (1.0 - self.rho) ** 2

    def fields(self, phase):
        """Complex transmitted and reflected field amplitudes (t, r)."""
        r1, r2 = math.sqrt(self.reflectivity_1), math.sqrt(self.reflectivity_2)
        t1 = math.sqrt(1.0 - self.reflectivity_1 - self.loss_1)
        t2 = math.sqrt(1.0 - self.reflectivity_2 - self.loss_2)
        tau = self.spacer_transmission
        single = np.exp(1j * np.asarray(phase, dtype=float))
        double = single * single
        circulating = 1.0 / (1.0 - self.rho * double)
        return (t1 * t2 * math.sqrt(tau) * single * circulating,
                -r1 + t1 * t1 * r2 * tau * double * circulating)

    def powers(self, phase):
        """Transmitted, reflected and absorbed power fractions."""
        t, r = self.fields(phase)
        transmitted = t.real ** 2 + t.imag ** 2
        reflected = r.real ** 2 + r.imag ** 2
        return PowerSplit(transmitted, reflected, 1.0 - transmitted - reflected)

    def split(self, transmitted):
        """The power split that belongs to a transmitted fraction, averaged or not.

        Reflected power is linear in transmitted power as the phase varies, so this
        also holds for an average over a `PhaseSpread`. With a mirror of zero
        reflectivity neither varies.
        """
        ends = self.powers(np.array([0.0, np.pi / 2.0]))
        slope = 0.0
        if self.rho > 0.0:
            slope = ((ends.reflected[0] - ends.reflected[1])
                     / (ends.transmitted[0] - ends.transmitted[1]))
        reflected = ends.reflected[0] + slope * (transmitted - ends.transmitted[0])
        return PowerSplit(transmitted, reflected, 1.0 - transmitted - reflected)

    def reversed(self):
        """The same etalon entered from the other side."""
        return MirrorPair(self.reflectivity_2, self.reflectivity_1, self.loss_2,
                          self.loss_1, self.spacer_transmission)

    def stage(self, phase):
        """This etalon at one phase as a member of a `cascade`."""
        t, front = self.fields(float(phase))
        _, back = self.reversed().fields(float(phase))
        fields = complex(t), complex(front), complex(back)
        return CascadeStage(*(abs(field) ** 2 for field in fields), fields)


# ---- Materials ----

@dataclass(frozen=True)
class Material:
    """Refractive index and thermal constants of a spacer, vacuum-referenced.

    ``sellmeier`` holds (B, C [µm²]) terms of n² = 1 + Σ Bλ²/(λ² − C).
    ``thermo_optic`` holds (wavelength [m], dn/dT [1/K]) points and is interpolated.
    ``rate_spread`` is the range of published temperature rates divided by the rate
    calculated from these constants. It is shown as an uncertainty and tunes nothing.
    Outside ``wavelength_range_m`` every property is refused.
    """
    name: str
    sellmeier: tuple
    thermal_expansion: float
    thermo_optic: tuple = ((1.0, 0.0),)
    rate_spread: tuple = (1.0, 1.0)
    wavelength_range_m: tuple = (0.0, math.inf)

    def _wavelength(self, frequency_hz):
        wavelength = C_LIGHT / frequency_hz
        low, high = self.wavelength_range_m
        if not low <= wavelength <= high:
            raise ValueError(
                f"{self.name}: {wavelength * 1e9:.1f} nm is outside "
                f"{low * 1e9:.0f}-{high * 1e9:.0f} nm")
        return wavelength

    def index(self, frequency_hz):
        """Phase index n."""
        square = (self._wavelength(frequency_hz) * 1e6) ** 2
        return math.sqrt(1.0 + sum(b * square / (square - c) for b, c in self.sellmeier))

    def group_index(self, frequency_hz):
        """Group index n − λ·dn/dλ, differentiated analytically."""
        n = self.index(frequency_hz)
        square = (self._wavelength(frequency_hz) * 1e6) ** 2
        return n + sum(b * c * square / (square - c) ** 2 for b, c in self.sellmeier) / n

    def dn_dt(self, frequency_hz):
        """dn/dT [1/K], relative to vacuum."""
        wavelengths, values = zip(*self.thermo_optic)
        return float(np.interp(self._wavelength(frequency_hz), wavelengths, values))


# Sellmeier terms [3]. dn/dT and expansion [6]; Leviton and Frey [5] measured
# 8.69e-6 to 8.48e-6 /K between 0.7 and 1.0 µm at 295 K.
FUSED_SILICA = Material(
    "fused silica",
    ((0.6961663, 0.0684043 ** 2), (0.4079426, 0.1162414 ** 2), (0.8974794, 9.896161 ** 2)),
    thermal_expansion=0.51e-6,
    thermo_optic=((633e-9, 8.62e-6), (794.979e-9, 8.561e-6), (951e-9, 8.522e-6)),
    rate_spread=(0.99, 1.01),
    wavelength_range_m=(633e-9, 951e-9))

# Sellmeier terms and expansion [4]. dn/dT [6], equal to the formula of [4].
# Two solid cavities were measured at -2.88 GHz/K (arXiv:1203.4843, wavelength not
# stated) and -3.36 GHz/K (arXiv:2002.07708, 780 nm).
N_BK7 = Material(
    "N-BK7",
    ((1.03961212, 0.00600069867), (0.231792344, 0.0200179144), (1.01046945, 103.560653)),
    thermal_expansion=7.1e-6,
    thermo_optic=((633e-9, 1.294e-6), (794.979e-9, 1.095e-6), (951e-9, 0.995e-6)),
    rate_spread=(0.98, 1.13),
    wavelength_range_m=(633e-9, 951e-9))


def air_gap(spacer_expansion):
    """Gap between two plates, set by the expansion [1/K] of the spacer that holds it.

    The index is one. The air itself (3e-4, pressure and humidity) is left out.
    """
    return Material("air gap", (), thermal_expansion=spacer_expansion)


# ---- Phase, spacing and tuning ----

@dataclass(frozen=True)
class TuningRate:
    """A tuning coefficient with its origin, ``calculated`` or ``measured``.

    ``low`` and ``high`` bound a calculated rate by what has been published for the
    same material. For a measured rate all three are equal.
    """
    value: float
    origin: str
    low: float
    high: float


@dataclass(frozen=True)
class Spacer:
    """The optical path between the mirrors: a material and a thickness [m].

    Angles are external, in rad. Temperatures are differences from the state in
    which the thickness holds.
    """
    material: Material
    thickness_m: float

    def __post_init__(self):
        if self.thickness_m <= 0.0:
            raise ValueError("thickness_m must be positive")

    @classmethod
    def from_free_spectral_range(cls, material, fsr_hz, frequency_hz):
        """The thickness whose peaks are ``fsr_hz`` apart at normal incidence."""
        return cls(material, C_LIGHT / (2.0 * material.group_index(frequency_hz) * fsr_hz))

    def free_spectral_range(self, frequency_hz):
        """Local peak spacing c/(2·n_g·d) [Hz] at normal incidence."""
        return C_LIGHT / (2.0 * self.material.group_index(frequency_hz) * self.thickness_m)

    def phase(self, frequency_hz, angle_rad=0.0, temperature_change_k=0.0):
        """Single-pass phase [rad]."""
        n = (self.material.index(frequency_hz)
             + self.material.dn_dt(frequency_hz) * temperature_change_k)
        thickness = self.thickness_m * (
            1.0 + self.material.thermal_expansion * temperature_change_k)
        return (2.0 * math.pi * frequency_hz / C_LIGHT * thickness
                * math.sqrt(n * n - math.sin(angle_rad) ** 2))

    def peak(self, frequency_hz, order=None, angle_rad=0.0, temperature_change_k=0.0):
        """(peak frequency [Hz], order): the peak nearest ``frequency_hz``, or ``order``.

        Exact for this material and thickness. The absolute position means nothing
        for a real etalon; differences between two calls do.
        """
        if order is None:
            order = round(self.phase(frequency_hz, angle_rad, temperature_change_k)
                          / math.pi)
        fsr = self.free_spectral_range(frequency_hz)
        for _ in range(50):
            error = order - self.phase(
                frequency_hz, angle_rad, temperature_change_k) / math.pi
            frequency_hz += error * fsr
            if abs(error) < max(1e-11, 1e-15 * abs(order)):
                return frequency_hz, order
        raise RuntimeError("peak search did not converge")

    def temperature_rate(self, frequency_hz, measured_hz_per_k=None):
        """Peak shift per kelvin as a `TuningRate` [Hz/K]. A measured rate replaces it."""
        if measured_hz_per_k is not None:
            value = float(measured_hz_per_k)
            return TuningRate(value, "measured", value, value)
        material = self.material
        value = (-frequency_hz
                 * (material.index(frequency_hz) * material.thermal_expansion
                    + material.dn_dt(frequency_hz))
                 / material.group_index(frequency_hz))
        low, high = sorted(value * ratio for ratio in material.rate_spread)
        return TuningRate(value, "calculated", low, high)

    def angle_rate(self, frequency_hz):
        """Peak shift per squared external angle [Hz/rad²], for small angles."""
        return frequency_hz / (2.0 * self.material.index(frequency_hz)
                               * self.material.group_index(frequency_hz))

    def thickness_rate(self, frequency_hz):
        """Peak shift per change of thickness [Hz/m], as for a piezo-driven gap."""
        return (-frequency_hz * self.material.index(frequency_hz)
                / (self.material.group_index(frequency_hz) * self.thickness_m))


# ---- Real surfaces and real beams ----

@dataclass(frozen=True)
class BeamTransmission:
    """Two different numbers for one beam. ``fibre`` never exceeds ``total``.

    ``total`` is all the transmitted power, as a photodiode sees it. ``fibre`` is the
    part left in the mode of the input beam, as a single-mode fibre behind the etalon
    accepts it. A measured fibre efficiency may already contain ``fibre/total``.
    """
    total: np.ndarray
    fibre: np.ndarray


def surface_phase(thickness_change_m, index, frequency_hz):
    """Single-pass phase [rad] of a change of thickness."""
    return 2.0 * math.pi * frequency_hz * index * thickness_change_m / C_LIGHT


HARMONIC_LIMIT = 50_000


@dataclass(frozen=True)
class PhaseSpread:
    """Independent spreads of the single-pass phase, averaged exactly by harmonics.

    ``uniform_widths`` are full widths [rad] of evenly spread phases, such as a
    spherical figure error. ``sigma`` is the rms [rad] of random figure error. Both
    assume defects much wider than the walk-off per round trip.

    ``linear`` a and ``quadratic`` (b, c) describe a Gaussian beam: its plane waves
    carry the phase a·u + b·u² + c·v² with u and v normally distributed, u in the
    plane of tilt. `gaussian_beam` computes them.
    """
    uniform_widths: tuple = ()
    sigma: float = 0.0
    linear: float = 0.0
    quadratic: tuple = (0.0, 0.0)

    @classmethod
    def gaussian_beam(cls, spacer, frequency_hz, waist_m, angle_rad=0.0,
                      uniform_widths=(), sigma=0.0):
        """Angular spectrum of a collimated beam at an external angle.

        ``waist_m`` is the 1/e² intensity radius. The phase of the plane waves is
        expanded to second order about the central one, which is exact to 1e-6 for
        the angles and waists where the beam is paraxial.
        """
        if waist_m <= 0.0:
            raise ValueError("waist_m must be positive")
        n = spacer.material.index(frequency_hz)
        wavenumber = 2.0 * math.pi * frequency_hz / C_LIGHT
        path = wavenumber * n * spacer.thickness_m
        divergence = 1.0 / (wavenumber * waist_m)
        sine = math.sin(angle_rad)
        cosine_inside = math.sqrt(1.0 - (sine / n) ** 2)
        curvature = -path / (2.0 * n * n * cosine_inside) * divergence ** 2
        return cls(
            uniform_widths, sigma,
            linear=-path * sine * math.cos(angle_rad) / (n * n * cosine_inside) * divergence,
            quadratic=(curvature * (math.cos(angle_rad) / cosine_inside) ** 2, curvature))

    def harmonics(self, mirrors):
        """Terms that the harmonic sum of `transmission` needs, 1 without a spread."""
        rho = mirrors.rho
        if rho == 0.0 or self == PhaseSpread():
            return 1
        count = int(math.ceil(math.log(1e-16 * (1.0 - rho)) / math.log(rho))) + 1
        if count > HARMONIC_LIMIT:
            raise ValueError("mirror reflectivity too close to one for a beam or surface "
                             "that spreads the phase")
        return count

    def _defects(self, order):
        average = np.exp(-(order * self.sigma) ** 2 / 2.0)
        for width in self.uniform_widths:
            average = average * np.sinc(order * width / (2.0 * np.pi))
        return average

    def _beam(self, order):
        tilted, straight = (1.0 - 2j * order * b for b in self.quadratic)
        return (np.exp(-(order * self.linear) ** 2 / (2.0 * tilted))
                / np.sqrt(tilted) / np.sqrt(straight))

    def transmission(self, mirrors, phase):
        """`BeamTransmission` at the phase of the central ray (scalar or array).

        The fibre is taken as realigned to the transmitted beam: the straight-through
        displacement and wavefront of the plate are not counted as a loss.
        """
        phase = np.asarray(phase, dtype=float)
        if self == PhaseSpread():
            power = mirrors.peak_transmission * airy(phase, mirrors.coefficient)
            return BeamTransmission(power, power)
        rho = mirrors.rho
        through = mirrors.peak_transmission * (1.0 - rho) ** 2
        k = np.arange(self.harmonics(mirrors), dtype=float)
        weight = rho ** k
        beam = self._beam(2.0 * k)
        power = 2.0 * weight * beam * self._defects(2.0 * k)
        power[0] = 1.0
        field = weight * beam * self._defects(2.0 * k + 1.0)
        # Horner's rule in e^{2iφ}, so memory does not grow with the harmonics.
        step = np.exp(2j * phase)
        total = np.zeros(phase.shape, dtype=complex)
        fibre = np.zeros(phase.shape, dtype=complex)
        for power_k, field_k in zip(power[::-1], field[::-1]):
            total = total * step + power_k
            fibre = fibre * step + field_k
        return BeamTransmission(
            through / (1.0 - rho * rho) * total.real, through * np.abs(fibre) ** 2)

    def peak(self, mirrors):
        """(`BeamTransmission` of the best total and best fibre value, their phases)."""
        half_range = np.pi / 2.0
        if mirrors.coefficient >= 1.0:
            half_range = min(half_range, 4.0 * np.pi / mirrors.finesse)
        phases, values = [], []
        for name in ("total", "fibre"):
            low, high = -half_range, half_range
            for _ in range(8):
                grid = np.linspace(low, high, 41)
                curve = getattr(self.transmission(mirrors, grid), name)
                best = int(np.argmax(curve))
                low, high = grid[max(best - 1, 0)], grid[min(best + 1, 40)]
            phases.append(float(grid[best]))
            values.append(float(curve[best]))
        return BeamTransmission(*values), tuple(phases)


@lru_cache(maxsize=64)
def reflectivity_range(fwhm_hz, fsr_hz, peak_transmission):
    """(low, high) of √(R₁R₂) that a measured width, spacing and peak allow.

    The low end explains the missing peak by absorption: the width is all mirror. The
    high end explains it by phase spread in lossless mirrors, even or random,
    whichever allows more: a narrower mirror line widened to the measured width.
    """
    low = reflectivity_from_coefficient(coefficient_from_fwhm(fwhm_hz, fsr_hz))
    half_maximum = math.pi * fwhm_hz / (2.0 * fsr_hz)

    def peak(reflectivity, make):
        mirrors = MirrorPair(reflectivity, reflectivity)

        def excess(width):
            top, half = make(width).transmission(mirrors, [0.0, half_maximum]).total
            return half / top - 0.5
        width = brentq(excess, 0.0, 4.0 * half_maximum, xtol=1e-7)
        return float(make(width).transmission(mirrors, 0.0).total)

    ends = [low]
    if peak_transmission < 1.0:
        for make in (lambda width: PhaseSpread(uniform_widths=(width,)),
                     lambda width: PhaseSpread(sigma=width / 2.0)):
            ends.append(brentq(
                lambda r: peak(r, make) - peak_transmission, low + 1e-9,
                1.0 - 0.05 * (1.0 - low), xtol=1e-5))
    return low, max(ends)


def walk_off_loss(rho, displacement_ratio):
    """Closed form ρδ²/(1 − ρ)² of the peak power lost by a tilted Gaussian beam.

    δ = 2dθ/(n·w), the displacement per round trip over the beam radius. Refused
    beyond δ = 0.2(1 − ρ)/√ρ, where it is 12 % too high: use `PhaseSpread` there.
    """
    if displacement_ratio > 0.2 * (1.0 - rho) / math.sqrt(rho):
        raise ValueError("walk-off too large for the closed form; use PhaseSpread")
    return rho * displacement_ratio ** 2 / (1.0 - rho) ** 2


# ---- Vendor finesse budget, a diagnostic ----

def quadrature_finesse(*finesses):
    """1/√Σ(1/Fᵢ²), as data sheets combine finesses.

    Right within 0.5 % for even spreads and 9 to 16 % too high for random figure
    error. The model itself uses `PhaseSpread`.
    """
    return 1.0 / math.sqrt(sum(1.0 / value ** 2 for value in finesses))


def defect_finesses(spacer, frequency_hz, *, aperture_m, sphere_pv_m=0.0,
                    wedge_rad=0.0, irregularity_rms_m=0.0):
    """Finesses of the vendor budget: diffraction, sphere, wedge and irregularity.

    Written with the group index, which reproduces the vendor calculator.
    """
    scale = C_LIGHT / frequency_hz / spacer.material.group_index(frequency_hz)
    limit = lambda size: scale / size if size > 0.0 else math.inf
    return dict(
        aperture=aperture_m ** 2 * scale
        / (2.0 * (C_LIGHT / frequency_hz) ** 2 * spacer.thickness_m),
        sphere=limit(2.0 * sphere_pv_m),
        wedge=limit(math.sqrt(3.0) * wedge_rad * aperture_m),
        irregularity=limit(4.7 * irregularity_rms_m))


# ---- Stages in a row ----

CASCADE_RULES = ("isolated", "incoherent_power", "phase_averaged", "coherent_bounds")


@dataclass(frozen=True)
class CascadeStage:
    """One stage at one frequency: power fractions, and (t, r_front, r_back) if known."""
    transmission: float
    reflection_front: float
    reflection_back: float
    fields: tuple | None = None

    @classmethod
    def lossless(cls, transmission):
        """A symmetric stage that reflects everything it does not transmit."""
        reflection = 1.0 - transmission
        field = 1j * math.sqrt(reflection)
        return cls(transmission, reflection, reflection,
                   (complex(math.sqrt(transmission)), field, field))


@dataclass(frozen=True)
class CascadeResult:
    """Transmission of a row of stages. Entries a rule does not define are None.

    ``median`` is the transmission exceeded for half of the gap phases. The mean is
    carried by rare resonances of the gaps and is usually far above it.
    """
    rule: str
    transmission: float | None = None
    median: float | None = None
    low: float | None = None
    high: float | None = None


def _add_stage(left, right, gap_phase):
    """(t, r_back) of two stages whose gap adds ``gap_phase`` per round trip."""
    t_left, back_left = left
    t_right, front_right, back_right = right
    gap = np.exp(1j * np.asarray(gap_phase, dtype=float))
    circulating = 1.0 / (1.0 - back_left * front_right * gap)
    return (t_left * t_right * np.sqrt(gap) * circulating,
            back_right + t_right * t_right * back_left * gap * circulating)


def coherent_transmission(stages, gap_phases):
    """Power transmission for given round-trip phases of the gaps, arrays allowed."""
    if len(gap_phases) != len(stages) - 1:
        raise ValueError("give one phase per gap")
    t, _, back = _fields(stages[0])
    row = (t, back)
    for stage, phase in zip(stages[1:], gap_phases):
        row = _add_stage(row, _fields(stage), phase)
    return np.abs(row[0]) ** 2


def _fields(stage):
    if stage.fields is None:
        raise ValueError(
            "this cascade rule needs the complex fields of every stage, and a stage "
            "with figure error or a real beam has none: use isolated or "
            "incoherent_power")
    return stage.fields


def _turns(points):
    """Midpoints over one turn. The mean of a periodic function converges fast."""
    return (np.arange(points) + 0.5) * 2.0 * np.pi / points


def _pair_powers(stages, phase):
    """T and back reflectivity of all stages but the last, over the first gap phase."""
    t, _, back = _fields(stages[0])
    row = (t, back)
    if len(stages) == 3:
        row = _add_stage(row, _fields(stages[1]), phase)
    return np.abs(row[0]) ** 2, np.abs(row[1]) ** 2


def _phase_averaged(stages, with_median):
    last = stages[-1]
    _fields(last)
    points = 1
    if len(stages) == 3:
        ring = math.sqrt(stages[0].reflection_back * stages[1].reflection_front)
        points = int(np.clip(math.ceil(40.0 / max(1.0 - ring, 1e-9)), 256, 1_000_000))
    transmitted, back = _pair_powers(stages, _turns(points))
    # The mean over the last gap is exact: the power sum of a two-mirror ring.
    mean = np.mean(transmitted * last.transmission
                   / (1.0 - back * last.reflection_front))
    if not with_median:
        return float(mean), None
    if len(stages) == 2:
        median = coherent_transmission(stages, (
            np.pi / 2.0 - np.angle(stages[0].fields[2] * last.fields[1]),))
    else:
        turns = _turns(1000)
        median = np.median(coherent_transmission(stages, (turns[:, None], turns[None, :])))
    return float(mean), float(median)


def _coherent_bounds(stages):
    last = stages[-1]
    _fields(last)

    def extreme(phase, sign):
        transmitted, back = _pair_powers(stages, phase)
        return (transmitted * last.transmission
                / (1.0 + sign * np.sqrt(back * last.reflection_front)) ** 2)

    def search(sign, pick):
        low, high, points = 0.0, 2.0 * np.pi, 20001
        for _ in range(8 if len(stages) == 3 else 1):
            grid = np.linspace(low, high, points)
            curve = np.broadcast_to(extreme(grid, sign), grid.shape)
            best = int(pick(curve))
            step = grid[1] - grid[0]
            low, high, points = grid[best] - step, grid[best] + step, 41
        return float(curve[best])

    return search(1.0, np.argmin), search(-1.0, np.argmax)


def cascade(stages, rule="isolated", with_median=False):
    """Transmission of stages in a row under one named assumption.

    isolated          the plain product: no light returns between the stages
    incoherent_power  returning light adds in power (gap beyond the coherence length)
    phase_averaged    returning light interferes, averaged over independent gap phases
    coherent_bounds   returning light interferes, smallest and largest value

    The second and third agree for two stages and differ from three on. Both assume
    perfectly aligned stages, so they are upper estimates of the returning light.
    The coherent rules take at most three stages. ``with_median`` adds the median of
    phase_averaged, which costs a grid over the gap phases.
    """
    if rule not in CASCADE_RULES:
        raise ValueError(f"unknown cascade rule: {rule!r}")
    stages = tuple(stages)
    product = math.prod(stage.transmission for stage in stages)
    if rule == "isolated":
        return CascadeResult(rule, product)
    if rule == "incoherent_power":
        total, back = 1.0, 0.0
        for stage in stages:
            ring = 1.0 - back * stage.reflection_front
            total = total * stage.transmission / ring
            back = stage.reflection_back + stage.transmission ** 2 * back / ring
        return CascadeResult(rule, total)
    if len(stages) > 3:
        raise ValueError("the coherent rules take at most three stages")
    if rule == "phase_averaged":
        if len(stages) < 2:
            return CascadeResult(rule, product, product)
        return CascadeResult(rule, *_phase_averaged(stages, with_median))
    if len(stages) < 2:
        return CascadeResult(rule, low=product, high=product)
    low, high = _coherent_bounds(stages)
    return CascadeResult(rule, low=low, high=high)


@dataclass(frozen=True)
class Passband:
    """The peaks of one stage: one centre, their spacing and their width [Hz]."""
    centre_hz: float
    fsr_hz: float
    fwhm_hz: float

    def distance(self, frequency_hz):
        """Distance [Hz] to the nearest peak."""
        return abs(math.remainder(frequency_hz - self.centre_hz, self.fsr_hz))


def coincident_passbands(passbands, low_hz, high_hz):
    """Peaks between two frequencies at which every stage is open.

    Each entry is (frequency of a peak of the first stage, largest distance of any
    stage from its own nearest peak). A stage counts as open within one FWHM.
    """
    first, *others = passbands
    start = math.ceil((low_hz - first.centre_hz) / first.fsr_hz)
    stop = math.floor((high_hz - first.centre_hz) / first.fsr_hz)
    found = []
    for order in range(start, stop + 1):
        frequency = first.centre_hz + order * first.fsr_hz
        distances = [stage.distance(frequency) for stage in others]
        if all(distance <= stage.fwhm_hz for distance, stage in zip(distances, others)):
            found.append((frequency, max(distances, default=0.0)))
    return tuple(found)
