"""
Fabry–Perot etalon optics: fields, powers and exact width conversions.

Plane-parallel, plane-wave optics in SI units, with nothing about any apparatus.
Reflectivities and losses are power fractions. ``phase`` is the single-pass phase
φ = 2πνnd·cosθ′/c [rad]; the transmission peaks sit at φ = mπ.

    t = t₁t₂·√τ·e^{iφ} / (1 − ρe^{2iφ})        ρ = √(R₁R₂)·τ
    r = −r₁ + t₁²·r₂·τ·e^{2iφ} / (1 − ρe^{2iφ})
    |t|² = T_peak / (1 + F·sin²φ)              F = 4ρ/(1 − ρ)²

τ is the single-pass power transmission of the spacer. ρ carries all of the width:
unequal mirrors and loss change only the peak.

Outside this model: curved mirrors and transverse modes, stress birefringence,
self-heating by the laser, dispersion of the coatings, and the quantum covariance
of light behind a dispersive filter.

References
  [1] M. Born and E. Wolf, Principles of Optics, 7th ed., section 7.6.
  [2] N. Ismail et al., Opt. Express 24, 16366 (2016), doi:10.1364/OE.24.016366.
Evidence and long-term notes: references/etalon_optics/.
"""
import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "FWHM_MIN_REFLECTIVITY", "MirrorPair", "PowerSplit", "airy", "log_slope",
    "coefficient_from_reflectivity", "reflectivity_from_coefficient",
    "coefficient_from_fwhm", "fwhm_from_coefficient", "finesse",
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
