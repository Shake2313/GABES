"""Backend-only spatial FWM, 85Rb D1, B=0, crossed linear polarization.

Pump along z, polarized along y (the shared quantization axis). Weak fields
are x polarized in the x-z crossing plane. Paraxial scalar envelopes A in
sqrt(W/m²) omit exp(i k·r - i omega t). Neglect the O(theta) longitudinal
weak component and the cos(theta) power correction on a z-normal plane.
A weak array ends in (output arm, incident arm), both (probe, conjugate*).
The conjugate row uses negative diffraction and material signs. Entrance
and exit mean the boundaries of the vapor. All beams use constants.rabi_freq
at equal intensity. Convert coherence with observables.chi_phys using the
D1 dipole and line strength 1/3, conjugating the second row exactly once.

Atoms enter with I_ground/12, or with the incoherent hyperfine populations of
Setup.entry_f3_fraction, which are bracketing boundary states and not a claim
about real cells. Either way: zero weak response, natural decay, half the
excess optical self-width and zero-floor Rb-Rb ground dephasing. No transit
reset. Only the pump detuning receives an explicit -k_p·v. Weak Doppler and
mismatch arise from grating phases on the same path, never an extra factor.
"""

from dataclasses import dataclass, replace
from math import pi
from numbers import Real

import numpy as np

from . import constants
from .fwm_quantum.normalization import optical_carriers
from .fwm_zeeman_response import EMISSION_MODES
from .quantum.contracts import OpticalDetunings, readonly_array

# Pump Rabi frequencies here approach the 361.6 MHz F'=2/F'=3 splitting.
DEFAULT_EMISSION = "global_polarization"


@dataclass(frozen=True)
class _Limits:
    """Frozen thresholds independent of the experimental gain comparisons."""

    trace: float = 1e-10
    hermiticity: float = 1e-10
    min_eigenvalue: float = -1e-9
    pairing: float = 1e-10
    exponential_age: float = 1e-10
    relative_uniform: float = 1e-6
    relative_time_step: float = 1e-5
    relative_boundary_hit: float = 1e-10
    relative_occupancy: float = .02
    mode: float = 1e-10
    power_balance: float = 1e-3
    residual: float = 1e-6
    iterations: int = 100
    log_gain_change: float = .02
    transfer_change: float = .02
    weak_fraction: float = .01
    budget_fraction: float = 1.
    pilot_seconds: int = 600
    pilot_bytes: int = 4 * 1024**3
    pilot_workers: int = 4


LIMITS = _Limits()


def _scalar(value, name, *, positive=False):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not np.isfinite(value) or (positive and value <= 0)):
        raise ValueError(f"invalid {name}")
    return float(value)


def _entry_fraction(value):
    """None selects the thermal entry state, a number the total F=3 population."""
    if value is None:
        return None
    fraction = _scalar(value, "entry F=3 fraction")
    if not 0. <= fraction <= 1.:
        raise ValueError("entry F=3 fraction must be in [0,1]")
    return fraction


def _vector(value, size):
    a = readonly_array(value, real=True)
    if a.shape != (size,):
        raise ValueError(f"expected {size} real coordinates")
    return tuple(float(v) for v in a)


@dataclass(frozen=True)
class Beam:
    """Circular 1/e² waist, signed tilt, axis offset measured at crossing_z_m."""

    waist_m: float
    focus_z_m: float
    crossing_z_m: float
    offset_xy_m: tuple[float, float] = (0., 0.)
    angle_rad: float = 0.

    def __post_init__(self):
        _scalar(self.waist_m, "waist", positive=True)
        _scalar(self.focus_z_m, "focus")
        _scalar(self.crossing_z_m, "crossing")
        object.__setattr__(self, "offset_xy_m", _vector(self.offset_xy_m, 2))
        if abs(_scalar(self.angle_rad, "angle")) >= pi/2:
            raise ValueError("forward paraxial beams required")


@dataclass(frozen=True)
class Cell:
    """Cylinder around z, windows at 0 and length_m, radius_m to its wall."""

    length_m: float
    radius_m: float

    def __post_init__(self):
        _scalar(self.length_m, "length", positive=True)
        _scalar(self.radius_m, "radius", positive=True)

    @property
    def volume_m3(self):
        return pi*self.radius_m**2*self.length_m

    def sampled(self, sample_radius_m=None):
        """A smaller thermal boundary requires explicit radius refinement."""
        if sample_radius_m is None:
            return self
        if _scalar(sample_radius_m, "sample radius", positive=True) > self.radius_m:
            raise ValueError("sampling outside the glass wall")
        return replace(self, radius_m=sample_radius_m)


@dataclass(frozen=True)
class Path:
    """Weight = incoming flux × duration / (number density × support volume).

    For a voxel dV deposit (V/dV) × weight × the whole-chord time mean of
    rho times the voxel indicator. In a slice use area and flux per axial
    length. Do not multiply by residence twice or renormalize missing rays.
    """

    position_m: tuple[float, float, float]
    velocity_m_s: tuple[float, float, float]
    duration_s: float
    weight: float

    def __post_init__(self):
        for name in ("position_m", "velocity_m_s"):
            object.__setattr__(self, name, _vector(getattr(self, name), 3))
        _scalar(self.duration_s, "duration", positive=True)
        if _scalar(self.weight, "weight") < 0:
            raise ValueError("negative occupancy")

    def at(self, time_s):
        t = readonly_array(time_s, real=True)
        if np.any(t < 0) or np.any(t > self.duration_s):
            raise ValueError("time outside the chord")
        return self.position_m + t[..., None]*self.velocity_m_s


@dataclass(frozen=True)
class Setup:
    """Minus Raman branch. seed_power_w is only for local validity checks.

    entry_f3_fraction is the total F=3 population of atoms entering a chord,
    even over its sublevels, with the rest even over F=2. None is thermal.
    emission_mode is that of fwm_zeeman_response.build_model. The default
    global_polarization keeps the coherence that decay passes on from F'=2/F'=3,
    hyperfine_secular drops it.
    """

    temperature_k: float
    detuning_rad_s: float
    delta_rad_s: float
    pump_power_w: float
    seed_power_w: float
    cell: Cell
    pump: Beam
    probe: Beam
    conjugate: Beam
    entry_f3_fraction: float | None = None
    emission_mode: str = DEFAULT_EMISSION

    def __post_init__(self):
        _scalar(self.temperature_k, "temperature", positive=True)
        _scalar(self.detuning_rad_s, "one-photon detuning")
        _scalar(self.delta_rad_s, "two-photon detuning")
        if min(_scalar(self.pump_power_w, "pump"), _scalar(self.seed_power_w, "seed")) < 0:
            raise ValueError("negative power")
        if not isinstance(self.cell, Cell) or not all(
                isinstance(b, Beam) for b in (self.pump, self.probe, self.conjugate)):
            raise TypeError("cell and three beam specifications required")
        if self.pump.angle_rad != 0:
            raise ValueError("z must be the pump direction")
        if self.beat_rad_s >= 0:
            raise ValueError("minus Raman branch requires a negative probe beat")
        _entry_fraction(self.entry_f3_fraction)
        if self.emission_mode not in EMISSION_MODES:
            raise ValueError(f"emission_mode must be one of {EMISSION_MODES}")
        optical_carriers(self.detunings)

    @property
    def detunings(self):
        return OpticalDetunings(self.detuning_rad_s, self.delta_rad_s)

    @property
    def beat_rad_s(self):
        return -constants.OMEGA_HF + self.delta_rad_s

    @property
    def wavelengths_m(self):
        return 2*pi*constants.C_LIGHT / optical_carriers(self.detunings)

    @property
    def wavevectors_rad_m(self):
        angles = [b.angle_rad for b in (self.pump, self.probe, self.conjugate)]
        k = optical_carriers(self.detunings) / constants.C_LIGHT
        return k[:, None]*np.column_stack((np.sin(angles), np.zeros(3), np.cos(angles)))

    def grating_phases(self, positions_m):
        """Multiply rows by these on drive and by their conjugates on readout."""
        r = readonly_array(positions_m, real=True)
        if r.shape[-1:] != (3,):
            raise ValueError("Cartesian coordinates required")
        p, s, c = self.wavevectors_rad_m
        return np.exp(1j*(r @ np.stack((s-p, p-c)).T))


def comparison_setup(label, *, radius_m):
    """Frozen comparisons. Centre focus/crossing and the Kim seed are assumptions.

    Specify the cylinder radius separately. Sim uses the OD-based effective
    temperature (±5 K axis systematic, extra cell uncertainty unknown).
    Gain calibration is disabled and the line-strength residual is unity.
    """
    points = {
        # OPD GHz, internal delta MHz, °C, angle degrees
        "P": (-1.04858, -16., 89., .45),
        "C": (-1.13258, -16., 89., .45),
        "D": (-1.04858, 26., 91., .50),
        "Sim": (.900, 8., 107., .32),
    }
    if label not in points:
        raise ValueError("comparison label must be P, C, D or Sim")
    opd, delta, temp, angle = points[label]
    length, power, wp, ws = ((.0125, .6, 530e-6, 330e-6) if label == "Sim"
                             else (.012, 1., 950e-6, 300e-6))
    mid = length/2
    theta = np.deg2rad(angle)
    return Setup(temp+273.15, 2*pi*opd*1e9, 2*pi*delta*1e6, power, 8e-6,
                 Cell(length, radius_m), Beam(wp, mid, mid),
                 Beam(ws, mid, mid, angle_rad=theta),
                 Beam(ws, mid, mid, angle_rad=-theta))
