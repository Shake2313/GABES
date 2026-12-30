"""Gaussian beam geometry, analytic envelopes, and transverse thermal path ensembles.

Backend-only module for practical FWM stages 1-4 (Node B). Reuses the shared
contracts from ``gabes.fwm_spatial_contracts``, ``gabes.beam.peak_intensity``,
``gabes.paraxial.ParaxialGrid``, and ``gabes.constants.thermal_speed``.

Conventions (matching ``gabes.fwm_spatial_contracts`` and ``gabes.paraxial``):
- Circular 1/e^2 intensity radius in the z-normal plane for all tilted beams.
- Complex scalar envelope A in sqrt(W/m^2) with carrier exp(i k·r - i omega t)
  removed (includes beam radius w(z), wavefront curvature +i k r^2 / (2 R(z)),
  and Gouy phase -i psi(z); excludes the plane carrier and tilt ramp).
- ``transverse_crossing_paths`` builds a non-renormalized Maxwell boundary-flux
  quadrature on a circular support disk of radius ``impact_cut * ref_radius``
  centered on ``beam_axis_xy(beam, z_m)``. Each ``Path.weight`` equals
  ``d_flux * duration / (density * support_area_m2)`` so ``sum(weight) -> 1``
  without post-normalization.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
import math
from numbers import Real
import operator

import numpy as np
from numpy.polynomial.legendre import leggauss

from . import constants
from .beam import peak_intensity
from .fwm_spatial_contracts import Beam, Path
from .paraxial import ParaxialGrid

__all__ = [
    "BeamParameters",
    "RotationGroup",
    "TransversePathSet",
    "beam_axis_xy",
    "beam_parameters",
    "beam_radius_m",
    "beam_field",
    "sample_beam_envelope",
    "transverse_crossing_paths",
]


def _finite_real(value, name: str, *, positive: bool = False, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a real scalar")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if positive and result <= 0.0:
        raise ValueError(f"{name} must be positive")
    if nonnegative and result < 0.0:
        raise ValueError(f"{name} must be nonnegative")
    return result


def _positive_int(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer")
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if result < 1:
        raise ValueError(f"{name} must be a positive integer")
    return result


def _require_beam(beam: Beam) -> Beam:
    if not isinstance(beam, Beam):
        raise TypeError("beam must be a gabes.fwm_spatial_contracts.Beam instance")
    return beam


def _require_grid(grid: ParaxialGrid) -> ParaxialGrid:
    if not isinstance(grid, ParaxialGrid):
        raise TypeError("grid must be a gabes.paraxial.ParaxialGrid instance")
    return grid


@lru_cache(maxsize=64)
def _gl_interval(n: int, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = leggauss(n)
    half = 0.5 * (hi - lo)
    mid = 0.5 * (hi + lo)
    x = mid + half * nodes
    w = half * weights
    x.setflags(write=False)
    w.setflags(write=False)
    return x, w


def _transverse_speed_rule(n: int, cut: float, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Speeds and unnormalized Rayleigh weights in a two-dimensional velocity plane.

    The plane is transverse to the beam or tangent to the cell surface.
    The caller supplies the crossing flux and residence time.
    """
    u, w = _gl_interval(n, 0.0, cut)
    return sigma * u, u * np.exp(-0.5 * u * u) * w


@dataclass(frozen=True)
class BeamParameters:
    """Analytic Gaussian beam parameters evaluated at longitudinal plane ``z_m``."""

    z_m: float
    axis_xy_m: tuple[float, float]
    waist_m: float
    rayleigh_range_m: float
    radius_m: float
    inv_curvature_m_inv: float
    curvature_radius_m: float
    gouy_phase_rad: float


def beam_axis_xy(beam: Beam, z_m: float) -> tuple[float, float]:
    """Axis transverse coordinates ``(x(z), y(z))`` [m] in the lab frame."""
    _require_beam(beam)
    z = _finite_real(z_m, "z_m")
    ox, oy = beam.offset_xy_m
    return (ox + (z - beam.crossing_z_m) * math.tan(beam.angle_rad), oy)


def beam_parameters(beam: Beam, z_m: float, wavelength_m: float) -> BeamParameters:
    """Evaluate Gaussian radius, curvature and Gouy phase at plane ``z_m``."""
    _require_beam(beam)
    z = _finite_real(z_m, "z_m")
    wl = _finite_real(wavelength_m, "wavelength_m", positive=True)
    axis_xy = beam_axis_xy(beam, z)
    w0 = beam.waist_m
    z_r = math.pi * w0 * w0 / wl
    dz = z - beam.focus_z_m
    w_z = w0 * math.hypot(1.0, dz / z_r)
    inv_r = dz / (dz * dz + z_r * z_r)
    r_curv = math.inf if dz == 0.0 else 1.0 / inv_r
    gouy = math.atan2(dz, z_r)
    return BeamParameters(
        z_m=z,
        axis_xy_m=axis_xy,
        waist_m=w0,
        rayleigh_range_m=z_r,
        radius_m=w_z,
        inv_curvature_m_inv=inv_r,
        curvature_radius_m=r_curv,
        gouy_phase_rad=gouy,
    )


def beam_radius_m(beam: Beam, z_m: float, wavelength_m: float) -> float:
    """1/e^2 intensity radius w(z) [m] at plane ``z_m``."""
    return beam_parameters(beam, z_m, wavelength_m).radius_m


def _eval_envelope(params: BeamParameters, r2_m2: np.ndarray, wavelength_m: float,
                   power_w: float) -> np.ndarray:
    k = 2.0 * math.pi / wavelength_m
    amp0 = math.sqrt(float(peak_intensity(power_w, params.radius_m)))
    inv_w2 = 1.0 / (params.radius_m * params.radius_m)
    phase_curv = 0.5 * k * params.inv_curvature_m_inv
    return amp0 * np.exp((-inv_w2 + 1j * phase_curv) * r2_m2 - 1j * params.gouy_phase_rad)


def beam_field(beam: Beam, grid: ParaxialGrid, z_m: float, wavelength_m: float,
               power_w: float = 1.0) -> np.ndarray:
    """Complex analytic Gaussian envelope on ``ParaxialGrid``, shape ``(ny, nx)``.

    Includes radius w(z), curvature +i k r^2 / (2 R(z)) and Gouy phase -i psi(z);
    excludes the plane-wave carrier exp(i k·r - i omega t) and tilt ramp.
    """
    _require_beam(beam)
    _require_grid(grid)
    wl = _finite_real(wavelength_m, "wavelength_m", positive=True)
    pw = _finite_real(power_w, "power_w", nonnegative=True)
    params = beam_parameters(beam, z_m, wl)
    xc, yc = params.axis_xy_m
    dx = grid.x_m[None, :] - xc
    dy = grid.y_m[:, None] - yc
    r2 = dx * dx + dy * dy
    return _eval_envelope(params, r2, wl, pw)


def sample_beam_envelope(beam: Beam, positions_m, wavelength_m: float,
                         power_w: float = 1.0) -> np.ndarray:
    """Evaluate the same analytic envelope at Cartesian positions ``(..., 3)``."""
    _require_beam(beam)
    wl = _finite_real(wavelength_m, "wavelength_m", positive=True)
    pw = _finite_real(power_w, "power_w", nonnegative=True)
    pos = np.asarray(positions_m, dtype=float)
    if pos.ndim < 1 or pos.shape[-1] != 3 or not np.all(np.isfinite(pos)):
        raise ValueError("positions_m must be finite Cartesian coordinates with shape (..., 3)")
    out_shape = pos.shape[:-1]
    flat = pos.reshape(-1, 3)
    x = flat[:, 0]
    y = flat[:, 1]
    z = flat[:, 2]

    w0 = beam.waist_m
    z_r = math.pi * w0 * w0 / wl
    dz = z - beam.focus_z_m
    w_z = w0 * np.hypot(1.0, dz / z_r)
    inv_r = dz / (dz * dz + z_r * z_r)
    gouy = np.arctan2(dz, z_r)
    ox, oy = beam.offset_xy_m
    xc = ox + (z - beam.crossing_z_m) * math.tan(beam.angle_rad)
    r2 = (x - xc) ** 2 + (y - oy) ** 2

    k = 2.0 * math.pi / wl
    amp0 = np.sqrt(peak_intensity(pw, w_z))
    env = amp0 * np.exp((-1.0 / (w_z * w_z) + 0.5j * k * inv_r) * r2 - 1j * gouy)
    return env.reshape(out_shape)


@dataclass(frozen=True)
class RotationGroup(Sequence[Path]):
    """One full-weight chord and K azimuths about the cell axis.

    Indexing returns a physical path of weight base.weight/K. The base
    carries the whole measure for a rotationally invariant pump. All
    members share its axial velocity, radius history and z-face hits.
    Pixel-face hits depend on azimuth.
    """

    base: Path
    rotations: int

    def __post_init__(self):
        if not isinstance(self.base, Path):
            raise TypeError("base must be a Path")
        object.__setattr__(self, "rotations", _positive_int(self.rotations, "rotations"))

    def __len__(self):
        return self.rotations

    def __getitem__(self, i):
        if isinstance(i, slice):
            return tuple(self[j] for j in range(*i.indices(len(self))))
        j = range(len(self))[i]
        if self.rotations == 1:
            return self.base
        angle = 2*math.pi*j/self.rotations
        c, s = math.cos(angle), math.sin(angle)

        def rotate(vector):
            x, y, z = vector
            return c*x-s*y, s*x+c*y, z

        p = self.base
        return Path(rotate(p.position_m), rotate(p.velocity_m_s),
                    p.duration_s, p.weight/self.rotations)


@dataclass(frozen=True)
class TransversePathSet:
    """Thermal crossing paths on a circular z-slice disk with explicit support area.

    ``sum(p.weight for p in paths)`` approaches 1 without post-normalization.
    """

    paths: tuple[Path, ...]
    z_m: float
    center_xy_m: tuple[float, float]
    support_radius_m: float
    support_area_m2: float
    temperature_k: float
    mass_kg: float
    flux_per_density_length_m2_s: float

    def __iter__(self):
        return iter(self.paths)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index):
        return self.paths[index]

    @property
    def total_weight(self) -> float:
        return float(sum(p.weight for p in self.paths))


def transverse_crossing_paths(
    beam: Beam,
    temperature_k: float,
    *,
    mass_kg: float = constants.MASS_85RB,
    z_m: float = 0.0,
    n_impact: int = 12,
    n_speed: int = 16,
    n_axial: int = 24,
    n_azimuth: int = 8,
    impact_cut: float = 4.0,
    speed_cut: float = 8.0,
    axial_cut: float = 6.0,
    wavelength_m: float | None = None,
) -> TransversePathSet:
    """Build a non-renormalized Maxwell boundary-flux ensemble on a z-slice disk.

    The circular support disk has radius ``R_s = impact_cut * ref_radius``
    centered at ``beam_axis_xy(beam, z_m)``, where ``ref_radius`` is
    ``beam.waist_m`` (or ``beam_radius_m(beam, z_m, wavelength_m)`` when
    ``wavelength_m`` is given).  Each path weight is
    ``d_flux * duration_s / (density * support_area_m2)``.
    """
    _require_beam(beam)
    temp = _finite_real(temperature_k, "temperature_k", positive=True)
    mass = _finite_real(mass_kg, "mass_kg", positive=True)
    z = _finite_real(z_m, "z_m")
    n_b = _positive_int(n_impact, "n_impact")
    n_v = _positive_int(n_speed, "n_speed")
    n_z = _positive_int(n_axial, "n_axial")
    n_phi = _positive_int(n_azimuth, "n_azimuth")
    b_cut = _finite_real(impact_cut, "impact_cut", positive=True)
    v_cut = _finite_real(speed_cut, "speed_cut", positive=True)
    z_cut = _finite_real(axial_cut, "axial_cut", positive=True)

    if wavelength_m is None:
        ref_radius = beam.waist_m
    else:
        ref_radius = beam_radius_m(beam, z, wavelength_m)

    center_xy = beam_axis_xy(beam, z)
    xc, yc = center_xy
    r_sup = b_cut * ref_radius
    area_sup = math.pi * r_sup * r_sup

    # 1D thermal velocity standard deviation sqrt(k_B T / m).
    sigma = float(constants.thermal_speed(temp, mass, sqrt=math.sqrt))

    # Impact angle alpha in (-pi/2, pi/2): b = R_s sin(alpha), db = R_s cos(alpha) dalpha,
    # chord length L(b) = 2 R_s cos(alpha) > 0 strictly at every interior GL node.
    alpha, w_alpha = _gl_interval(n_b, -0.5 * math.pi, 0.5 * math.pi)
    sin_a = np.sin(alpha)
    cos_a = np.cos(alpha)
    b_nodes = r_sup * sin_a
    db_weights = r_sup * cos_a * w_alpha
    chord_len = 2.0 * r_sup * cos_a

    # Transverse speed u_perp = v_perp / sigma in (0, speed_cut).
    v_perp, pdf_perp = _transverse_speed_rule(n_v, v_cut, sigma)

    # Axial velocity u_z = v_z / sigma in (-axial_cut, +axial_cut).
    u_z, w_u_z = _gl_interval(n_z, -z_cut, z_cut)
    v_z = sigma * u_z
    pdf_z = (np.exp(-0.5 * u_z * u_z) / math.sqrt(2.0 * math.pi)) * w_u_z

    # Transverse azimuth phi uniformly spaced over [0, 2 pi).
    phi_weight = 1.0 / n_phi
    phis = (2.0 * math.pi) * (np.arange(n_phi, dtype=float) + 0.5) / n_phi
    cos_phi = np.cos(phis)
    sin_phi = np.sin(phis)

    paths: list[Path] = []
    total_flux = 0.0
    for ip in range(n_phi):
        cp = float(cos_phi[ip])
        sp = float(sin_phi[ip])
        # e_par = (cp, sp), e_perp = (-sp, cp)
        ex, ey = cp, sp
        px, py = -sp, cp
        for ib in range(n_b):
            b = float(b_nodes[ib])
            db = float(db_weights[ib])
            length = float(chord_len[ib])
            sx = xc + b * px - 0.5 * length * ex
            sy = yc + b * py - 0.5 * length * ey
            start_pos = (sx, sy, z)
            for iv in range(n_v):
                vp = float(v_perp[iv])
                wp = float(pdf_perp[iv])
                duration = length / vp
                vx = vp * ex
                vy = vp * ey
                flux_perp = vp * db * phi_weight * wp
                for iz in range(n_z):
                    wz = float(pdf_z[iz])
                    d_flux = flux_perp * wz
                    total_flux += d_flux
                    weight = d_flux * duration / area_sup
                    paths.append(
                        Path(
                            position_m=start_pos,
                            velocity_m_s=(vx, vy, float(v_z[iz])),
                            duration_s=duration,
                            weight=weight,
                        )
                    )

    return TransversePathSet(
        paths=tuple(paths),
        z_m=z,
        center_xy_m=center_xy,
        support_radius_m=r_sup,
        support_area_m2=area_sup,
        temperature_k=temp,
        mass_kg=mass,
        flux_per_density_length_m2_s=total_flux,
    )
