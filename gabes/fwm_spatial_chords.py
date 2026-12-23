"""Exact finite-cylinder chord intersections and thermal boundary inflow paths.

Backend-only module for practical FWM stages 1-4 (Node E). Reuses shared
contracts from ``gabes.fwm_spatial_contracts`` (``Cell``, ``Path``) and
``gabes.constants.thermal_speed`` (1D Maxwell velocity std sqrt(k_B T / m)).

Conventions:
- Finite closed cylinder centered on the z axis: x^2 + y^2 <= R^2, 0 <= z <= L.
- ``intersect_cell(cell, position_m, velocity_m_s)`` intersects the full line
  r(t) = position_m + t * velocity_m_s with the cylinder, handling both signs
  of v_z, pure axial chords (v_perp = 0), and grazing/tangent misses cleanly.
- ``cylinder_inflow_paths`` builds a deterministic Maxwell boundary-flux
  ensemble across both end windows (z = 0, z = L) and the cylindrical wall
  (r = R) with exact first-exit durations. Each ``Path.weight`` equals
  ``d_flux * duration / (density * cell.volume_m3)`` so ``sum(weight) -> 1``
  without post-normalization.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from numbers import Real
import operator

import numpy as np
from numpy.polynomial.legendre import leggauss

from . import constants
from .fwm_spatial_contracts import Cell, Path

__all__ = [
    "CylinderPathSet",
    "intersect_cell",
    "cylinder_inflow_paths",
]


def _finite_real(value, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a real scalar")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if positive and result <= 0.0:
        raise ValueError(f"{name} must be positive")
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


def _require_cell(cell: Cell) -> Cell:
    if not isinstance(cell, Cell):
        raise TypeError("cell must be a gabes.fwm_spatial_contracts.Cell instance")
    return cell


def _vec3(value, name: str) -> tuple[float, float, float]:
    arr = np.asarray(value, dtype=float)
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite length-3 real vector")
    return (float(arr[0]), float(arr[1]), float(arr[2]))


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


def intersect_cell(
    cell: Cell,
    position_m,
    velocity_m_s,
) -> tuple[float, float] | None:
    """Intersect full line ``position_m + t * velocity_m_s`` with ``cell``.

    Returns ``(t_enter_s, t_exit_s)`` with ``t_enter_s < t_exit_s`` for every
    positive-length chord, or ``None`` for misses, zero-length tangency, or
    chords lying completely on the exterior boundary outside the cylinder.
    """
    _require_cell(cell)
    x0, y0, z0 = _vec3(position_m, "position_m")
    vx, vy, vz = _vec3(velocity_m_s, "velocity_m_s")
    if vx == 0.0 and vy == 0.0 and vz == 0.0:
        raise ValueError("velocity_m_s must be nonzero")

    r = cell.radius_m
    length = cell.length_m

    # 1. Axial slab 0 <= z0 + vz * t <= L
    if vz == 0.0:
        if z0 < 0.0 or z0 > length:
            return None
        tz_lo, tz_hi = -math.inf, math.inf
    else:
        t0 = -z0 / vz
        t1 = (length - z0) / vz
        if t0 <= t1:
            tz_lo, tz_hi = t0, t1
        else:
            tz_lo, tz_hi = t1, t0

    # 2. Radial cylinder x^2 + y^2 <= R^2: a t^2 + 2 b t + c <= 0
    a = vx * vx + vy * vy
    if a == 0.0:
        # Purely axial chord (v_perp = 0)
        if x0 * x0 + y0 * y0 > r * r:
            return None
        tr_lo, tr_hi = -math.inf, math.inf
    else:
        b = x0 * vx + y0 * vy
        c = x0 * x0 + y0 * y0 - r * r
        disc = b * b - a * c
        if disc <= 0.0:
            # Miss or zero-length tangent touch
            return None
        sqrt_disc = math.sqrt(disc)
        if b == 0.0:
            tr_lo = -sqrt_disc / a
            tr_hi = sqrt_disc / a
        else:
            # Sign-stable quadratic roots to prevent cancellation on grazing chords
            q = -(b + math.copysign(sqrt_disc, b))
            r1 = q / a
            r2 = c / q
            if r1 <= r2:
                tr_lo, tr_hi = r1, r2
            else:
                tr_lo, tr_hi = r2, r1

    t_enter = tz_lo if tz_lo >= tr_lo else tr_lo
    t_exit = tz_hi if tz_hi <= tr_hi else tr_hi
    if not (math.isfinite(t_enter) and math.isfinite(t_exit)) or t_exit <= t_enter:
        return None
    return (t_enter, t_exit)


@dataclass(frozen=True)
class CylinderPathSet:
    """Thermal inflow chord ensemble over a finite cylindrical cell.

    ``sum(p.weight for p in paths)`` approaches 1 without post-normalization.
    """

    paths: tuple[Path, ...]
    cell: Cell
    temperature_k: float
    mass_kg: float
    flux_per_density_m3_s: float
    window_flux_per_density_m3_s: float
    wall_flux_per_density_m3_s: float

    def __iter__(self):
        return iter(self.paths)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index):
        return self.paths[index]

    @property
    def total_weight(self) -> float:
        return float(sum(p.weight for p in self.paths))

    @property
    def volume_m3(self) -> float:
        return self.cell.volume_m3


def cylinder_inflow_paths(
    cell: Cell,
    temperature_k: float,
    *,
    mass_kg: float = constants.MASS_85RB,
    n_window_radius: int = 4,
    n_window_azimuth: int = 4,
    n_wall_z: int = 4,
    n_wall_azimuth: int = 4,
    n_normal_speed: int = 10,
    n_tangent_speed: int = 10,
    n_velocity_azimuth: int = 8,
    speed_cut: float = 6.0,
    include_windows: bool = True,
    include_wall: bool = True,
) -> CylinderPathSet:
    """Build a non-renormalized Maxwell inflow ensemble on a finite cylinder.

    Pass ``cell.sampled(sample_radius_m)`` to separate the sampled thermal
    boundary from the physical glass wall.  No post-normalization is applied:
    ``weight = d_flux * (t_exit - t_enter) / (density * cell.volume_m3)``.
    """
    _require_cell(cell)
    temp = _finite_real(temperature_k, "temperature_k", positive=True)
    mass = _finite_real(mass_kg, "mass_kg", positive=True)
    cut = _finite_real(speed_cut, "speed_cut", positive=True)
    if not isinstance(include_windows, bool) or not isinstance(include_wall, bool):
        raise ValueError("include_windows and include_wall must be booleans")
    if not include_windows and not include_wall:
        raise ValueError("at least one of include_windows or include_wall must be True")

    n_wr = _positive_int(n_window_radius, "n_window_radius")
    n_wa = _positive_int(n_window_azimuth, "n_window_azimuth")
    n_lz = _positive_int(n_wall_z, "n_wall_z")
    n_la = _positive_int(n_wall_azimuth, "n_wall_azimuth")
    n_vn = _positive_int(n_normal_speed, "n_normal_speed")
    n_vt = _positive_int(n_tangent_speed, "n_tangent_speed")
    n_vp = _positive_int(n_velocity_azimuth, "n_velocity_azimuth")

    r_cell = cell.radius_m
    l_cell = cell.length_m
    volume = cell.volume_m3

    # constants.thermal_speed ALREADY returns 1D sigma = sqrt(k_B T / m).
    sigma = float(constants.thermal_speed(temp, mass, sqrt=math.sqrt))

    # Normal incoming speed u_n = v_n / sigma > 0:
    # flux factor = (sigma / sqrt(2 pi)) * u_n * exp(-u_n^2 / 2) du_n
    u_n, w_un = _gl_interval(n_vn, 0.0, cut)
    v_n = sigma * u_n
    flux_n = (sigma / math.sqrt(2.0 * math.pi)) * u_n * np.exp(-0.5 * u_n * u_n) * w_un

    # 2D tangential velocity (u_t, phi_v): u_t * exp(-u_t^2 / 2) du_t * dphi / (2 pi)
    u_t, w_ut = _gl_interval(n_vt, 0.0, cut)
    v_t = sigma * u_t
    pdf_t = u_t * np.exp(-0.5 * u_t * u_t) * w_ut

    phi_v = (2.0 * math.pi) * (np.arange(n_vp, dtype=float) + 0.5) / n_vp
    cos_pv = np.cos(phi_v)
    sin_pv = np.sin(phi_v)
    w_pv = 1.0 / n_vp

    paths: list[Path] = []
    window_flux = 0.0
    wall_flux = 0.0

    # --- End windows: z = 0 (vz > 0) and z = L (vz < 0) ---
    if include_windows:
        s_nodes, w_s = _gl_interval(n_wr, 0.0, 1.0)
        r_nodes = r_cell * np.sqrt(s_nodes)
        area_win = math.pi * r_cell * r_cell
        theta_w = (2.0 * math.pi) * (np.arange(n_wa, dtype=float) + 0.5) / n_wa
        w_theta_w = 1.0 / n_wa

        for z_face, vz_sign in ((0.0, 1.0), (l_cell, -1.0)):
            for ir in range(n_wr):
                rr = float(r_nodes[ir])
                da_r = area_win * float(w_s[ir]) * w_theta_w
                for it in range(n_wa):
                    th = float(theta_w[it])
                    pos0 = (rr * math.cos(th), rr * math.sin(th), z_face)
                    for ivn in range(n_vn):
                        vn_val = float(v_n[ivn])
                        fn_val = da_r * float(flux_n[ivn])
                        vz_val = vz_sign * vn_val
                        for ivt in range(n_vt):
                            vt_val = float(v_t[ivt])
                            ft_val = fn_val * float(pdf_t[ivt]) * w_pv
                            for ipv in range(n_vp):
                                vx_val = vt_val * float(cos_pv[ipv])
                                vy_val = vt_val * float(sin_pv[ipv])
                                vel = (vx_val, vy_val, vz_val)
                                hit = intersect_cell(cell, pos0, vel)
                                if hit is None:
                                    continue
                                t_enter, t_exit = hit
                                dur = t_exit - t_enter
                                start = (
                                    pos0[0] + t_enter * vx_val,
                                    pos0[1] + t_enter * vy_val,
                                    pos0[2] + t_enter * vz_val,
                                )
                                window_flux += ft_val
                                paths.append(
                                    Path(
                                        position_m=start,
                                        velocity_m_s=vel,
                                        duration_s=dur,
                                        weight=ft_val * dur / volume,
                                    )
                                )

    # --- Cylindrical wall: r = R, z in [0, L] ---
    if include_wall:
        z_nodes, w_z = _gl_interval(n_lz, 0.0, l_cell)
        theta_l = (2.0 * math.pi) * (np.arange(n_la, dtype=float) + 0.5) / n_la
        dtheta_l = (2.0 * math.pi) / n_la

        for iz in range(n_lz):
            zz = float(z_nodes[iz])
            da_z = r_cell * dtheta_l * float(w_z[iz])
            for it in range(n_la):
                th = float(theta_l[it])
                ct = math.cos(th)
                st = math.sin(th)
                pos0 = (r_cell * ct, r_cell * st, zz)
                # Inward normal = (-ct, -st, 0), tangent phi = (-st, ct, 0), axial = (0, 0, 1)
                for ivn in range(n_vn):
                    vn_val = float(v_n[ivn])
                    fn_val = da_z * float(flux_n[ivn])
                    for ivt in range(n_vt):
                        vt_val = float(v_t[ivt])
                        ft_val = fn_val * float(pdf_t[ivt]) * w_pv
                        for ipv in range(n_vp):
                            v_phi = vt_val * float(cos_pv[ipv])
                            vz_val = vt_val * float(sin_pv[ipv])
                            vx_val = -vn_val * ct - v_phi * st
                            vy_val = -vn_val * st + v_phi * ct
                            vel = (vx_val, vy_val, vz_val)
                            hit = intersect_cell(cell, pos0, vel)
                            if hit is None:
                                continue
                            t_enter, t_exit = hit
                            dur = t_exit - t_enter
                            start = (
                                pos0[0] + t_enter * vx_val,
                                pos0[1] + t_enter * vy_val,
                                pos0[2] + t_enter * vz_val,
                            )
                            wall_flux += ft_val
                            paths.append(
                                Path(
                                    position_m=start,
                                    velocity_m_s=vel,
                                    duration_s=dur,
                                    weight=ft_val * dur / volume,
                                )
                            )

    return CylinderPathSet(
        paths=tuple(paths),
        cell=cell,
        temperature_k=temp,
        mass_kg=mass,
        flux_per_density_m3_s=window_flux + wall_flux,
        window_flux_per_density_m3_s=window_flux,
        wall_flux_per_density_m3_s=wall_flux,
    )
