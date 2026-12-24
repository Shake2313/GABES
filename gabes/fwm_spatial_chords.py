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

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
import math
from numbers import Real
import operator
import warnings

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import betaincc, betainccinv, betaincinv, erf, ndtr, ndtri
from scipy.stats import qmc

from . import constants
from .fwm_spatial_beams import RotationGroup
from .fwm_spatial_contracts import Cell, Path

__all__ = [
    "AxialVelocityMixture",
    "CylinderPathSet",
    "intersect_cell",
    "cylinder_inflow_paths",
    "cylinder_importance_paths",
    "cylinder_lattice_paths",
    "core_velocity_moments",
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
class _RotatedPaths(Sequence[Path]):
    """Flat traversal for existing solvers, grouped access for shared solves."""

    bases: tuple[Path, ...]
    rotations: int

    @property
    def groups(self):
        return (RotationGroup(p, self.rotations) for p in self.bases)

    def __len__(self):
        return len(self.bases)*self.rotations

    def __iter__(self):
        for group in self.groups:
            yield from group

    def __getitem__(self, i):
        if isinstance(i, slice):
            return tuple(self[j] for j in range(*i.indices(len(self))))
        row, col = divmod(range(len(self))[i], self.rotations)
        return RotationGroup(self.bases[row], self.rotations)[col]


@dataclass(frozen=True)
class CylinderPathSet:
    """Thermal inflow chord ensemble over a finite cylindrical cell.

    ``sum(p.weight for p in paths)`` approaches 1 without post-normalization.
    """

    paths: tuple[Path, ...] | _RotatedPaths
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
    def rotations(self):
        return self.paths.rotations if isinstance(self.paths, _RotatedPaths) else 1

    @property
    def groups(self):
        """Iterate over independent pump histories, retaining the K weak drives."""
        if isinstance(self.paths, _RotatedPaths):
            return self.paths.groups
        return (RotationGroup(p, 1) for p in self.paths)

    @property
    def total_weight(self) -> float:
        paths = self.paths.bases if isinstance(self.paths, _RotatedPaths) else self.paths
        return float(sum(p.weight for p in paths))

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


def _nonneg_int(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a non-negative integer")
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a non-negative integer") from exc
    if result < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return result


def _invert_impact_mixture_cdf(
    u: np.ndarray,
    radius_m: float,
    core_radii_m: tuple[float, ...],
    core_probs: tuple[float, ...],
    bg_fraction: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Invert symmetric impact-parameter CDF on ``(-R, R)`` and return ``(b, q_b)``.

    Proposal density:
        q_b(b) = bg_fraction * 2 sqrt(R^2 - b^2) / (pi R^2)
                 + sum_k core_probs[k] * exp(-b^2 / (2 a_k^2))
                   / (sqrt(2 pi) a_k erf(R / (sqrt(2) a_k)))
    where ``bg_fraction + sum(core_probs) == 1``.
    """
    sgn = np.where(u >= 0.5, 1.0, -1.0)
    target = np.abs(2.0 * u - 1.0)

    if not core_radii_m:
        # Pure background semicircle density on [-R, R].
        t = target.copy()
        lo = np.zeros_like(target)
        hi = np.ones_like(target)
        two_over_pi = 2.0 / math.pi
        four_over_pi = 4.0 / math.pi
        for _ in range(24):
            sq = np.sqrt(np.maximum(1.0 - t * t, 0.0))
            f_val = two_over_pi * (t * sq + np.arcsin(np.clip(t, 0.0, 1.0)))
            fp_val = four_over_pi * sq
            err = f_val - target
            lo = np.where(err < 0.0, t, lo)
            hi = np.where(err > 0.0, t, hi)
            t_new = t - err / np.maximum(fp_val, 1e-30)
            t = np.where((t_new <= lo) | (t_new >= hi), 0.5 * (lo + hi), t_new)
            if float(np.max(np.abs(err))) < 1e-14:
                break
        t = np.clip(t, 0.0, 1.0 - 1e-15)
        b = sgn * radius_m * t
        qb = (2.0 * np.sqrt(np.maximum(radius_m * radius_m - b * b, 0.0))) / (
            math.pi * radius_m * radius_m
        )
        return b, qb

    c_vals = np.array([radius_m / (math.sqrt(2.0) * a) for a in core_radii_m], dtype=float)
    p_vals = np.array(core_probs, dtype=float)
    small_c = c_vals < 1e-6
    erf_c = np.where(small_c, 1.0, erf(c_vals))

    t = target.copy()
    lo = np.zeros_like(target)
    hi = np.ones_like(target)
    two_over_pi = 2.0 / math.pi
    four_over_pi = 4.0 / math.pi
    two_over_sqrtpi = 2.0 / math.sqrt(math.pi)

    for _ in range(24):
        sq = np.sqrt(np.maximum(1.0 - t * t, 0.0))
        f_val = bg_fraction * two_over_pi * (t * sq + np.arcsin(np.clip(t, 0.0, 1.0)))
        fp_val = bg_fraction * four_over_pi * sq
        if np.any(~small_c):
            c_act = c_vals[~small_c]
            p_act = p_vals[~small_c]
            e_act = erf_c[~small_c]
            ct = t[:, None] * c_act[None, :]
            f_val = f_val + np.sum(p_act[None, :] * erf(ct) / e_act[None, :], axis=1)
            fp_val = fp_val + np.sum(
                p_act[None, :] * (two_over_sqrtpi * c_act[None, :] / e_act[None, :])
                * np.exp(-ct * ct),
                axis=1,
            )
        if np.any(small_c):
            p_sm = float(np.sum(p_vals[small_c]))
            f_val = f_val + p_sm * t
            fp_val = fp_val + p_sm
        err = f_val - target
        lo = np.where(err < 0.0, t, lo)
        hi = np.where(err > 0.0, t, hi)
        t_new = t - err / np.maximum(fp_val, 1e-30)
        t = np.where((t_new <= lo) | (t_new >= hi), 0.5 * (lo + hi), t_new)
        if float(np.max(np.abs(err))) < 1e-14:
            break

    t = np.clip(t, 0.0, 1.0 - 1e-15)
    b = sgn * radius_m * t
    half_chord = np.sqrt(np.maximum(radius_m * radius_m - b * b, 0.0))
    qb = bg_fraction * (2.0 * half_chord) / (math.pi * radius_m * radius_m)
    inv_2r = 0.5 / radius_m
    for a, pk, ck, ec, is_sm in zip(core_radii_m, core_probs, c_vals, erf_c, small_c):
        if is_sm:
            qb = qb + pk * inv_2r
        else:
            qb = qb + pk * np.exp(-0.5 * (b / a) ** 2) / (
                math.sqrt(2.0 * math.pi) * a * float(ec)
            )
    return b, qb


def _as_real_tuple(value, name: str, *, positive: bool = False) -> tuple[float, ...]:
    if isinstance(value, (bool, np.bool_, str, bytes)):
        raise ValueError(f"{name} must be a real scalar or sequence")
    if isinstance(value, Real):
        return (_finite_real(value, name, positive=positive),)
    try:
        raw = tuple(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a real scalar or sequence") from exc
    return tuple(_finite_real(v, f"{name}[{i}]", positive=positive) for i, v in enumerate(raw))


@dataclass(frozen=True)
class AxialVelocityMixture:
    """Maxwell + truncated-Lorentzian proposal for axial velocity ``v_z``.

    Caller supplies resonant velocities (m/s), HWHM widths (m/s), and optional
    transverse linear shift slopes (dimensionless, e.g. ``-k_x / k_z``), keeping
    this module free of atomic physics.
    """

    centers_m_s: tuple[float, ...]
    widths_m_s: tuple[float, ...]
    maxwell_fraction: float = 0.5
    component_weights: tuple[float, ...] | None = None
    vx_slopes: tuple[float, ...] | None = None
    vy_slopes: tuple[float, ...] | None = None
    lorentz_cutoff_sigma: float = 6.0

    def __post_init__(self) -> None:
        m_frac = _finite_real(self.maxwell_fraction, "maxwell_fraction", positive=True)
        if m_frac > 1.0:
            raise ValueError("maxwell_fraction must be in (0, 1]")
        cut = _finite_real(self.lorentz_cutoff_sigma, "lorentz_cutoff_sigma", positive=True)

        centers = _as_real_tuple(self.centers_m_s, "centers_m_s", positive=False)
        n_comp = len(centers)
        if m_frac < 1.0 and n_comp < 1:
            raise ValueError("centers_m_s must be non-empty when maxwell_fraction < 1.0")

        if isinstance(self.widths_m_s, Real) and not isinstance(self.widths_m_s, (bool, np.bool_)):
            w_val = _finite_real(self.widths_m_s, "widths_m_s", positive=True)
            widths = tuple(w_val for _ in range(n_comp))
        else:
            widths = _as_real_tuple(self.widths_m_s, "widths_m_s", positive=True)
            if len(widths) != n_comp:
                raise ValueError("widths_m_s must match centers_m_s length")

        comp_w: tuple[float, ...] | None
        if self.component_weights is None:
            comp_w = None
        else:
            if isinstance(self.component_weights, (bool, np.bool_, Real, str, bytes)):
                raise ValueError("component_weights must be a sequence of positive reals")
            comp_w = _as_real_tuple(self.component_weights, "component_weights", positive=True)
            if len(comp_w) != n_comp:
                raise ValueError("component_weights must match centers_m_s length")
            if n_comp > 0 and abs(sum(comp_w) - 1.0) > 1e-9:
                raise ValueError("component_weights must sum to 1")

        def _parse_slopes(val, name: str) -> tuple[float, ...] | None:
            if val is None:
                return None
            if isinstance(val, Real) and not isinstance(val, (bool, np.bool_)):
                sv = _finite_real(val, name, positive=False)
                return tuple(sv for _ in range(n_comp))
            parsed = _as_real_tuple(val, name, positive=False)
            if len(parsed) != n_comp:
                raise ValueError(f"{name} must match centers_m_s length")
            return parsed

        object.__setattr__(self, "centers_m_s", centers)
        object.__setattr__(self, "widths_m_s", widths)
        object.__setattr__(self, "maxwell_fraction", m_frac)
        object.__setattr__(self, "component_weights", comp_w)
        object.__setattr__(self, "vx_slopes", _parse_slopes(self.vx_slopes, "vx_slopes"))
        object.__setattr__(self, "vy_slopes", _parse_slopes(self.vy_slopes, "vy_slopes"))
        object.__setattr__(self, "lorentz_cutoff_sigma", cut)


def _atan_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cancellation-free ``arctan(a) - arctan(b)``."""
    same = (a * b) > 0.0
    return np.where(same, np.arctan((a - b) / (1.0 + a * b)), np.arctan(a) - np.arctan(b))


def _sample_axial_velocity_mixture(
    u: np.ndarray,
    sigma: float,
    vx: np.ndarray,
    vy: np.ndarray,
    mixture: AxialVelocityMixture,
) -> tuple[np.ndarray, np.ndarray]:
    """Invert mixture CDF on ``u`` and return ``(v_z, f_Maxwell / q)``."""
    m_frac = mixture.maxwell_fraction
    if m_frac == 1.0 or not mixture.centers_m_s:
        return sigma * ndtri(u), np.ones_like(u, dtype=float)

    n = len(u)
    n_comp = len(mixture.centers_m_s)
    c0 = np.asarray(mixture.centers_m_s, dtype=float)[None, :]
    widths = np.asarray(mixture.widths_m_s, dtype=float)
    centers = np.broadcast_to(c0, (n, n_comp)).copy()
    if mixture.vx_slopes is not None:
        sx = np.asarray(mixture.vx_slopes, dtype=float)[None, :]
        centers = centers + vx[:, None] * sx
    if mixture.vy_slopes is not None:
        sy = np.asarray(mixture.vy_slopes, dtype=float)[None, :]
        centers = centers + vy[:, None] * sy

    if mixture.component_weights is None:
        log_s = -0.5 * (centers / sigma) ** 2
        log_s = log_s - np.max(log_s, axis=1, keepdims=True)
        raw_s = np.exp(log_s)
        shares = raw_s / np.sum(raw_s, axis=1, keepdims=True)
    else:
        shares = np.broadcast_to(
            np.asarray(mixture.component_weights, dtype=float)[None, :], (n, n_comp)
        )

    v_cut = mixture.lorentz_cutoff_sigma * sigma
    a_lo = (-v_cut - centers) / widths[None, :]
    a_hi = (v_cut - centers) / widths[None, :]
    norm_atan = _atan_diff(a_hi, a_lo)

    p_tail = m_frac * float(ndtr(-mixture.lorentz_cutoff_sigma))
    vz = np.empty(n, dtype=float)
    w_vz = np.empty(n, dtype=float)

    left = u <= p_tail
    right = u >= (1.0 - p_tail)
    mid = ~(left | right)

    if np.any(left):
        vz[left] = sigma * ndtri(u[left] / m_frac)
        w_vz[left] = 1.0 / m_frac
    if np.any(right):
        vz[right] = sigma * ndtri(1.0 - (1.0 - u[right]) / m_frac)
        w_vz[right] = 1.0 / m_frac

    if np.any(mid):
        um = u[mid]
        cm = centers[mid]
        sm = shares[mid]
        alo_m = a_lo[mid]
        norm_m = norm_atan[mid]
        m_n = len(um)

        lo = np.full(m_n, -v_cut, dtype=float)
        hi = np.full(m_n, v_cut, dtype=float)
        v = np.clip(sigma * ndtri(um), -v_cut * (1.0 - 1e-12), v_cut * (1.0 - 1e-12))
        inv_sqrt2pi_s = 1.0 / (math.sqrt(2.0 * math.pi) * sigma)
        lor_pref = (1.0 - m_frac) * sm / (widths[None, :] * norm_m)

        for _ in range(64):
            fm = m_frac * ndtr(v / sigma)
            av = (v[:, None] - cm) / widths[None, :]
            fl = (1.0 - m_frac) * np.sum(sm * (_atan_diff(av, alo_m) / norm_m), axis=1)
            err = (fm + fl) - um
            lo = np.where(err < 0.0, v, lo)
            hi = np.where(err > 0.0, v, hi)
            if float(np.max(np.abs(err))) < 1e-14 and float(np.max(hi - lo)) <= 1e-12 * sigma:
                break
            q_max = m_frac * inv_sqrt2pi_s * np.exp(-0.5 * (v / sigma) ** 2)
            q_lor = np.sum(lor_pref / (1.0 + av * av), axis=1)
            q = q_max + q_lor
            v_new = v - err / np.maximum(q, 1e-300)
            v = np.where((v_new <= lo) | (v_new >= hi), 0.5 * (lo + hi), v_new)

        av = (v[:, None] - cm) / widths[None, :]
        f_max = inv_sqrt2pi_s * np.exp(-0.5 * (v / sigma) ** 2)
        q_lor = np.sum(lor_pref / (1.0 + av * av), axis=1)
        q = m_frac * f_max + q_lor
        vz[mid] = v
        w_vz[mid] = f_max / q

    return vz, w_vz


def _strata_counts(strata, paths, antithetic, split_axis):
    try:
        counts = tuple(_positive_int(n, "strata") for n in strata)
    except TypeError as exc:
        raise ValueError("strata must contain three positive counts") from exc
    if len(counts) != 3:
        raise ValueError("strata must contain three positive counts")
    if paths is not None and _positive_int(paths, "paths") != math.prod(counts):
        raise ValueError("paths must equal the product of strata")
    if antithetic or split_axis not in (None, 2, 3):
        raise ValueError("strata require unpaired draws and unsplit b, z and vz")
    return counts


def _stratify(u, counts, seed):
    """Tile the proposal CDFs, preserving a scrambled digital net when possible."""
    n = len(u)
    if all(k & (k-1) == 0 for k in counts):
        # Leading Sobol dimensions have the best low-dimensional projections.
        # A digital scramble permutes dyadic bins, so whether they tile is
        # independent of the jitter. Some anisotropic nets miss half the bins.
        for order in ((1, 0, 3, 4, 2), (0, 1, 3, 4, 2)):
            points = u[:, order]
            bins = (points[:, (0, 4, 1)]*counts).astype(np.intp)
            ids = np.ravel_multi_index(bins.T, counts)
            if np.all(np.bincount(ids, minlength=n) == 1):
                return points
    # For arbitrary counts, assign the Cartesian cells independently of
    # the 5-D scramble. Each point is uniform within its assigned cell.
    cells = np.random.default_rng([seed, 1]).permutation(n)
    offsets = np.column_stack(np.unravel_index(cells, counts))
    axes = (0, 4, 1)
    u[:, axes] = (offsets + u[:, axes])/counts
    return u


def cylinder_importance_paths(
    cell: Cell,
    temperature_k: float,
    *,
    n_paths: int | None = None,
    core_radii_m: float | Sequence[float] | None = None,
    core_weights: Sequence[float] | None = None,
    background_fraction: float = 0.25,
    mass_kg: float = constants.MASS_85RB,
    seed: int = 0,
    scramble: bool = True,
    antithetic: bool = False,
    split_axis: int | None = None,
    axial_velocity_mixture: AxialVelocityMixture | None = None,
    strata: tuple[int, int, int] | None = None,
    rotations: int = 1,
) -> CylinderPathSet:
    """Build exact 5D Crofton-trapezoid impact-parameter importance-sampled chords.

    Samples chords crossing the finite cylinder ``cell`` using a 5D Sobol sequence
    over ``(b, v_z, v_perp, phi_v, z_*)``, concentrating impact parameter ``b`` near
    the optical core with a strictly positive background floor ``background_fraction``.

    The Radon-Nikodym weight cancels ``duration_s``, ``v_perp``, and ``z_*``:
        ``weight = (1 / N) * [2 sqrt(R^2 - b^2) / (pi R^2 q_b(b))] * [f_M(v_z) / q_z(v_z)]``.
    Every weight is strictly positive and bounded above by
    ``1 / (background_fraction * maxwell_fraction * N)``. No post-renormalization is applied.

    With strata=(n_b, n_z, n_vz), draw one scrambled point per joint
    proposal-CDF cell, including the conditional trapezoid law for z_*.
    n_paths defaults to their product (1024 without strata). Each base
    chord yields rotations equally spaced copies with equal shares of its
    weight. Iterate over result.groups to reuse rotationally invariant work.

    Optional ``split_axis`` (``0..4`` corresponding to ``b, v_z, v_perp, phi_v, z_*``)
    doubles the base ensemble by appending a twin shifted by ``+0.5 mod 1`` along that
    single Sobol coordinate while keeping all other coordinates fixed.
    Optional ``axial_velocity_mixture`` applies a caller-supplied Maxwell +
    truncated-Lorentzian proposal on ``v_z`` without embedding atomic physics.
    """
    _require_cell(cell)
    temp = _finite_real(temperature_k, "temperature_k", positive=True)
    mass = _finite_real(mass_kg, "mass_kg", positive=True)
    rotations = _positive_int(rotations, "rotations")
    if strata is not None:
        if not scramble:
            raise ValueError("strata require a scrambled sequence")
        strata = _strata_counts(strata, n_paths, antithetic, split_axis)
        n_paths = math.prod(strata)
    n_total = _positive_int(1024 if n_paths is None else n_paths, "n_paths")
    if not isinstance(scramble, bool) or not isinstance(antithetic, bool):
        raise ValueError("scramble and antithetic must be booleans")
    if antithetic and (n_total < 2 or n_total % 2 != 0):
        raise ValueError("n_paths must be an even integer >= 2 when antithetic=True")
    if split_axis is not None:
        if isinstance(split_axis, (bool, np.bool_)):
            raise ValueError("split_axis must be an integer in 0..4 or None")
        try:
            split_idx = operator.index(split_axis)
        except TypeError as exc:
            raise ValueError("split_axis must be an integer in 0..4 or None") from exc
        if split_idx < 0 or split_idx > 4:
            raise ValueError("split_axis must be in 0..4")
    else:
        split_idx = None
    if axial_velocity_mixture is not None and not isinstance(
        axial_velocity_mixture, AxialVelocityMixture
    ):
        raise TypeError("axial_velocity_mixture must be an AxialVelocityMixture or None")
    seed_int = _nonneg_int(seed, "seed")
    bg_frac = _finite_real(background_fraction, "background_fraction", positive=True)
    if bg_frac > 1.0:
        raise ValueError("background_fraction must be in (0, 1]")

    r_cell = cell.radius_m
    l_cell = cell.length_m
    volume = cell.volume_m3

    if bg_frac == 1.0:
        if core_radii_m is not None:
            if isinstance(core_radii_m, (str, bytes)):
                raise ValueError("core_radii_m must be a positive scalar or sequence")
            if isinstance(core_radii_m, Real):
                _finite_real(core_radii_m, "core_radii_m", positive=True)
            else:
                try:
                    raw_radii = tuple(core_radii_m)
                except TypeError as exc:
                    raise ValueError("core_radii_m must be a positive scalar or sequence") from exc
                for idx_r, rv in enumerate(raw_radii):
                    _finite_real(rv, f"core_radii_m[{idx_r}]", positive=True)
        if core_weights is not None:
            if isinstance(core_weights, (str, bytes)):
                raise ValueError("core_weights must be empty or None when background_fraction == 1.0")
            try:
                raw_w = tuple(core_weights)
            except TypeError as exc:
                raise ValueError("core_weights must be a sequence of positive reals") from exc
            if len(raw_w) != 0:
                raise ValueError("core_weights must be None when background_fraction == 1.0")
        radii: tuple[float, ...] = ()
        core_probs: tuple[float, ...] = ()
    else:
        if core_radii_m is None:
            # For R = 3 * w_p this gives (0.25 * w_p, 0.50 * w_p).
            radii = (r_cell / 12.0, r_cell / 6.0)
        elif isinstance(core_radii_m, (str, bytes)):
            raise ValueError("core_radii_m must be a positive scalar or sequence")
        elif isinstance(core_radii_m, Real) and not isinstance(core_radii_m, bool):
            radii = (_finite_real(core_radii_m, "core_radii_m", positive=True),)
        else:
            if isinstance(core_radii_m, bool):
                raise ValueError("core_radii_m must be a positive scalar or sequence")
            try:
                raw_radii = tuple(core_radii_m)
            except TypeError as exc:
                raise ValueError("core_radii_m must be a positive scalar or sequence") from exc
            if not raw_radii:
                raise ValueError("core_radii_m must not be empty")
            radii = tuple(
                _finite_real(rv, f"core_radii_m[{idx_r}]", positive=True)
                for idx_r, rv in enumerate(raw_radii)
            )

        if core_weights is None:
            share = (1.0 - bg_frac) / len(radii)
            core_probs = tuple(share for _ in radii)
        else:
            if isinstance(core_weights, (str, bytes)):
                raise ValueError("core_weights must be a sequence of positive reals")
            try:
                raw_w = tuple(core_weights)
            except TypeError as exc:
                raise ValueError("core_weights must be a sequence of positive reals") from exc
            if len(raw_w) != len(radii):
                raise ValueError("core_weights must have the same length as core_radii_m")
            parsed_w = tuple(
                _finite_real(wv, f"core_weights[{idx_w}]", positive=True)
                for idx_w, wv in enumerate(raw_w)
            )
            if abs(sum(parsed_w) - 1.0) > 1e-9:
                raise ValueError("core_weights must sum to 1")
            core_probs = tuple((1.0 - bg_frac) * wv for wv in parsed_w)

    # constants.thermal_speed ALREADY returns 1D sigma = sqrt(k_B T / m).
    sigma = float(constants.thermal_speed(temp, mass, sqrt=math.sqrt))

    n_base = n_total // 2 if antithetic else n_total
    sobol = qmc.Sobol(d=5, scramble=scramble, seed=seed_int if scramble else None)
    if (n_base & (n_base - 1)) == 0:
        u = sobol.random_base2(n_base.bit_length() - 1)
    else:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="The balance properties of Sobol' points require n to be a power of 2.",
                category=UserWarning,
            )
            u = sobol.random(n_base)
    if strata is not None:
        u = _stratify(u, strata, seed_int)
    if not scramble:
        u = u + (0.5 / n_base)
    if split_idx is not None:
        u_twin = u.copy()
        u_twin[:, split_idx] = (u_twin[:, split_idx] + 0.5) % 1.0
        u = np.vstack((u, u_twin))
        n_base *= 2
        n_total *= 2
    u = np.clip(u, 1e-12, 1.0 - 1e-12)

    b, qb = _invert_impact_mixture_cdf(u[:, 0], r_cell, radii, core_probs, bg_frac)
    vp = sigma * np.sqrt(-2.0 * np.log(1.0 - u[:, 2]))
    phi_v = (2.0 * math.pi) * u[:, 3]
    cos_phi = np.cos(phi_v)
    sin_phi = np.sin(phi_v)
    vx = vp * cos_phi
    vy = vp * sin_phi
    if axial_velocity_mixture is None:
        vz = sigma * ndtri(u[:, 1])
        w_vz = None
    else:
        vz, w_vz = _sample_axial_velocity_mixture(u[:, 1], sigma, vx, vy, axial_velocity_mixture)
    u_z = u[:, 4]

    half_chord = np.sqrt(np.maximum(r_cell * r_cell - b * b, 0.0))
    s_r = half_chord / vp
    h_sweep = np.abs(vz) * s_r
    two_h = 2.0 * h_sweep
    a_t = np.minimum(l_cell, two_h)
    b_t = np.maximum(l_cell, two_h)
    p_ramp = np.where(b_t > 0.0, a_t / (2.0 * b_t), 0.0)

    is_left = u_z < p_ramp
    is_right = u_z > (1.0 - p_ramp)
    total_span = l_cell + two_h
    delta_left_ramp = np.sqrt(np.maximum(2.0 * a_t * b_t * u_z, 0.0))
    delta_right_ramp = np.sqrt(np.maximum(2.0 * a_t * b_t * (1.0 - u_z), 0.0))
    delta_left_flat = 0.5 * a_t + b_t * u_z
    delta_left = np.where(
        is_left,
        delta_left_ramp,
        np.where(is_right, total_span - delta_right_ramp, delta_left_flat),
    )
    delta_right = np.where(
        is_right,
        delta_right_ramp,
        np.where(is_left, total_span - delta_left_ramp, total_span - delta_left_flat),
    )
    z_star = np.where(
        is_left,
        -h_sweep + delta_left_ramp,
        np.where(is_right, (l_cell + h_sweep) - delta_right_ramp, -h_sweep + delta_left_flat),
    )

    if bg_frac == 1.0:
        w_b = np.ones(n_base, dtype=float)
    else:
        w_b = (2.0 * half_chord) / (math.pi * r_cell * r_cell * qb)
    weights = (w_b if w_vz is None else w_b * w_vz) / n_total

    x_star = -b * sin_phi
    y_star = b * cos_phi

    paths: list[Path] = []
    window_flux = 0.0
    wall_flux = 0.0

    for i in range(n_base):
        sr_i = float(s_r[i])
        hi_i = float(h_sweep[i])
        xs_i = float(x_star[i])
        ys_i = float(y_star[i])
        zs_i = float(z_star[i])
        vx_i = float(vx[i])
        vy_i = float(vy[i])
        vz_i = float(vz[i])
        dl_i = float(delta_left[i])
        dr_i = float(delta_right[i])
        w_i = float(weights[i])

        if vz_i == 0.0:
            t_enter = -sr_i
            t_exit = sr_i
            dur = 2.0 * sr_i
            in_win = False
            out_win = False
            z_in = min(max(zs_i, 0.0), l_cell)
            z_out = z_in
        elif vz_i > 0.0:
            t_z_lo = -zs_i / vz_i
            t_z_hi = (l_cell - zs_i) / vz_i
            in_win = t_z_lo > -sr_i
            out_win = t_z_hi < sr_i
            if in_win and out_win:
                t_enter = t_z_lo
                t_exit = t_z_hi
                dur = l_cell / vz_i
                z_in = 0.0
                z_out = l_cell
            elif in_win:
                t_enter = t_z_lo
                t_exit = sr_i
                dur = dl_i / vz_i
                z_in = 0.0
                z_out = min(max(dl_i, 0.0), l_cell)
            elif out_win:
                t_enter = -sr_i
                t_exit = t_z_hi
                dur = dr_i / vz_i
                z_in = min(max(l_cell - dr_i, 0.0), l_cell)
                z_out = l_cell
            else:
                t_enter = -sr_i
                t_exit = sr_i
                dur = 2.0 * sr_i
                z_in = min(max(zs_i - hi_i, 0.0), l_cell)
                z_out = min(max(zs_i + hi_i, 0.0), l_cell)
        else:
            avz_i = -vz_i
            t_z_lo = (zs_i - l_cell) / avz_i
            t_z_hi = zs_i / avz_i
            in_win = t_z_lo > -sr_i
            out_win = t_z_hi < sr_i
            if in_win and out_win:
                t_enter = t_z_lo
                t_exit = t_z_hi
                dur = l_cell / avz_i
                z_in = l_cell
                z_out = 0.0
            elif in_win:
                t_enter = t_z_lo
                t_exit = sr_i
                dur = dr_i / avz_i
                z_in = l_cell
                z_out = min(max(l_cell - dr_i, 0.0), l_cell)
            elif out_win:
                t_enter = -sr_i
                t_exit = t_z_hi
                dur = dl_i / avz_i
                z_in = min(max(dl_i, 0.0), l_cell)
                z_out = 0.0
            else:
                t_enter = -sr_i
                t_exit = sr_i
                dur = 2.0 * sr_i
                z_in = min(max(zs_i + hi_i, 0.0), l_cell)
                z_out = min(max(zs_i - hi_i, 0.0), l_cell)

        pos_in = (xs_i + t_enter * vx_i, ys_i + t_enter * vy_i, z_in)
        d_flux = w_i * volume / dur
        if in_win:
            window_flux += d_flux
        else:
            wall_flux += d_flux
        paths.append(
            Path(
                position_m=pos_in,
                velocity_m_s=(vx_i, vy_i, vz_i),
                duration_s=dur,
                weight=w_i,
            )
        )

        if antithetic:
            pos_out = (xs_i + t_exit * vx_i, ys_i + t_exit * vy_i, z_out)
            if out_win:
                window_flux += d_flux
            else:
                wall_flux += d_flux
            paths.append(
                Path(
                    position_m=pos_out,
                    velocity_m_s=(-vx_i, -vy_i, -vz_i),
                    duration_s=dur,
                    weight=w_i,
                )
            )

    return CylinderPathSet(
        paths=tuple(paths) if rotations == 1 else _RotatedPaths(tuple(paths), rotations),
        cell=cell,
        temperature_k=temp,
        mass_kg=mass,
        flux_per_density_m3_s=window_flux + wall_flux,
        window_flux_per_density_m3_s=window_flux,
        wall_flux_per_density_m3_s=wall_flux,
    )


def _lattice_paths(cell, temperature_k, mass_kg, rotations, slabs, crossings):
    """Tile full transverse flights, including those entering through a window.

    At each transverse time exactly one translate lies in each slab (up to
    faces of zero measure). A uniform shift in one slab therefore integrates
    uniform z in expectation and the slab masses exactly for each crossing.
    All translates have the same flux, even when a window cuts both ends.
    """
    length = cell.length_m
    dz = length / slabs
    paths = []
    wall = window = 0.0
    for (x, y), velocity, duration, weight, shift in crossings:
        vx, vy, vz = velocity
        sweep = vz * duration
        flux = weight * cell.volume_m3 / (slabs * duration)
        # The wall entry z must lie strictly between -max(sweep,0)
        # and L-min(sweep,0). Exclude tangencies at either corner.
        first = math.floor(-max(sweep, 0.0) / dz - shift) + 1
        stop = math.ceil(slabs - min(sweep, 0.0) / dz - shift)
        for j in range(first, stop):
            z = (j + shift) * dz
            entry_x, entry_y, entry_z = x, y, z
            span = duration
            from_window = j < 0 or j >= slabs
            if from_window:
                entry_z = 0.0 if j < 0 else length
                start = (entry_z - z) / vz
                remaining = duration - start
                span = min(remaining, length / abs(vz))
                # Anchor short clips at the nearer wall. Subtracting nearly
                # the full diameter can put the last time bin outside.
                if remaining < start:
                    entry_x = (x + duration * vx) - remaining * vx
                    entry_y = (y + duration * vy) - remaining * vy
                else:
                    entry_x, entry_y = x + start * vx, y + start * vy
            elif vz > 0.0 and length - z < sweep:
                span = (length - z) / vz
            elif vz < 0.0 and z < -sweep:
                span = -z / vz
            if span <= 0.0:  # roundoff at a tangent corner
                continue
            if from_window:
                window += flux
            else:
                wall += flux
            paths.append(Path((entry_x, entry_y, entry_z), velocity, span,
                              weight * (span / duration) / slabs))
    bases = tuple(paths)
    return CylinderPathSet(bases if rotations == 1 else _RotatedPaths(bases, rotations),
                           cell, temperature_k, mass_kg, wall + window, window, wall)


def _speed_survival(u, probability, allocation):
    """Survival probability and positive CDF Jacobian for a folded speed.

    Put the low-speed cut on a stratum edge. Above the cut, raise the
    conditional survival to 9/8 to resolve the Maxwell second-moment tail.
    """
    n = len(u)
    if n == 1 or not 0.0 < probability < 1.0:
        return 1.0 - u, np.ones_like(u)
    cut = min(max(round(n * probability * allocation), 1), n - 1) / n
    below = u < cut
    ratio = (1.0 - u) / (1.0 - cut)
    jac = np.where(below, probability / cut,
                   (1.0 - probability) / (1.0 - cut) * 1.125 * ratio**0.125)
    return np.where(below, 1.0 - u * jac, (1.0 - probability) * ratio**1.125), jac


def _lattice_crossings(radius, core, sigma, count, rotations, seed, slow_fraction):
    """Two independent scrambled nets on |b| below and above the core radius."""
    outside = betaincc(0.5, 1.5, (core / radius)**2)
    for inner, n in ((True, count // 2), (False, count - count // 2)):
        stream = seed if inner else np.random.default_rng([seed, 1])
        net = qmc.Sobol(d=7, scramble=True, bits=52, seed=stream)
        # Midpoints of the scrambled 52-bit cells exclude both endpoints.
        u = net.random_base2((n - 1).bit_length())[:n] + 2.0**-53
        uz, up, ub, direction, sign_b, sign_z, shifts = u.T
        if inner:
            # For disk radius a, |b|^2/a^2 has a Beta(1/2,3/2) law.
            # Draw from the core disk and restore the full chord length.
            b = core * np.sqrt(betaincinv(0.5, 1.5, ub))
            weights = (core / radius)**2 * np.sqrt(
                (radius**2 - b*b) / (core**2 - b*b)) / n
        else:
            b = radius * np.sqrt(betainccinv(0.5, 1.5, (1.0 - ub) * outside))
            weights = np.full(n, outside / n)
        if slow_fraction is None:
            sz, sp = 1.0 - uz, 1.0 - up
        else:
            sz, wz = _speed_survival(uz, math.erf(50.0 / (math.sqrt(2.0) * sigma)), 1.0)
            sp, wp = _speed_survival(up, -math.expm1(-0.5 * (100.0 / sigma)**2), slow_fraction)
            weights *= wz * wp
        vz = -sigma * ndtri(0.5 * sz) * np.where(sign_z < 0.5, -1.0, 1.0)
        vp = sigma * np.sqrt(-2.0 * np.log(sp))
        b *= np.where(sign_b < 0.5, -1.0, 1.0)
        half = np.sqrt(radius**2 - b*b)
        phi = 2.0 * math.pi / rotations * direction
        c, s = np.cos(phi), np.sin(phi)
        xy = np.column_stack((-half*c - b*s, -half*s + b*c))
        velocity = np.column_stack((vp*c, vp*s, vz))
        for x, v, t, w, shift in zip(xy, velocity, 2.0*half/vp, weights, shifts):
            yield tuple(x), tuple(v), float(t), float(w), float(shift)


def cylinder_lattice_paths(
    cell: Cell,
    temperature_k: float,
    *,
    slabs: int,
    n_base: int,
    core_radius_m: float,
    rotations: int = 1,
    seed: int = 0,
    mass_kg: float = constants.MASS_85RB,
    slow_fraction: float | None = None,
) -> CylinderPathSet:
    """Sample transverse crossings and tile z at the equal optical slab spacing.

    Half the base draws target |b| < core_radius_m, half the complement.
    Independent scrambled Sobol coordinates stratify |vz|, vperp, |b|,
    direction modulo 2 pi/K, both signs and the axial shift. Prefer powers
    of two for n_base. A fixed seed keeps the very same transverse flights
    and fractional shifts when slabs changes. Each flight generates at
    least slabs representatives, then K rotations with equal shares.

    None draws Maxwell velocities. A slow_fraction in (0, 1] stratifies at
    |vz| = 50 and vperp = 100 m/s and refines both high-speed tails. It sets
    the target allocation below 100 m/s relative to Maxwell. With dyadic
    counts per region the split is exact to whole bins. The exact proposal
    Jacobians multiply the residence weights. No normalization or clipping.
    """
    _require_cell(cell)
    temp = _finite_real(temperature_k, "temperature_k", positive=True)
    mass = _finite_real(mass_kg, "mass_kg", positive=True)
    core = _finite_real(core_radius_m, "core_radius_m", positive=True)
    if core >= cell.radius_m:
        raise ValueError("core_radius_m must be smaller than the sampling radius")
    slabs = _positive_int(slabs, "slabs")
    count = _positive_int(n_base, "n_base")
    if count < 2:
        raise ValueError("n_base must cover both impact regions (at least 2)")
    rotations = _positive_int(rotations, "rotations")
    seed = _nonneg_int(seed, "seed")
    if slow_fraction is not None:
        slow_fraction = _finite_real(slow_fraction, "slow_fraction", positive=True)
        if slow_fraction > 1.0:
            raise ValueError("slow_fraction must be in (0, 1]")
    sigma = constants.thermal_speed(temp, mass, sqrt=math.sqrt)
    crossings = _lattice_crossings(cell.radius_m, core, sigma, count, rotations, seed, slow_fraction)
    return _lattice_paths(cell, temp, mass, rotations, slabs, crossings)


def core_velocity_moments(rays: CylinderPathSet, radius_m: float) -> dict[str, float]:
    """Residence-weighted diagnostics in the coaxial disk, no resolution gate.

    Mass is relative to the uniform core volume fraction. The four
    conditional moments use the observed mass. Only rotation representatives
    are needed. Handle pure axial flights and paths clipped by either window.
    """
    if not isinstance(rays, CylinderPathSet) or not rays.paths:
        raise ValueError("a nonempty CylinderPathSet is required")
    a = _finite_real(radius_m, "radius_m", positive=True)
    if a > rays.cell.radius_m:
        raise ValueError("radius_m exceeds the sampled cylinder")
    paths = rays.paths.bases if isinstance(rays.paths, _RotatedPaths) else rays.paths
    x, y, _ = np.array([p.position_m for p in paths]).T
    vx, vy, vz = np.array([p.velocity_m_s for p in paths]).T
    duration = np.array([p.duration_s for p in paths])
    weights = np.array([p.weight for p in paths])
    vp = np.hypot(vx, vy)
    scale = np.where(vp > 0.0, vp, 1.0)
    b = (x*vy - y*vx) / scale
    centre = -(x*vx + y*vy) / scale**2
    half = np.sqrt(np.maximum(a*a - b*b, 0.0)) / scale
    overlap = np.maximum(0.0, np.minimum(duration, centre + half) - np.maximum(0.0, centre - half))
    fraction = np.where(vp > 0.0, overlap / duration, np.hypot(x, y) < a)
    q = weights * fraction
    mass = q.sum()
    if mass <= 0.0:
        raise ValueError("no residence in core")
    return dict(relative_mass=float(mass * (rays.cell.radius_m / a)**2),
                vz2_m2_s2=float(q @ (vz*vz) / mass),
                vperp2_m2_s2=float(q @ (vp*vp) / mass),
                p_abs_vz_lt_50=float(q[np.abs(vz) < 50.0].sum() / mass),
                p_vperp_lt_100=float(q[vp < 100.0].sum() / mass))
