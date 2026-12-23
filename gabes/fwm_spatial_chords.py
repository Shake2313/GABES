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
from scipy.special import erf, ndtri
from scipy.stats import qmc

from . import constants
from .fwm_spatial_contracts import Cell, Path

__all__ = [
    "CylinderPathSet",
    "intersect_cell",
    "cylinder_inflow_paths",
    "cylinder_importance_paths",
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


def cylinder_importance_paths(
    cell: Cell,
    temperature_k: float,
    *,
    n_paths: int = 1024,
    core_radii_m: float | Sequence[float] | None = None,
    core_weights: Sequence[float] | None = None,
    background_fraction: float = 0.25,
    mass_kg: float = constants.MASS_85RB,
    seed: int = 0,
    scramble: bool = True,
    antithetic: bool = False,
) -> CylinderPathSet:
    """Build exact 5D Crofton-trapezoid impact-parameter importance-sampled chords.

    Samples chords crossing the finite cylinder ``cell`` using a 5D Sobol sequence
    over ``(b, v_z, v_perp, phi_v, z_*)``, concentrating impact parameter ``b`` near
    the optical core with a strictly positive background floor ``background_fraction``.

    The Radon-Nikodym weight cancels ``duration_s``, ``v_perp``, ``v_z``, and ``z_*``:
        ``weight = (1 / n_paths) * 2 sqrt(R^2 - b^2) / (pi R^2 q_b(b))``.
    Every weight is strictly positive and bounded above by
    ``1 / (background_fraction * n_paths)``. No post-renormalization is applied.
    """
    _require_cell(cell)
    temp = _finite_real(temperature_k, "temperature_k", positive=True)
    mass = _finite_real(mass_kg, "mass_kg", positive=True)
    n_total = _positive_int(n_paths, "n_paths")
    if not isinstance(scramble, bool) or not isinstance(antithetic, bool):
        raise ValueError("scramble and antithetic must be booleans")
    if antithetic and (n_total < 2 or n_total % 2 != 0):
        raise ValueError("n_paths must be an even integer >= 2 when antithetic=True")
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
    if not scramble:
        u = u + (0.5 / n_base)
    u = np.clip(u, 1e-12, 1.0 - 1e-12)

    b, qb = _invert_impact_mixture_cdf(u[:, 0], r_cell, radii, core_probs, bg_frac)
    vz = sigma * ndtri(u[:, 1])
    vp = sigma * np.sqrt(-2.0 * np.log(1.0 - u[:, 2]))
    phi_v = (2.0 * math.pi) * u[:, 3]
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
        weights = np.full(n_base, 1.0 / n_total, dtype=float)
    else:
        weights = (2.0 * half_chord) / (math.pi * r_cell * r_cell * qb * n_total)

    cos_phi = np.cos(phi_v)
    sin_phi = np.sin(phi_v)
    vx = vp * cos_phi
    vy = vp * sin_phi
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
        paths=tuple(paths),
        cell=cell,
        temperature_k=temp,
        mass_kg=mass,
        flux_per_density_m3_s=window_flux + wall_flux,
        window_flux_per_density_m3_s=window_flux,
        wall_flux_per_density_m3_s=wall_flux,
    )
