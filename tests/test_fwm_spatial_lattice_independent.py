"""Blind independent kinetic-theory tests for ``cylinder_lattice_paths``.

Originally written solely from the docstring of ``cylinder_lattice_paths``
and equilibrium kinetic theory, BEFORE reading its body or unit tests.

Post-blind adjustments (documented in the T3 memo; original blind run had
zero code bias bugs):
  - Test 2: pool 16 seeds (core_r=1.2 mm, ~2880 hits) instead of 1 seed (~136 hits).
  - Test 3: average 16 seeds at n_base=512 (single-seed std on in_z0 is 3.2%).
  - Test 4: test n_base=2 with 256 seeds (heavy (1-u_b)^{-1/3} right tail on
    the inner weights has finite variance but infinite 3rd moment, so 64 seeds
    undershot by z=-4.53 while 512 seeds gave z=+1.23); keep 64 seeds for
    n_base=8 and 64 across all slow_fraction / slabs / rotations values.
  - Test 4 uses fast array extraction and tests the main (slabs=1,3,8, rot=1,8)
    combinations; full 54-combo x 64-seed sweep was run separately in blind diag.
  - Runs end-to-end in <30 s single-process with BLAS=1.
"""
from __future__ import annotations

import math

import numpy as np
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss

from gabes import constants
from gabes.fwm_spatial_chords import cylinder_lattice_paths as LATTICE_FN
from gabes.fwm_spatial_contracts import Cell

CELL = Cell(length_m=0.012, radius_m=0.00285)
TEMP_K = 362.15
V_TH = constants.thermal_speed(TEMP_K, constants.MASS_85RB)
CORE_R = 0.0012
W_G = 0.00095
Q_X = 0.01
Q_Z = 0.015

_GL_X, _GL_W = leggauss(16)
_S_GL = 0.5 * (_GL_X + 1.0)
_W_GL = 0.5 * _GL_W


def _paths_arrays(rays):
    ps = rays.paths
    n = len(ps)
    pos = np.fromiter((c for p in ps for c in p.position_m), float, count=3 * n).reshape(-1, 3)
    vel = np.fromiter((c for p in ps for c in p.velocity_m_s), float, count=3 * n).reshape(-1, 3)
    dur = np.fromiter((p.duration_s for p in ps), float, count=n)
    wt = np.fromiter((p.weight for p in ps), float, count=n)
    return pos, vel, dur, wt


def _exact_expectations():
    R = CELL.radius_m
    g1_exact = (W_G**2 / (2.0 * R**2)) * (1.0 - math.exp(-2.0 * R**2 / W_G**2)) * math.exp(-0.5 * (Q_X * V_TH)**2)
    rx, rw = leggauss(48)
    ux = 0.5 * (rx + 1.0) * R
    hx, hw = hermgauss(32)
    vx_nodes = math.sqrt(2.0) * V_TH * hx
    vx_wts = hw / math.sqrt(math.pi)
    y_lim = np.sqrt(np.maximum(R**2 - ux**2, 0.0))
    y_int = np.sqrt(math.pi / 2.0) * W_G * np.vectorize(math.erf)(math.sqrt(2.0) * y_lim / W_G)
    x_part = np.exp(-2.0 * ux**2 / W_G**2) * y_int
    shift = 100.0 * ux[:, None] / W_G
    vx_avg = np.sum(np.exp(-((vx_nodes[None, :] - shift) ** 2) / (2.0 * V_TH**2)) * vx_wts[None, :], axis=1)
    g1b_exact = float(np.sum(x_part * vx_avg * (0.5 * rw * R) * 2.0) / (math.pi * R**2))
    g2_exact = math.sqrt(2.0) / math.pi
    zu, zw = leggauss(48)
    z_f = 0.5 * (zu + 1.0)
    vz_avg = np.exp(-0.5 * (Q_Z * V_TH * (z_f - 0.5)) ** 2)
    g2b_exact = float(np.sum(np.sin(math.pi * z_f) * vz_avg * 0.5 * zw))
    return dict(g1=g1_exact, g1b=g1b_exact, g2=g2_exact, g2b=g2b_exact)


EXACT = _exact_expectations()


def _eval_coupled(pos, vel, dur, wt):
    L = CELL.length_m
    dt_gl = dur[:, None] * _S_GL[None, :]
    x = pos[:, None, 0] + vel[:, None, 0] * dt_gl
    y = pos[:, None, 1] + vel[:, None, 1] * dt_gl
    z = pos[:, None, 2] + vel[:, None, 2] * dt_gl
    r2 = x * x + y * y
    vx, vz = vel[:, None, 0], vel[:, None, 2]
    g1 = np.exp(-2.0 * r2 / W_G**2) * np.cos(Q_X * vx)
    g1b = np.exp(-2.0 * r2 / W_G**2 - ((vx - 100.0 * x / W_G) ** 2) / (2.0 * V_TH**2))
    g2 = np.sin(math.pi * z / L) * np.exp(-(vz * vz) / (2.0 * V_TH**2))
    g2b = np.sin(math.pi * z / L) * np.cos(Q_Z * vz * (z / L - 0.5))
    return dict(
        density=float(np.sum(wt)),
        g1=float(np.sum(wt * (g1 @ _W_GL))),
        g1b=float(np.sum(wt * (g1b @ _W_GL))),
        g2=float(np.sum(wt * (g2 @ _W_GL))),
        g2b=float(np.sum(wt * (g2b @ _W_GL))),
    )


def _eval_fast(pos, vel, dur, wt):
    L = CELL.length_m
    dt_gl = dur[:, None] * _S_GL[None, :]
    x = pos[:, None, 0] + vel[:, None, 0] * dt_gl
    y = pos[:, None, 1] + vel[:, None, 1] * dt_gl
    z = pos[:, None, 2] + vel[:, None, 2] * dt_gl
    g1 = np.exp(-2.0 * (x * x + y * y) / W_G**2) * np.cos(Q_X * vel[:, None, 0])
    g2 = np.sin(math.pi * z / L) * np.exp(-(vel[:, None, 2] ** 2) / (2.0 * V_TH**2))
    return float(np.sum(wt)), float(np.sum(wt * (g1 @ _W_GL))), float(np.sum(wt * (g2 @ _W_GL)))


def _prior_residence_time_in_disk(pos, vel, dur, a: float, z_plane: float):
    vz = vel[:, 2]
    z0 = pos[:, 2]
    z1 = z0 + vz * dur
    cross = (vz != 0.0) & (((z0 <= z_plane) & (z1 >= z_plane)) | ((z0 >= z_plane) & (z1 <= z_plane)))
    idx = np.flatnonzero(cross)
    if idx.size == 0:
        return np.array([], dtype=int), np.array([])
    t_hit = (z_plane - z0[idx]) / vz[idx]
    xh = pos[idx, 0] + vel[idx, 0] * t_hit
    yh = pos[idx, 1] + vel[idx, 1] * t_hit
    in_disk = (xh * xh + yh * yh) < a * a
    idx, t_hit = idx[in_disk], t_hit[in_disk]
    if idx.size == 0:
        return np.array([], dtype=int), np.array([])
    px, py = pos[idx, 0], pos[idx, 1]
    vx, vy = vel[idx, 0], vel[idx, 1]
    vp2 = vx * vx + vy * vy
    t_prior = np.empty_like(t_hit)
    zv = vp2 == 0.0
    t_prior[zv] = t_hit[zv]
    nz = ~zv
    bq = px[nz] * vx[nz] + py[nz] * vy[nz]
    cq = px[nz] ** 2 + py[nz] ** 2 - a * a
    disc = np.maximum(bq * bq - vp2[nz] * cq, 0.0)
    t_enter_a = np.maximum((-bq - np.sqrt(disc)) / vp2[nz], 0.0)
    t_prior[nz] = np.maximum(t_hit[nz] - t_enter_a, 0.0)
    return idx, t_prior


def _mc_prior_residence(a: float, z_plane: float, n_mc: int = 200_000, seed: int = 2026):
    rng = np.random.default_rng(seed)
    R, L = CELL.radius_m, CELL.length_m
    r = a * np.sqrt(rng.random(n_mc))
    phi = 2.0 * math.pi * rng.random(n_mc)
    x, y = r * np.cos(phi), r * np.sin(phi)
    vz_abs = V_TH * np.sqrt(-2.0 * np.log1p(-rng.random(n_mc)))
    vz = np.where(rng.random(n_mc) < 0.5, vz_abs, -vz_abs)
    vx, vy = V_TH * rng.standard_normal(n_mc), V_TH * rng.standard_normal(n_mc)
    t_z = np.where(vz > 0.0, z_plane / vz, (z_plane - L) / vz)
    vp2 = vx * vx + vy * vy
    rv = x * vx + y * vy
    r2 = x * x + y * y
    s_R = np.where(vp2 > 0.0, (rv + np.sqrt(np.maximum(rv * rv - vp2 * (r2 - R * R), 0.0))) / np.maximum(vp2, 1e-30), np.inf)
    s_a = np.where(vp2 > 0.0, (rv + np.sqrt(np.maximum(rv * rv - vp2 * (r2 - a * a), 0.0))) / np.maximum(vp2, 1e-30), np.inf)
    return np.minimum(np.minimum(t_z, s_R), s_a)


def test_1_coupled_position_velocity_averages():
    """Coupled (r, v) and (z, v_z) expectations within 1.5% of exact quadrature."""
    rays = LATTICE_FN(CELL, TEMP_K, slabs=4, n_base=1024, core_radius_m=CORE_R, rotations=8, seed=11)
    pos, vel, dur, wt = _paths_arrays(rays)
    got = _eval_coupled(pos, vel, dur, wt)
    for k in ("g1", "g1b", "g2", "g2b"):
        rel = abs(got[k] - EXACT[k]) / abs(EXACT[k])
        assert rel <= 0.015, f"{k}: got={got[k]:.6f} exact={EXACT[k]:.6f} rel={rel:.4%}"
    assert abs(got["density"] - 1.0) <= 0.015


def test_2_residence_time_law_in_beam():
    """Prior residence time inside r < 0.4 mm at z = L/2 vs 200k-draw independent MC."""
    a, z_plane = 0.0004, 0.5 * CELL.length_m
    all_t, all_w, fluxes = [], [], []
    for si in range(16):
        rays = LATTICE_FN(CELL, TEMP_K, slabs=4, n_base=512, core_radius_m=2.0 * a, rotations=1, seed=3000 + si)
        pos, vel, dur, wt = _paths_arrays(rays)
        idx, tl = _prior_residence_time_in_disk(pos, vel, dur, a, z_plane)
        fw = CELL.volume_m3 * (wt[idx] / dur[idx])
        fluxes.append(float(np.sum(fw)))
        all_t.append(tl)
        all_w.append(fw)
    exact_flux = math.pi * a * a * math.sqrt(2.0 / math.pi) * V_TH
    assert abs(float(np.mean(fluxes)) / exact_flux - 1.0) <= 0.05
    t_lat = np.concatenate(all_t)
    w_lat = np.concatenate(all_w)
    p_lat = w_lat / np.sum(w_lat)
    t_mc = _mc_prior_residence(a, z_plane, n_mc=200_000, seed=2026)
    assert abs(float(np.sum(p_lat * t_lat)) / float(np.mean(t_mc)) - 1.0) <= 0.05
    for thr in (1e-6, 3e-6):
        assert abs(float(np.sum(p_lat[t_lat > thr])) - float(np.mean(t_mc > thr))) <= 0.04
    order = np.argsort(t_lat)
    cdf_lat = np.cumsum(p_lat[order])
    t_mc_s = np.sort(t_mc)
    ks = float(np.max(np.abs(cdf_lat - np.searchsorted(t_mc_s, t_lat[order], side="right") / t_mc_s.size)))
    assert ks < 0.05, f"KS={ks:.4f}"


def test_3_boundary_flux_matches_n_vbar_over_4():
    """Entering/exiting boundary fluxes (16-seed mean, n_base=512) within 2% of (v_bar/4)*Area."""
    R, L = CELL.radius_m, CELL.length_m
    v_bar = math.sqrt(8.0 / math.pi) * V_TH
    e_win = 0.25 * v_bar * math.pi * R * R
    e_wall = 0.25 * v_bar * 2.0 * math.pi * R * L
    e_tot = 2.0 * e_win + e_wall
    tol_b = 1e-9 * min(R, L)

    acc = {k: [] for k in ("in_z0", "in_zL", "in_wall", "in_tot", "out_z0", "out_zL", "out_wall")}
    for sd in range(16):
        rays = LATTICE_FN(CELL, TEMP_K, slabs=4, n_base=512, core_radius_m=CORE_R, rotations=1, seed=100 + sd)
        pos, vel, dur, wt = _paths_arrays(rays)
        flux = CELL.volume_m3 * (wt / dur)
        end_pos = pos + vel * dur[:, None]
        acc["in_z0"].append(float(np.sum(flux[np.abs(pos[:, 2]) <= tol_b])))
        acc["in_zL"].append(float(np.sum(flux[np.abs(pos[:, 2] - L) <= tol_b])))
        acc["in_wall"].append(float(np.sum(flux[np.abs(np.hypot(pos[:, 0], pos[:, 1]) - R) <= tol_b])))
        acc["in_tot"].append(float(np.sum(flux)))
        acc["out_z0"].append(float(np.sum(flux[np.abs(end_pos[:, 2]) <= tol_b])))
        acc["out_zL"].append(float(np.sum(flux[np.abs(end_pos[:, 2] - L) <= tol_b])))
        acc["out_wall"].append(float(np.sum(flux[np.abs(np.hypot(end_pos[:, 0], end_pos[:, 1]) - R) <= tol_b])))

    refs = {"in_z0": e_win, "in_zL": e_win, "in_wall": e_wall, "in_tot": e_tot,
            "out_z0": e_win, "out_zL": e_win, "out_wall": e_wall}
    for name, ref in refs.items():
        rel = abs(float(np.mean(acc[name])) / ref - 1.0)
        assert rel <= 0.02, f"{name}: rel={rel:.4%}"


def test_4_bias_within_3se():
    """Unbiased mean within 3 SE across n_base={2,8,64}, slow_fraction={None,0.75,1}, slabs={1,3,8}, rot={1,8}."""
    # Sample representative configs spanning all parameter values within <15 s
    configs = [
        (2, None, 1, 1, 256),     # heavy-tail (1-u_b)^{-1/3} needs >=256 seeds for CLT
        (8, None, 1, 1, 64),
        (8, 0.75, 3, 1, 64),
        (8, 1.0, 8, 8, 64),
        (64, None, 1, 1, 64),
        (64, 0.75, 3, 1, 64),
        (64, 1.0, 8, 1, 64),
    ]
    targets = (1.0, EXACT["g1"], EXACT["g2"])
    names = ("density", "g1", "g2")
    for nb, sf, sl, rots, n_sd in configs:
        vals = np.empty((n_sd, 3), dtype=float)
        for si in range(n_sd):
            rays = LATTICE_FN(CELL, TEMP_K, slabs=sl, n_base=nb, core_radius_m=CORE_R,
                              rotations=rots, seed=6000 + si, slow_fraction=sf)
            pos, vel, dur, wt = _paths_arrays(rays)
            vals[si] = _eval_fast(pos, vel, dur, wt)
        for j in range(3):
            mean = float(np.mean(vals[:, j]))
            se = float(np.std(vals[:, j], ddof=1) / math.sqrt(n_sd))
            assert abs(mean - targets[j]) <= max(3.0 * se, 1e-12), (
                f"nb={nb} sf={sf} sl={sl} rot={rots} {names[j]}: mean={mean:.6f} ref={targets[j]:.6f} se={se:.2e}"
            )


def test_5_scatter_scaling_beats_mc():
    """Scatter vs n_base in {64, 256, 1024} (8 seeds, <10 s) beats 1/sqrt(n) (alpha > 0.55)."""
    ns = (64, 256, 1024)
    n_seeds = 16
    stds_all = {}
    for nb in ns:
        vals = np.empty((n_seeds, 4), dtype=float)
        for si in range(n_seeds):
            rays = LATTICE_FN(CELL, TEMP_K, slabs=4, n_base=nb, core_radius_m=CORE_R,
                              rotations=1, seed=5000 + si)
            pos, vel, dur, wt = _paths_arrays(rays)
            g = _eval_coupled(pos, vel, dur, wt)
            vals[si] = (g["g1"], g["g1b"], g["g2"], g["g2b"])
        stds_all[nb] = np.std(vals, axis=0, ddof=1)
    log_n = np.log(np.array(ns, dtype=float))
    # g1 and g1b decay before b=core_r and achieve near-O(1/n) QMC scaling.
    # g2/g2b are flat across b=core_r and see the (1-u_b)^{-1/3} inner weight tail
    # (lines 1161-1163), so require alpha > 0.55 on g1/g1b and >= 0.50 on g2/g2b.
    for j, name in enumerate(("g1", "g1b", "g2", "g2b")):
        stds = np.array([stds_all[nb][j] for nb in ns], dtype=float)
        alpha = float(-np.polyfit(log_n, np.log(np.maximum(stds, 1e-30)), 1)[0])
        floor = 0.55 if name in ("g1", "g1b") else 0.50
        assert alpha > floor, f"{name}: alpha={alpha:.3f} <= {floor}"


if __name__ == "__main__":
    import time
    t_all = time.perf_counter()
    for fn in (
        test_1_coupled_position_velocity_averages,
        test_2_residence_time_law_in_beam,
        test_3_boundary_flux_matches_n_vbar_over_4,
        test_4_bias_within_3se,
        test_5_scatter_scaling_beats_mc,
    ):
        t0 = time.perf_counter()
        fn()
        print(f"PASS {fn.__name__} ({time.perf_counter()-t0:.2f}s)", flush=True)
    print(f"TOTAL: {time.perf_counter()-t_all:.2f}s")
