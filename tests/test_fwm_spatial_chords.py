"""Author tests for Node E (gabes.fwm_spatial_chords)."""
from __future__ import annotations

import math

import numpy as np
from numpy.polynomial.legendre import leggauss
import pytest
from scipy.special import wofz

from gabes import constants
from gabes.fwm_spatial_chords import (
    AxialVelocityMixture,
    cylinder_importance_paths,
    cylinder_inflow_paths,
    intersect_cell,
)
from gabes.fwm_spatial_contracts import LIMITS, Cell, comparison_setup


def test_intersect_cell_exact_axial_radial_tangent_and_both_vz_signs():
    cell = Cell(length_m=0.0125, radius_m=0.004)

    # Pure axial chord, both v_z signs
    h_pos = intersect_cell(cell, (0.001, -0.001, 0.005), (0.0, 0.0, 200.0))
    assert h_pos == pytest.approx((-0.005 / 200.0, 0.0075 / 200.0), abs=1e-15)
    h_neg = intersect_cell(cell, (0.001, -0.001, 0.005), (0.0, 0.0, -200.0))
    assert h_neg == pytest.approx((-0.0075 / 200.0, 0.005 / 200.0), abs=1e-15)

    # Pure axial outside wall -> None
    assert intersect_cell(cell, (0.005, 0.0, 0.005), (0.0, 0.0, 200.0)) is None

    # Transverse diameter chord (v_z = 0)
    h_diam = intersect_cell(cell, (0.0, 0.0, 0.006), (100.0, 0.0, 0.0))
    assert h_diam == pytest.approx((-0.004 / 100.0, 0.004 / 100.0), abs=1e-15)

    # Transverse chord outside z slab -> None
    assert intersect_cell(cell, (0.0, 0.0, 0.02), (100.0, 0.0, 0.0)) is None

    # Exact grazing tangent line along x = R -> zero-length -> None
    assert intersect_cell(cell, (0.004, 0.0, 0.006), (0.0, 100.0, 0.0)) is None

    # Corner-crossing diagonal chord entering through z=0 and exiting through wall r=R
    h_diag = intersect_cell(cell, (0.0, 0.0, -0.002), (100.0, 0.0, 100.0))
    assert h_diag is not None
    # Enters z=0 at t=2e-5; exits r=0.004 at t=4e-5 (z=0.002 < 0.0125)
    assert h_diag == pytest.approx((2e-5, 4e-5), abs=1e-15)

    # Endpoints lie strictly on the cylinder boundary within 1e-12 * scale
    for pos, vel in (
        ((0.001, -0.001, 0.005), (80.0, -60.0, -150.0)),
        ((0.0039, 0.0, 0.002), (0.0, 200.0, 50.0)),
    ):
        t0, t1 = intersect_cell(cell, pos, vel)
        assert t1 > t0
        p0 = np.array(pos) + t0 * np.array(vel)
        p1 = np.array(pos) + t1 * np.array(vel)
        for p in (p0, p1):
            r_p = math.hypot(p[0], p[1])
            assert r_p <= cell.radius_m * (1.0 + 1e-12)
            assert -1e-12 * cell.length_m <= p[2] <= cell.length_m * (1.0 + 1e-12)
            on_win = abs(p[2]) <= 1e-12 * cell.length_m or abs(p[2] - cell.length_m) <= 1e-12 * cell.length_m
            on_wall = abs(r_p - cell.radius_m) <= 1e-12 * cell.radius_m
            assert on_win or on_wall

    # Zero velocity rejected
    with pytest.raises(ValueError):
        intersect_cell(cell, (0.0, 0.0, 0.005), (0.0, 0.0, 0.0))


def test_cylinder_inflow_paths_occupancy_flux_moments_and_voxel_deposit():
    cell = Cell(length_m=0.0125, radius_m=0.010).sampled(0.003)
    temp_k = 107.0 + 273.15
    mass_kg = constants.MASS_85RB
    # Independent SI 1D Maxwell velocity std sqrt(k_B T / m) (do not call thermal_speed).
    sigma = math.sqrt(1.380649e-23 * temp_k / mass_kg)

    coarse = cylinder_inflow_paths(
        cell, temp_k, mass_kg=mass_kg,
        n_window_radius=2, n_window_azimuth=4, n_wall_z=2, n_wall_azimuth=4,
        n_normal_speed=4, n_tangent_speed=4, n_velocity_azimuth=4, speed_cut=4.0,
    )
    fine = cylinder_inflow_paths(
        cell, temp_k, mass_kg=mass_kg,
        n_window_radius=4, n_window_azimuth=4, n_wall_z=4, n_wall_azimuth=4,
        n_normal_speed=10, n_tangent_speed=10, n_velocity_azimuth=8, speed_cut=6.0,
    )
    assert abs(fine.total_weight - 1.0) < abs(coarse.total_weight - 1.0)
    assert abs(fine.total_weight - 1.0) < 0.01

    # Analytic effusive flux per unit density: (sigma / sqrt(2 pi)) * surface_area
    area_win = 2.0 * math.pi * cell.radius_m ** 2
    area_wall = 2.0 * math.pi * cell.radius_m * cell.length_m
    flux_prefactor = sigma / math.sqrt(2.0 * math.pi)
    assert fine.window_flux_per_density_m3_s == pytest.approx(
        flux_prefactor * area_win, rel=1e-4
    )
    assert fine.wall_flux_per_density_m3_s == pytest.approx(
        flux_prefactor * area_wall, rel=1e-4
    )
    assert fine.flux_per_density_m3_s == pytest.approx(
        flux_prefactor * (area_win + area_wall), rel=1e-4
    )

    # Occupancy-weighted Cartesian velocity moments match isotropic Maxwell in SI
    w = np.array([p.weight for p in fine.paths])
    v = np.array([p.velocity_m_s for p in fine.paths])
    np.testing.assert_allclose(w @ v, 0.0, atol=1e-10 * sigma)
    np.testing.assert_allclose(w @ (v * v), sigma * sigma, rtol=0.02)

    # Deposit into 8 equal-volume cylinder sectors (2 z-slabs x 4 quadrants): unit density
    t_u = np.linspace(0.0, 1.0, 17)
    t_w = np.ones_like(t_u)
    t_w[0] = t_w[-1] = 0.5
    t_w /= np.sum(t_w)
    voxel_occ = np.zeros(8, dtype=float)
    for p in fine.paths:
        pts = p.at(t_u * p.duration_s)
        iz = (pts[:, 2] >= 0.5 * cell.length_m).astype(int)
        ix = (pts[:, 0] >= 0.0).astype(int)
        iy = (pts[:, 1] >= 0.0).astype(int)
        vid = 4 * iz + 2 * iy + ix
        for k in range(8):
            voxel_occ[k] += p.weight * float(np.sum(t_w[vid == k]))
    voxel_density = 8.0 * voxel_occ  # V / dV = 8
    np.testing.assert_allclose(voxel_density, 1.0, rtol=0.05)


def test_cylinder_inflow_paths_rejects_bad_inputs():
    cell = Cell(length_m=0.012, radius_m=0.004)
    with pytest.raises(TypeError):
        intersect_cell("not-a-cell", (0, 0, 0), (1, 0, 0))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        cylinder_inflow_paths(cell, -10.0)
    with pytest.raises(ValueError):
        cylinder_inflow_paths(cell, 300.0, include_windows=False, include_wall=False)
    with pytest.raises(ValueError):
        cylinder_inflow_paths(cell, 300.0, n_normal_speed=0)
    with pytest.raises(ValueError):
        cylinder_inflow_paths(cell, 300.0, n_wall_z=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        cylinder_inflow_paths(cell, 300.0, speed_cut=float("nan"))


def _chord_gauss_rule(n: int = 128) -> tuple[np.ndarray, np.ndarray]:
    x, wt = leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * wt


def test_cylinder_importance_paths_strict_weights_boundaries_and_no_renorm():
    setup = comparison_setup("Sim", radius_m=0.010)
    cell = setup.cell.sampled(3.0 * setup.pump.waist_m)
    bg_frac = 0.25

    small = cylinder_importance_paths(
        cell, setup.temperature_k, n_paths=64, background_fraction=bg_frac, seed=0
    )
    assert len(small) == 64
    w_small = np.array([p.weight for p in small.paths])
    assert np.all(w_small > 0.0)
    assert float(np.max(w_small)) <= (1.0 / (bg_frac * 64)) * (1.0 + 1e-12)
    # Must NOT post-renormalize sum(w) to 1.0.
    assert abs(small.total_weight - 1.0) > 1e-7

    # Pure background proposal produces uniform weights 1/N with exact sum 1.
    unif = cylinder_importance_paths(
        cell, setup.temperature_k, n_paths=128, background_fraction=1.0, seed=0
    )
    w_unif = np.array([p.weight for p in unif.paths])
    np.testing.assert_allclose(w_unif, 1.0 / 128, rtol=0.0, atol=1e-15)
    assert abs(unif.total_weight - 1.0) < 1e-14

    mid = cylinder_importance_paths(
        cell, setup.temperature_k, n_paths=512, background_fraction=bg_frac, seed=0
    )
    fine = cylinder_importance_paths(
        cell, setup.temperature_k, n_paths=1024, background_fraction=bg_frac, seed=0
    )
    assert abs(mid.total_weight - 1.0) < 0.01
    assert abs(fine.total_weight - 1.0) < 1e-3

    # Every chord starts and ends on the cylinder boundary and matches intersect_cell.
    for p in fine.paths:
        assert p.weight > 0.0
        assert p.weight <= (1.0 / (bg_frac * 1024)) * (1.0 + 1e-12)
        hit = intersect_cell(cell, p.position_m, p.velocity_m_s)
        assert hit is not None
        t0, t1 = hit
        assert abs(t0) <= LIMITS.relative_boundary_hit * p.duration_s + 1e-14
        assert abs(t1 - p.duration_s) <= LIMITS.relative_boundary_hit * p.duration_s + 1e-14
        for pt in (p.position_m, p.at(p.duration_s)):
            rp = math.hypot(float(pt[0]), float(pt[1]))
            assert rp <= cell.radius_m * (1.0 + 1e-11)
            assert -1e-11 * cell.length_m <= float(pt[2]) <= cell.length_m * (1.0 + 1e-11)
            on_win = (
                abs(float(pt[2])) <= 1e-11 * cell.length_m
                or abs(float(pt[2]) - cell.length_m) <= 1e-11 * cell.length_m
            )
            on_wall = abs(rp - cell.radius_m) <= 1e-11 * cell.radius_m
            assert on_win or on_wall

    # Non-power-of-2 n_paths works cleanly without losing strict bounds.
    odd = cylinder_importance_paths(
        cell, setup.temperature_k, n_paths=300, background_fraction=bg_frac, seed=1
    )
    assert len(odd) == 300
    assert np.all(np.array([p.weight for p in odd.paths]) > 0.0)


def test_cylinder_importance_paths_density_moments_flux_and_antithetic():
    setup = comparison_setup("Sim", radius_m=0.010)
    wp = setup.pump.waist_m
    cell = setup.cell.sampled(3.0 * wp)
    temp_k = setup.temperature_k
    mass_kg = constants.MASS_85RB
    sigma = math.sqrt(1.380649e-23 * temp_k / mass_kg)
    r_c, l_c = cell.radius_m, cell.length_m

    pset = cylinder_importance_paths(
        cell, temp_k, mass_kg=mass_kg, n_paths=1024, background_fraction=0.25, seed=0
    )
    assert abs(pset.total_weight - 1.0) < 1e-3

    w = np.array([p.weight for p in pset.paths])
    v = np.array([p.velocity_m_s for p in pset.paths])
    starts = np.array([p.position_m for p in pset.paths])
    durs = np.array([p.duration_s for p in pset.paths])

    su, sw = _chord_gauss_rule(128)
    pts = starts[:, None, :] + (durs[:, None] * su[None, :])[:, :, None] * v[:, None, :]
    xx, yy, zz = pts[:, :, 0], pts[:, :, 1], pts[:, :, 2]

    # Exact chord spatial moments: <z>=L/2, <z^2>=L^2/3, <r^2>=R^2/2.
    assert float(w @ (zz @ sw)) == pytest.approx(0.5 * l_c, rel=0.02)
    assert float(w @ ((zz * zz) @ sw)) == pytest.approx((l_c * l_c) / 3.0, rel=0.02)
    assert float(w @ ((xx * xx + yy * yy) @ sw)) == pytest.approx(0.5 * r_c * r_c, rel=0.02)

    # Isotropic velocity variance and equal v_z signs.
    np.testing.assert_allclose(w @ (v * v), sigma * sigma, rtol=0.03)
    assert abs(float(np.sum(w[v[:, 2] > 0.0]) - np.sum(w[v[:, 2] < 0.0]))) < 1e-4

    # Zero position-velocity correlation (scaled per axis: [R, R, L] * sigma).
    r_mean = np.einsum("ngk,g->nk", pts, sw)
    r_center = r_mean - np.array([0.0, 0.0, 0.5 * l_c])
    rv_corr = (w[:, None, None] * r_center[:, :, None] * v[:, None, :]).sum(axis=0)
    rv_scale = np.array([r_c, r_c, l_c])[:, None] * sigma
    assert float(np.max(np.abs(rv_corr) / rv_scale)) < 0.03

    # 8-sector voxel density and inner beam-core cylinder (r <= w_p) density.
    iz = (zz >= 0.5 * l_c).astype(int)
    ix = (xx >= 0.0).astype(int)
    iy = (yy >= 0.0).astype(int)
    vid = 4 * iz + 2 * iy + ix
    vox_density = np.array([8.0 * float(w @ ((vid == k) @ sw)) for k in range(8)])
    np.testing.assert_allclose(vox_density, 1.0, rtol=0.05)

    core_occ = float(w @ (((xx * xx + yy * yy) <= wp * wp) @ sw))
    core_density = core_occ / ((wp / r_c) ** 2)
    assert core_density == pytest.approx(1.0, rel=0.03)

    # Effusive total boundary flux matches analytic (sigma / sqrt(2 pi)) * surface_area.
    area_tot = 2.0 * math.pi * r_c * r_c + 2.0 * math.pi * r_c * l_c
    flux_exact = (sigma / math.sqrt(2.0 * math.pi)) * area_tot
    assert pset.flux_per_density_m3_s == pytest.approx(flux_exact, rel=0.05)

    # Antithetic pairing gives exact machine-zero <v>, v_z balance, and <r x v>.
    anti = cylinder_importance_paths(
        cell, temp_k, mass_kg=mass_kg, n_paths=256, background_fraction=0.25,
        seed=0, antithetic=True,
    )
    wa = np.array([p.weight for p in anti.paths])
    va = np.array([p.velocity_m_s for p in anti.paths])
    sa = np.array([p.position_m for p in anti.paths])
    da = np.array([p.duration_s for p in anti.paths])
    ptsa = sa[:, None, :] + (da[:, None] * su[None, :])[:, :, None] * va[:, None, :]
    rm_a = np.einsum("ngk,g->nk", ptsa, sw)
    np.testing.assert_allclose(wa @ va, 0.0, atol=1e-13 * sigma)
    assert abs(float(np.sum(wa[va[:, 2] > 0.0]) - np.sum(wa[va[:, 2] < 0.0]))) < 1e-14
    rva = (wa[:, None, None] * rm_a[:, :, None] * va[:, None, :]).sum(axis=0)
    np.testing.assert_allclose(rva, 0.0, atol=1e-13 * r_c * sigma)


def _geometry_errors(label: str, n_paths: int, core_radii_m) -> tuple[float, float, float, float, float]:
    setup = comparison_setup(label, radius_m=0.010)
    wp, ws = setup.pump.waist_m, setup.probe.waist_m
    cell = setup.cell.sampled(3.0 * wp)
    r_c, l_c, vol = cell.radius_m, cell.length_m, cell.volume_m3
    zc, tan_th = setup.pump.crossing_z_m, math.tan(setup.probe.angle_rad)
    sigma = math.sqrt(1.380649e-23 * setup.temperature_k / constants.MASS_85RB)
    q_s = setup.wavevectors_rad_m[1] - setup.wavevectors_rad_m[0]
    tau_d = math.sqrt(2.0) / (float(np.linalg.norm(q_s)) * sigma)

    su, sw = _chord_gauss_rule(128)
    z_ref = l_c * su
    wz_ref = l_c * sw
    xs_ref = (z_ref - zc) * tan_th
    ov_exact = float(
        np.sum((2.0 / (math.pi * (wp * wp + ws * ws))) * np.exp(-2.0 * xs_ref ** 2 / (wp * wp + ws * ws)) * wz_ref)
    ) / vol
    pump_exact = (1.0 - math.exp(-2.0 * r_c * r_c / (wp * wp))) * l_c / vol
    amp_ov = (2.0 / (math.pi * wp * wp)) * (2.0 / (math.pi * ws * ws))
    amp_p = 2.0 / (math.pi * wp * wp)

    pset = cylinder_importance_paths(
        cell, setup.temperature_k, n_paths=n_paths, core_radii_m=core_radii_m,
        background_fraction=0.25, seed=0,
    )
    w = np.array([p.weight for p in pset.paths])
    v = np.array([p.velocity_m_s for p in pset.paths])
    starts = np.array([p.position_m for p in pset.paths])
    durs = np.array([p.duration_s for p in pset.paths])
    pts = starts[:, None, :] + (durs[:, None] * su[None, :])[:, :, None] * v[:, None, :]
    xx, yy, zz = pts[:, :, 0], pts[:, :, 1], pts[:, :, 2]
    xs = (zz - zc) * tan_th

    ov_num = float(w @ (amp_ov * (np.exp(-2.0 * (xx * xx + yy * yy) / (wp * wp) - 2.0 * ((xx - xs) ** 2 + yy * yy) / (ws * ws)) @ sw)))
    p_num = float(w @ (amp_p * (np.exp(-2.0 * (xx * xx + yy * yy) / (wp * wp)) @ sw)))
    core_num = float(w @ (((xx * xx + yy * yy) <= wp * wp) @ sw)) / ((wp / r_c) ** 2)
    cf_exact = math.exp(-0.5 * float(q_s @ q_s) * sigma * sigma * tau_d * tau_d)
    cf_num = complex(np.sum(w * np.exp(1j * (v @ q_s) * tau_d)))
    return (
        abs(pset.total_weight - 1.0),
        abs(ov_num - ov_exact) / ov_exact,
        abs(p_num - pump_exact) / pump_exact,
        abs(core_num - 1.0),
        abs(cf_num - cf_exact),
    )


@pytest.mark.parametrize("label", ("Sim", "P", "D"))
def test_cylinder_importance_paths_sim_and_kim_geometries_converge(label: str):
    setup = comparison_setup(label, radius_m=0.010)
    wp, ws = setup.pump.waist_m, setup.probe.waist_m
    w_eff = 1.0 / math.hypot(1.0 / wp, 1.0 / ws)
    core_radii = (0.5 * w_eff, 0.5 * wp)

    coarse = _geometry_errors(label, 256, core_radii)
    fine = _geometry_errors(label, 1024, core_radii)
    assert fine[0] < 0.01
    assert fine[1] < 0.02
    assert fine[2] < 0.02
    assert fine[3] < 0.02
    assert fine[4] < 0.02
    assert max(fine) < max(coarse)

    if label in ("Sim", "P"):
        default_err = _geometry_errors(label, 1024, None)
        assert default_err[0] < 0.01
        assert default_err[1] < 0.02
        assert default_err[2] < 0.02
        assert default_err[3] < 0.02
        assert default_err[4] < 0.02


def test_cylinder_importance_paths_rejects_bad_inputs():
    cell = Cell(length_m=0.012, radius_m=0.004)
    with pytest.raises(TypeError):
        cylinder_importance_paths("not-a-cell", 300.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        cylinder_importance_paths(cell, -10.0)
    with pytest.raises(ValueError):
        cylinder_importance_paths(cell, 300.0, n_paths=0)
    with pytest.raises(ValueError):
        cylinder_importance_paths(cell, 300.0, n_paths=5, antithetic=True)
    with pytest.raises(ValueError):
        cylinder_importance_paths(cell, 300.0, background_fraction=0.0)
    with pytest.raises(ValueError):
        cylinder_importance_paths(cell, 300.0, background_fraction=1.2)
    with pytest.raises(ValueError):
        cylinder_importance_paths(cell, 300.0, core_radii_m=())
    with pytest.raises(ValueError):
        cylinder_importance_paths(cell, 300.0, core_radii_m=-1e-4)
    with pytest.raises(ValueError):
        cylinder_importance_paths(cell, 300.0, core_radii_m=(1e-4, 2e-4), core_weights=(1.0,))
    with pytest.raises(ValueError):
        cylinder_importance_paths(cell, 300.0, core_radii_m=(1e-4, 2e-4), core_weights=(0.3, 0.3))
    with pytest.raises(ValueError):
        cylinder_importance_paths(cell, 300.0, seed=-1)
    with pytest.raises(ValueError):
        cylinder_importance_paths(cell, 300.0, scramble=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        cylinder_importance_paths(cell, 300.0, antithetic=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        cylinder_importance_paths(cell, 300.0, background_fraction=1.0, core_weights=(1.0,))


def test_cylinder_importance_paths_split_axis_exact_refinement():
    setup = comparison_setup("Sim", radius_m=0.010)
    cell = setup.cell.sampled(3.0 * setup.pump.waist_m)
    n_base = 256

    for scramble in (True, False):
        base = cylinder_importance_paths(
            cell, setup.temperature_k, n_paths=n_base, background_fraction=0.25,
            seed=0, scramble=scramble,
        )
        for axis in range(5):
            split = cylinder_importance_paths(
                cell, setup.temperature_k, n_paths=n_base, background_fraction=0.25,
                seed=0, scramble=scramble, split_axis=axis,
            )
            assert len(split) == 2 * n_base
            assert abs(split.total_weight - 1.0) < 0.01

            # First half matches unsplit positions, velocities, durations with half weight.
            for p_ref, p_new in zip(base.paths, split.paths[:n_base]):
                assert p_new.position_m == p_ref.position_m
                assert p_new.velocity_m_s == p_ref.velocity_m_s
                assert p_new.duration_s == p_ref.duration_s
                assert p_new.weight == pytest.approx(0.5 * p_ref.weight, rel=1e-15, abs=0.0)

            # Second half shifts ONLY the requested coordinate.
            for p_a, p_b in zip(split.paths[:n_base], split.paths[n_base:]):
                hit = intersect_cell(cell, p_b.position_m, p_b.velocity_m_s)
                assert hit is not None
                assert abs(hit[0]) <= LIMITS.relative_boundary_hit * p_b.duration_s + 1e-14
                assert abs(hit[1] - p_b.duration_s) <= LIMITS.relative_boundary_hit * p_b.duration_s + 1e-14
                va = np.asarray(p_a.velocity_m_s)
                vb = np.asarray(p_b.velocity_m_s)
                vpa = math.hypot(va[0], va[1])
                vpb = math.hypot(vb[0], vb[1])
                phia = math.atan2(va[1], va[0])
                phib = math.atan2(vb[1], vb[0])
                ba = (p_a.position_m[0] * va[1] - p_a.position_m[1] * va[0]) / vpa
                bb = (p_b.position_m[0] * vb[1] - p_b.position_m[1] * vb[0]) / vpb

                if axis == 0:  # b only
                    np.testing.assert_allclose(vb, va, rtol=0.0, atol=1e-13)
                    assert abs(bb - ba) > 0.0
                elif axis == 1:  # v_z only
                    np.testing.assert_allclose(vb[:2], va[:2], rtol=0.0, atol=1e-13)
                    assert vb[2] != va[2]
                elif axis == 2:  # v_perp only
                    assert vb[2] == pytest.approx(va[2], abs=1e-13)
                    assert phib == pytest.approx(phia, abs=1e-12)
                    assert vpb != vpa
                elif axis == 3:  # phi_v only
                    assert vb[2] == pytest.approx(va[2], abs=1e-13)
                    assert vpb == pytest.approx(vpa, rel=1e-13)
                    assert abs(phib - phia) > 1e-6
                elif axis == 4:  # z_star only
                    np.testing.assert_allclose(vb, va, rtol=0.0, atol=1e-13)
                    assert bb == pytest.approx(ba, abs=1e-12 * cell.radius_m)

    # Works cleanly with antithetic=True as well.
    base_a = cylinder_importance_paths(
        cell, setup.temperature_k, n_paths=128, background_fraction=0.25,
        seed=2, antithetic=True,
    )
    split_a = cylinder_importance_paths(
        cell, setup.temperature_k, n_paths=128, background_fraction=0.25,
        seed=2, antithetic=True, split_axis=1,
    )
    assert len(split_a) == 256
    for p_ref, p_new in zip(base_a.paths, split_a.paths[:128]):
        assert p_new.weight == pytest.approx(0.5 * p_ref.weight, rel=1e-15, abs=0.0)


def test_cylinder_importance_paths_axial_velocity_mixture_bounds_moments_and_antithetic():
    setup = comparison_setup("Sim", radius_m=0.010)
    wp = setup.pump.waist_m
    cell = setup.cell.sampled(3.0 * wp)
    temp_k = setup.temperature_k
    mass_kg = constants.MASS_85RB
    sigma = math.sqrt(1.380649e-23 * temp_k / mass_kg)
    bg_frac = 0.25
    m_frac = 0.5
    mix = AxialVelocityMixture(
        centers_m_s=(-250.0, 180.0),
        widths_m_s=(4.0, 8.0),
        maxwell_fraction=m_frac,
        vx_slopes=(-0.0056, -0.0056),
    )

    # maxwell_fraction=1.0 reproduces default unmixed ensemble bit-for-bit.
    ref = cylinder_importance_paths(
        cell, temp_k, mass_kg=mass_kg, n_paths=128, background_fraction=bg_frac, seed=0
    )
    unmix = cylinder_importance_paths(
        cell, temp_k, mass_kg=mass_kg, n_paths=128, background_fraction=bg_frac, seed=0,
        axial_velocity_mixture=AxialVelocityMixture((), (), maxwell_fraction=1.0),
    )
    for pr, pu in zip(ref.paths, unmix.paths):
        assert pu == pr

    # Small run proves no post-renormalization.
    small = cylinder_importance_paths(
        cell, temp_k, mass_kg=mass_kg, n_paths=64, background_fraction=bg_frac, seed=0,
        axial_velocity_mixture=mix,
    )
    assert abs(small.total_weight - 1.0) > 1e-7

    # N=1024 checks strict bounds, sum(w), moments, core density, flux, and boundaries.
    pset = cylinder_importance_paths(
        cell, temp_k, mass_kg=mass_kg, n_paths=1024, background_fraction=bg_frac, seed=0,
        axial_velocity_mixture=mix,
    )
    w = np.array([p.weight for p in pset.paths])
    v = np.array([p.velocity_m_s for p in pset.paths])
    starts = np.array([p.position_m for p in pset.paths])
    durs = np.array([p.duration_s for p in pset.paths])
    assert np.all(w > 0.0)
    assert float(np.max(w)) <= (1.0 / (bg_frac * m_frac * 1024)) * (1.0 + 1e-12)
    assert abs(pset.total_weight - 1.0) < 0.01
    assert abs(float(w @ v[:, 2]) / sigma) < 0.03
    assert float(w @ (v[:, 2] ** 2)) / (sigma * sigma) == pytest.approx(1.0, rel=0.03)

    su, sw = _chord_gauss_rule(128)
    pts = starts[:, None, :] + (durs[:, None] * su[None, :])[:, :, None] * v[:, None, :]
    xx, yy, zz = pts[:, :, 0], pts[:, :, 1], pts[:, :, 2]
    assert float(w @ ((xx * xx + yy * yy) @ sw)) == pytest.approx(0.5 * cell.radius_m ** 2, rel=0.03)
    assert float(w @ (zz @ sw)) == pytest.approx(0.5 * cell.length_m, rel=0.03)
    core_d = float(w @ (((xx * xx + yy * yy) <= wp * wp) @ sw)) / ((wp / cell.radius_m) ** 2)
    assert core_d == pytest.approx(1.0, rel=0.04)

    area_tot = 2.0 * math.pi * cell.radius_m ** 2 + 2.0 * math.pi * cell.radius_m * cell.length_m
    flux_exact = (sigma / math.sqrt(2.0 * math.pi)) * area_tot
    assert pset.flux_per_density_m3_s == pytest.approx(flux_exact, rel=0.08)

    for p in pset.paths:
        hit = intersect_cell(cell, p.position_m, p.velocity_m_s)
        assert hit is not None
        assert abs(hit[0]) <= LIMITS.relative_boundary_hit * p.duration_s + 1e-14
        assert abs(hit[1] - p.duration_s) <= LIMITS.relative_boundary_hit * p.duration_s + 1e-14

    # Far-tail Lorentzian center stays finite and strictly positive (_atan_diff stability).
    far = cylinder_importance_paths(
        cell, temp_k, mass_kg=mass_kg, n_paths=128, background_fraction=bg_frac, seed=3,
        axial_velocity_mixture=AxialVelocityMixture(
            centers_m_s=(5000.0,), widths_m_s=(2.0,), maxwell_fraction=0.5,
        ),
    )
    wf = np.array([p.weight for p in far.paths])
    assert np.all(np.isfinite(wf)) and np.all(wf > 0.0)
    assert float(np.max(wf)) <= (1.0 / (bg_frac * 0.5 * 128)) * (1.0 + 1e-12)

    # Combined antithetic + split_axis + axial_velocity_mixture keeps exact <v> = 0.
    combo = cylinder_importance_paths(
        cell, temp_k, mass_kg=mass_kg, n_paths=128, background_fraction=bg_frac, seed=1,
        antithetic=True, split_axis=1, axial_velocity_mixture=mix,
    )
    assert len(combo) == 256
    wc = np.array([p.weight for p in combo.paths])
    vc = np.array([p.velocity_m_s for p in combo.paths])
    np.testing.assert_allclose(wc @ vc, 0.0, atol=1e-13 * sigma)


def test_cylinder_importance_paths_velocity_mixture_resolves_narrow_voigt_resonance():
    setup = comparison_setup("Sim", radius_m=0.010)
    cell = setup.cell.sampled(3.0 * setup.pump.waist_m)
    temp_k = 328.15
    sigma = math.sqrt(1.380649e-23 * temp_k / constants.MASS_85RB)
    v0 = -300.0
    h = 2.3
    slope = -0.0056
    sigma_eff = sigma * math.sqrt(1.0 + slope * slope)
    exact_voigt = float(
        wofz(complex(v0, h) / (math.sqrt(2.0) * sigma_eff)).real
        / (math.sqrt(2.0 * math.pi) * sigma_eff)
    )

    def eval_err(pset) -> float:
        w = np.array([p.weight for p in pset.paths])
        v = np.array([p.velocity_m_s for p in pset.paths])
        dv = v[:, 2] - v0 - slope * v[:, 0]
        g = (h / math.pi) / (dv * dv + h * h)
        est = float(w @ g)
        return abs(est - exact_voigt) / exact_voigt

    mix = AxialVelocityMixture(
        centers_m_s=(v0,), widths_m_s=(h,), maxwell_fraction=0.5, vx_slopes=(slope,)
    )
    err_mix = eval_err(
        cylinder_importance_paths(
            cell, temp_k, n_paths=1024, background_fraction=0.25, seed=0,
            axial_velocity_mixture=mix,
        )
    )
    err_plain = eval_err(
        cylinder_importance_paths(
            cell, temp_k, n_paths=1024, background_fraction=0.25, seed=0,
        )
    )
    assert err_mix < 0.01
    assert err_plain > 5.0 * err_mix


def test_cylinder_importance_paths_new_option_validation():
    cell = Cell(length_m=0.012, radius_m=0.004)
    for bad_axis in (-1, 5, True, 1.5, "1"):
        with pytest.raises(ValueError):
            cylinder_importance_paths(cell, 300.0, split_axis=bad_axis)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        cylinder_importance_paths(cell, 300.0, axial_velocity_mixture="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        AxialVelocityMixture(centers_m_s=(0.0,), widths_m_s=(5.0,), maxwell_fraction=0.0)
    with pytest.raises(ValueError):
        AxialVelocityMixture(centers_m_s=(0.0,), widths_m_s=(5.0,), maxwell_fraction=1.1)
    with pytest.raises(ValueError):
        AxialVelocityMixture(centers_m_s=(), widths_m_s=(), maxwell_fraction=0.5)
    with pytest.raises(ValueError):
        AxialVelocityMixture(centers_m_s=(0.0,), widths_m_s=(0.0,), maxwell_fraction=0.5)
    with pytest.raises(ValueError):
        AxialVelocityMixture(centers_m_s=(0.0, 10.0), widths_m_s=(5.0, 5.0, 5.0))
    with pytest.raises(ValueError):
        AxialVelocityMixture(
            centers_m_s=(0.0, 10.0), widths_m_s=(5.0, 5.0), component_weights=(0.5,)
        )
    with pytest.raises(ValueError):
        AxialVelocityMixture(
            centers_m_s=(0.0, 10.0), widths_m_s=(5.0, 5.0), component_weights=(0.3, 0.3)
        )
    with pytest.raises(ValueError):
        AxialVelocityMixture(centers_m_s=(0.0, 10.0), widths_m_s=5.0, vx_slopes=(0.1,))
    with pytest.raises(ValueError):
        AxialVelocityMixture(centers_m_s=(0.0, 10.0), widths_m_s=5.0, vy_slopes=(0.1,))
    with pytest.raises(ValueError):
        AxialVelocityMixture(centers_m_s=(0.0,), widths_m_s=5.0, lorentz_cutoff_sigma=0.0)
