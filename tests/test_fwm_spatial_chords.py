"""Author tests for Node E (gabes.fwm_spatial_chords)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from gabes import constants
from gabes.fwm_spatial_chords import cylinder_inflow_paths, intersect_cell
from gabes.fwm_spatial_contracts import Cell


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
