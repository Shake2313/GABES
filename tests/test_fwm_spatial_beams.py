"""Author tests for Node B (gabes.fwm_spatial_beams)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from gabes import constants, paraxial
from gabes.fwm_spatial_beams import (
    beam_axis_xy,
    beam_field,
    beam_parameters,
    beam_radius_m,
    sample_beam_envelope,
    transverse_crossing_paths,
)
from gabes.fwm_spatial_contracts import Beam

WAVELENGTH_M = 795e-9


def test_beam_axis_parameters_and_gaussian_field_match_paraxial():
    beam = Beam(
        waist_m=330e-6,
        focus_z_m=0.006,
        crossing_z_m=0.006,
        offset_xy_m=(50e-6, -20e-6),
        angle_rad=math.radians(0.32),
    )
    z = 0.012
    x_exp = 50e-6 + (z - 0.006) * math.tan(beam.angle_rad)
    assert beam_axis_xy(beam, z) == pytest.approx((x_exp, -20e-6), abs=1e-15)

    p0 = beam_parameters(beam, 0.006, WAVELENGTH_M)
    assert p0.radius_m == pytest.approx(330e-6, rel=1e-15)
    assert math.isinf(p0.curvature_radius_m)
    assert p0.inv_curvature_m_inv == 0.0
    assert p0.gouy_phase_rad == 0.0

    # Match gabes.paraxial.gaussian_field at centered waist to machine precision
    centered = Beam(waist_m=330e-6, focus_z_m=0.006, crossing_z_m=0.006)
    grid = paraxial.ParaxialGrid.square(1.8e-3, 128)
    env_waist = beam_field(centered, grid, 0.006, WAVELENGTH_M, power_w=0.6)
    ref_waist = paraxial.gaussian_field(grid, 0.6, 330e-6, WAVELENGTH_M)
    np.testing.assert_allclose(env_waist, ref_waist, rtol=1e-13, atol=1e-13)

    # Propagate vacuum from waist by 10 cm and verify radius, curvature and Gouy phase
    dz = 0.10
    env_prop = beam_field(centered, grid, 0.006 + dz, WAVELENGTH_M, power_w=0.6)
    num = paraxial.propagate(
        env_waist, grid, wavelength_m=WAVELENGTH_M, length_m=dz, steps=4
    ).final_field
    norm = float(np.linalg.norm(env_prop))
    rel_err = float(np.linalg.norm(env_prop - num)) / norm
    assert rel_err < 1e-6

    assert beam_radius_m(centered, 0.006 + dz, WAVELENGTH_M) == pytest.approx(
        beam_parameters(centered, 0.006 + dz, WAVELENGTH_M).radius_m, rel=1e-15
    )


def test_grid_power_and_sample_beam_envelope_parity():
    beam = Beam(
        waist_m=330e-6,
        focus_z_m=0.004,
        crossing_z_m=0.006,
        offset_xy_m=(120e-6, -80e-6),
        angle_rad=math.radians(-0.45),
    )
    grid = paraxial.ParaxialGrid.square(2.4e-3, 128)
    z_m = 0.012
    power_w = 0.6
    field = beam_field(beam, grid, z_m, WAVELENGTH_M, power_w=power_w)
    integrated_power = float(np.sum(np.abs(field) ** 2)) * grid.pixel_area_m2
    assert integrated_power == pytest.approx(power_w, rel=1e-6)

    xx, yy = np.meshgrid(grid.x_m, grid.y_m)
    pos = np.stack((xx, yy, np.full_like(xx, z_m)), axis=-1)
    sampled = sample_beam_envelope(beam, pos, WAVELENGTH_M, power_w=power_w)
    np.testing.assert_allclose(sampled, field, rtol=1e-13, atol=1e-13)


def test_transverse_crossing_paths_weight_flux_and_power_convergence():
    beam = Beam(
        waist_m=530e-6,
        focus_z_m=0.00625,
        crossing_z_m=0.00625,
        offset_xy_m=(40e-6, -30e-6),
    )
    temp_k = 107.0 + 273.15
    mass_kg = constants.MASS_85RB
    # Independent SI 1D Maxwell velocity std sqrt(k_B T / m) (do not call thermal_speed).
    sigma = math.sqrt(1.380649e-23 * temp_k / mass_kg)

    # Show monotonic convergence of sum(weight) -> 1 without post-normalization
    coarse = transverse_crossing_paths(
        beam, temp_k, mass_kg=mass_kg, z_m=0.00625,
        n_impact=4, n_speed=4, n_axial=4, n_azimuth=4,
        impact_cut=4.0, speed_cut=4.0, axial_cut=3.0,
    )
    fine = transverse_crossing_paths(
        beam, temp_k, mass_kg=mass_kg, z_m=0.00625,
        n_impact=12, n_speed=16, n_axial=24, n_azimuth=8,
        impact_cut=4.0, speed_cut=8.0, axial_cut=6.0,
    )
    err_coarse = abs(coarse.total_weight - 1.0)
    err_fine = abs(fine.total_weight - 1.0)
    assert err_fine < err_coarse
    assert err_fine < 1e-6

    # Support disk area and exact analytic incoming flux per unit density & length
    r_sup = 4.0 * beam.waist_m
    assert fine.support_radius_m == pytest.approx(r_sup, rel=1e-15)
    assert fine.support_area_m2 == pytest.approx(math.pi * r_sup * r_sup, rel=1e-15)
    analytic_flux = 2.0 * r_sup * math.sqrt(0.5 * math.pi) * sigma
    assert fine.flux_per_density_length_m2_s == pytest.approx(analytic_flux, rel=1e-6)

    # Mean and variance of velocity components recover isotropic Maxwell distribution
    w = np.array([p.weight for p in fine.paths])
    v = np.array([p.velocity_m_s for p in fine.paths])
    mean_v = w @ v
    var_v = w @ (v * v)
    np.testing.assert_allclose(mean_v, 0.0, atol=1e-10 * sigma)
    np.testing.assert_allclose(var_v, sigma * sigma, rtol=1e-5)

    # Recover Gaussian beam power by chord time-averaging (no double residence factor).
    # Use n_impact=32 to resolve the Gaussian waist inside the 4*w0 support disk.
    power_set = transverse_crossing_paths(
        beam, temp_k, mass_kg=mass_kg, z_m=0.00625,
        n_impact=32, n_speed=16, n_axial=24, n_azimuth=1,
        impact_cut=4.0, speed_cut=8.0, axial_cut=6.0,
    )
    t_u = np.linspace(0.0, 1.0, 65)
    t_w = np.ones_like(t_u)
    t_w[0] = t_w[-1] = 0.5
    t_w /= np.sum(t_w)
    power_w = 0.6
    power_est = 0.0
    for p in power_set.paths:
        pts = p.at(t_u * p.duration_s)
        env = sample_beam_envelope(beam, pts, WAVELENGTH_M, power_w=power_w)
        power_est += p.weight * float(np.sum(t_w * (np.abs(env) ** 2)))
    power_est *= power_set.support_area_m2
    assert power_est == pytest.approx(power_w, rel=1e-4)


def test_transverse_crossing_paths_and_beam_reject_bad_inputs():
    beam = Beam(waist_m=300e-6, focus_z_m=0.0, crossing_z_m=0.0)
    grid = paraxial.ParaxialGrid.square(1e-3, 16)
    with pytest.raises(TypeError):
        beam_axis_xy("not-a-beam", 0.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        beam_field(beam, "not-a-grid", 0.0, WAVELENGTH_M)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        beam_field(beam, grid, 0.0, -WAVELENGTH_M)
    with pytest.raises(ValueError):
        beam_field(beam, grid, 0.0, WAVELENGTH_M, power_w=-1.0)
    with pytest.raises(ValueError):
        transverse_crossing_paths(beam, -300.0)
    with pytest.raises(ValueError):
        transverse_crossing_paths(beam, 300.0, n_axial=0)
    with pytest.raises(ValueError):
        transverse_crossing_paths(beam, 300.0, n_azimuth=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        transverse_crossing_paths(beam, 300.0, impact_cut=float("nan"))
    with pytest.raises(ValueError):
        sample_beam_envelope(beam, np.zeros((4, 2)), WAVELENGTH_M)
