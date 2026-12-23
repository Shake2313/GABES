"""Analytic checks of transport against the optical propagation direction."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import cumulative_trapezoid

from gabes.fwm_spatial_beams import transverse_crossing_paths
from gabes.fwm_spatial_chords import cylinder_inflow_paths
from gabes.fwm_spatial_contracts import LIMITS, Path, comparison_setup
from gabes.fwm_spatial_global_solve import solve_global
from gabes.fwm_spatial_history import Sources
from gabes.fwm_spatial_local import Controls, _Group, _solve, solve_local
from gabes.fwm_spatial_modes import project
from gabes.paraxial import ParaxialGrid


def _sources(time, pump, weak):
    return Sources(pump, weak, dict(state_valid=True, minimum_pump_eigenvalue=0.,
                                   max_pump_hermiticity_error=0., max_response_trace_error=0.,
                                   max_pump_trace_error=0., max_grating_step_rad=0.,
                                   max_time_step_s=np.diff(time).max(), steps=len(time)-1))


def _axial(signs, kappa, n, *, initial=None, relaxation=1.):
    # Uniform periodic square. Atoms carry the integral of the weak field
    # seen since entry. At x=z/L this gives E'(x) = kappa int_entry^x E ds
    # where ds is nonnegative distance regardless of the velocity sign.
    setup = comparison_setup("Sim", radius_m=.004)
    grid = ParaxialGrid.square(.001, 8)
    length = setup.cell.length_m
    faces = np.linspace(0., length, n+1)
    speed = 250.
    area = grid.pixel_area_m2*np.prod(grid.shape)
    weight = grid.pixel_area_m2/(area*len(signs))
    rays = tuple(Path((x, y, 0. if sign > 0 else length), (0., 0., sign*speed),
                      length/speed, weight)
                 for x in grid.x_m for y in grid.y_m for sign in signs)
    groups = [_Group(rays, np.sqrt(area)/2, (0., 0.), area*length, None)]
    modes = np.full(grid.shape+(2,), area**-.5)
    pump = np.full(grid.shape, np.sqrt(setup.pump_power_w/area))
    k = 2*np.pi/setup.wavelengths_m
    scale = kappa/(.5j*np.array([k[1], -k[2]])[:, None]*length)

    def response(setup, path, t, p, weak):
        if weak is not None:
            weak = scale*cumulative_trapezoid(weak, t/t[-1], axis=0, initial=0.)
        return _sources(t, np.zeros_like(p), weak)

    return _solve(setup, grid, faces, groups, Controls(1, relaxation=relaxation),
                  initial=initial, response=response, entrance=(pump, modes[..., None]*np.eye(2)),
                  receiver=lambda setup, grid, weak: project(weak, modes, grid))


@pytest.mark.parametrize("signs,kappa,exact", [
    ((1,), .64, np.cosh(.8)),
    ((-1,), .64, 1./np.cos(.8)),
    ((-1, 1), .64, 1.16/.84),
    ((-1,), 2.2, 1./np.cos(np.sqrt(2.2))),
])
def test_transport_of_memory_in_both_directions(signs, kappa, exact):
    # Forward: E''=kappa E, E'(0)=0. Backward: E''=-kappa E,
    # E'(1)=0. Equal mixture: constant slope proportional to mean E.
    errors = []
    for n in (32, 64):
        sol = _axial(signs, kappa, n)
        assert sol.fixed_point_converged and sol.weak_residual <= LIMITS.residual
        np.testing.assert_allclose(sol.occupancy, 1., atol=1e-12)
        errors.append(np.max(abs(sol.receiver.transfer/exact - np.eye(2))))
    if len(signs) == 1:
        assert 3.7 < errors[0]/errors[1] < 4.3
    assert errors[-1] < 1.e-3


def test_distinct_initial_field_and_relaxation():
    cold = _axial((-1,), .8, 16)
    other = _axial((1,), .3, 16)
    warm = _axial((-1,), .8, 16, initial=other, relaxation=.4)
    assert cold.fixed_point_converged and warm.fixed_point_converged
    np.testing.assert_allclose(cold.weak.field, warm.weak.field, atol=1e-6, rtol=1e-6)


def _transverse(n=2):
    s = comparison_setup("Sim", radius_m=.004)
    grid = ParaxialGrid.square(.0027, 64)
    z = np.linspace(0., s.cell.length_m, n+1)
    slices = tuple(transverse_crossing_paths(s.pump, s.temperature_k, z_m=mid,
                                            n_impact=2, n_speed=1, n_axial=1,
                                            n_azimuth=2, impact_cut=2.,
                                            speed_cut=3., axial_cut=3.)
                   for mid in .5*(z[1:]+z[:-1]))
    volume = s.cell.sampled(2.*s.pump.waist_m)
    rays = cylinder_inflow_paths(volume, s.temperature_k, n_window_radius=1, n_window_azimuth=2,
                                 n_wall_z=1, n_wall_azimuth=2, n_normal_speed=2,
                                 n_tangent_speed=1, n_velocity_azimuth=2, speed_cut=3.)
    return s, grid, z, slices, rays


def _mock(setup, path, t, p, weak):
    # Modest complex susceptibility, opposite material signs supplied by engine.
    return _sources(t, 2e-9j*p, None if weak is None else (1.-1j)*1e-9*weak)


def test_vz_zero_matches_local_and_uses_weight_once():
    s, grid, z, slices, rays = _transverse()
    paths = tuple(replace(p, weight=p.weight/len(slices)) for group in slices for p in group)
    assert all(p.velocity_m_s[2] == 0. for p in paths)
    rays = replace(rays, paths=paths)
    controls = Controls(3, max_calls=12)
    local = solve_local(s, grid, z, slices, controls, response=_mock)
    result = solve_global(s, grid, z, rays, controls, initial=local, response=_mock)
    assert result.fixed_point_converged and result.status == "UNRESOLVED"
    assert result.occupancy_error >= 1.
    np.testing.assert_allclose(result.occupancy, local.occupancy, rtol=1e-12)
    np.testing.assert_allclose(result.receiver.transfer, local.receiver.transfer, atol=2e-7)
    assert np.max(abs(result.diagnostics["transfer_change_from_initial"])) < 2e-7
    assert result.diagnostics["upstream_weight"] == result.diagnostics["downstream_weight"] == 0.


def test_finite_cell_signed_motion_and_chord_guard():
    s, grid, z, slices, rays = _transverse()
    controls = Controls(3, max_calls=15)
    result = solve_global(s, grid, z, rays, controls, initial=None, response=_mock)
    assert result.fixed_point_converged
    info = result.diagnostics
    assert info["upstream_weight"] > 0. and info["downstream_weight"] > 0.
    assert info["initial_guess"] == "vacuum"
    measured = result.occupancy.sum()*grid.pixel_area_m2*z[1]/rays.cell.volume_m3
    assert measured == pytest.approx(rays.total_weight)
    assert result.status == "UNRESOLVED"
    for bad in (replace(rays, paths=()), replace(rays, temperature_k=s.temperature_k+1.),
                replace(rays, cell=replace(rays.cell, length_m=1.)),
                replace(rays, paths=(replace(rays[0], duration_s=rays[0].duration_s*.9),))):
        with pytest.raises(ValueError):
            solve_global(s, grid, z, bad, controls, initial=None, response=_mock)
    with pytest.raises(ValueError, match="initial solution"):
        solve_global(s, grid, z, rays, controls, response=_mock,
                     initial=replace(result, weak_residual=1.))
