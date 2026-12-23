"""Author controls on the local backend, including two complex incident drives."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.linalg import expm

from gabes.fwm_spatial_beams import transverse_crossing_paths
from gabes.fwm_spatial_contracts import LIMITS, Path, comparison_setup
from gabes.fwm_spatial_history import Sources
from gabes.fwm_spatial_local import (Controls, _Group, _solve, _weak_map_solve, local_budget,
                                     solve_local)
from gabes.fwm_spatial_modes import project
from gabes.paraxial import ParaxialGrid


def _plane_case(nz=12, scale=1., controls=None):
    s = comparison_setup("Sim", radius_m=.01)
    grid = ParaxialGrid.square(.001, 8)
    z = np.linspace(0., s.cell.length_m, nz+1)
    dx = grid.x_m[1]-grid.x_m[0]
    start = grid.x_m[0]-dx/2
    width = dx*len(grid.x_m)
    groups = [_Group(tuple(Path((start, y, mid), (200., 0., 0.), width/200., 1/8)
                           for y in grid.y_m), width/2, (0., 0.), width**2, j)
              for j, mid in enumerate(.5*(z[1:]+z[:-1]))]
    pump = np.full(grid.shape, np.sqrt(s.pump_power_w)/width)
    modes = np.full(grid.shape+(2,), 1./width)
    launch = modes[..., None]*np.eye(2)
    k = 2*np.pi/s.wavelengths_m
    drift = scale * np.array([[-.015+.013j, .022+.027j],
                              [.017-.009j, -.011-.053j]])
    pump_drift = scale*(-.06+.03j)

    def response(setup, path, time, p, weak):
        a = pump_drift*p/(.5j*k[0]*z[-1])
        b = None if weak is None else ((drift @ weak) /
            (.5j*np.array([k[1],-k[2]])[:,None]*z[-1]))
        return Sources(a, b, dict(state_valid=True, minimum_pump_eigenvalue=0.,
                                    max_pump_hermiticity_error=0., max_response_trace_error=0.,
                                    max_pump_trace_error=0., max_grating_step_rad=0.,
                                    max_time_step_s=np.diff(time).max(), steps=len(time)-1))

    sol = _solve(s, grid, z, groups, controls or Controls(steps=4),
                 response=response, entrance=(pump, launch),
                 receiver=lambda setup, grid, weak: project(weak, modes, grid))
    return sol, expm(drift), pump*np.exp(pump_drift)


def test_uniform_plane_matrix_and_dark_density():
    sol, transfer, pump = _plane_case(nz=16)
    assert sol.fixed_point_converged
    np.testing.assert_allclose(sol.occupancy, 1., atol=1e-12)
    np.testing.assert_allclose(sol.pump.field[-1], pump, rtol=LIMITS.relative_uniform)
    assert np.linalg.norm(sol.receiver.transfer-transfer) < LIMITS.relative_uniform
    assert sol.weak_calls < 12
    assert sol.status == "UNRESOLVED"  # periodic plane waves reach the outer edge


def test_no_false_pass_for_small_damping_or_capped_iterations():
    sol, _, _ = _plane_case(controls=Controls(3, max_calls=2, relaxation=1.e-10))
    assert sol.status == "UNCONVERGED" and sol.pump_calls == 2
    assert sol.receiver is None and sol.weak_calls == 0
    assert sol.pump_residual > .001
    with pytest.raises(ValueError):
        Controls(3, max_calls=101)


def test_real_dark_slice_and_sampling_support():
    s = replace(comparison_setup("Sim", radius_m=.01), pump_power_w=0.)
    grid = ParaxialGrid.square(.0027, 64)
    z = [0., s.cell.length_m]
    paths = transverse_crossing_paths(s.pump, s.temperature_k, z_m=z[-1]/2,
                                      n_impact=1, n_speed=1, n_axial=1, n_azimuth=2)
    result = solve_local(s, grid, z, [paths], Controls(4, max_calls=1))
    assert result.weak_calls == result.pump_calls == 1
    assert not result.fixed_point_converged
    assert result.occupancy_error >= 1.
    np.testing.assert_array_equal(result.pump.field, 0.)
    with pytest.raises(ValueError):
        solve_local(s, grid, z, [replace(paths, z_m=0.)], Controls(4))
    with pytest.raises(ValueError):
        solve_local(s, grid, z, [], Controls(4))


def test_no_material_work_and_weak_call_cap():
    sol, _, _ = _plane_case(nz=2, scale=0., controls=Controls(3, max_calls=1))
    assert sol.fixed_point_converged
    assert (sol.pump_calls, sol.weak_calls) == (1, 1)
    np.testing.assert_allclose(sol.receiver.transfer, np.eye(2), atol=1e-12)
    assert sol.budget.net.cumulative == 0.
    assert sol.budget.resolved_against(sol.budget)


def test_nonnormal_true_residual_belongs_to_the_returned_stack():
    start = np.zeros((3, 2), complex)
    start[0] = 1.
    vacuum = SimpleNamespace(field=start)

    def propagate(value):
        field = start.copy()
        field[1] = 2e-8*value[0]
        field[2] = 2000.*value[1]
        return SimpleNamespace(field=field)

    for cap in (1, 2, 8):
        result, residual, calls = _weak_map_solve(propagate, vacuum, start, cap, 1.)
        check = propagate(result.field).field
        measured = np.linalg.norm(check-result.field)/np.linalg.norm(check)
        assert calls <= cap
        if cap == 1:
            assert np.isinf(residual)
        else:
            assert residual == pytest.approx(measured)
            assert residual > LIMITS.residual


def test_fixed_position_energy_and_dark_pixels():
    def evaluate(delta, power=1., seed=1.):
        pump = SimpleNamespace(incident_material_intensity_w_m2=np.full(delta.shape[:-1], power),
                               field=np.full((1,1,1), np.sqrt(power)))
        weak = SimpleNamespace(material_power_density_change_w_m2=np.stack([delta, delta*0.], -1))
        return local_budget(pump, weak, seed)
    previous = None
    for count in [2, 8, 64]:
        intensity = np.exp(np.linspace(0, .4, count+1))
        work = np.diff(intensity)[:, None, None, None]*np.array([1., 0.])
        result = evaluate(work, power=50.)
        assert result.net.cumulative == pytest.approx(np.expm1(.4)/50.)
        assert result.net.entrance_referenced == pytest.approx(result.net.cumulative)
        assert not result.weak_limit_exceeded and not result.budget_exceeded
        if previous:
            assert result.net.stable_against(previous.net)
            assert result.net.per_step < previous.net.per_step
        previous = result

    canceled = evaluate(np.array([[[[1.01, -1.]]]]))
    assert canceled.weak_limit_exceeded and not canceled.budget_exceeded
    assert canceled.net.cumulative == pytest.approx(.01)
    assert canceled.positive_arms.cumulative == pytest.approx(1.01)
    dark = evaluate(work, power=0.)
    assert dark.net.cumulative == np.inf and dark.net.dark_fraction == 1.
    assert not dark.net.stable_against(dark.net)
    assert dark.budget_exceeded
    assert evaluate(work, power=0., seed=0.).net.cumulative == 0.


def test_local_envelopes_and_grating_phase_share_one_z():
    from gabes.fwm_spatial_local import _Material

    s = comparison_setup("Sim", radius_m=.01)
    grid = ParaxialGrid.square(.001, 8)
    z = np.array([0., s.cell.length_m])
    mid = z[-1]/2
    width = np.sqrt(grid.pixel_area_m2)
    path = Path((0., 0., mid), (120., 0., 300.), width/120., 1.)
    group = _Group((path,), width, (0., 0.), grid.pixel_area_m2, 0)
    from gabes.fwm_spatial_history import path_response
    material = _Material(s, grid, z, (group,), 8, path_response)
    p = np.full((2,)+grid.shape, 10.+1.j)
    w = np.ones(p.shape+(2, 2), complex)
    material(p, w)
    # q_z v_z would be nonzero for this path. Only q_x v_x contributes.
    k = s.wavevectors_rad_m
    qv = np.max(abs(k[1:, 0]-k[0, 0]))*120.
    d = material.diagnostics
    assert d["max_grating_step_rad"] == pytest.approx(qv*d["max_time_step_s"])


def test_radau_stage_gather_and_deposition_at_nonuniform_faces():
    from gabes.fwm_spatial_atom_fast import RADAU_NODES
    from gabes.fwm_spatial_local import _Material

    s = comparison_setup("Sim", radius_m=.01)
    grid = ParaxialGrid.square(.001, 8)
    z = np.array([0., s.cell.length_m])
    width = np.sqrt(grid.pixel_area_m2)
    x = grid.x_m[3]
    y = grid.y_m[3]
    path = Path((x, y, 0.), (100., 0., 200.), width/100., 1.)
    group = _Group((path,), width, (x, y), grid.pixel_area_m2, 0)
    pump = np.zeros((2,)+grid.shape, complex)
    pump[:, 3, 3:5] = np.array([[.1j, 2.+.2j], [2.-.1j, 4.-.2j]])
    weak = pump[..., None, None]*np.eye(2)

    def stages(setup, path, time, p, w, *, stage_samples):
        a, b = stage_samples
        ts = time[:-1, None]+RADAU_NODES*np.diff(time)[:, None]
        np.testing.assert_allclose(a, 1.+2.*ts/time[-1], atol=1e-13)
        np.testing.assert_allclose(a[:, -1], p[1:])
        mean = np.ones(len(time)-1)
        arm = None
        if w is not None:
            np.testing.assert_allclose(b, a[..., None, None]*np.eye(2))
            arm = mean[:, None, None]*np.eye(2)
        d = dict(state_valid=True, minimum_pump_eigenvalue=0., max_pump_trace_error=0.,
                 max_pump_hermiticity_error=0., max_response_trace_error=0.,
                 max_grating_step_rad=0., max_time_step_s=time[-1], steps=len(mean))
        # Endpoints deliberately zero. Only the supplied means can contribute.
        return Sources(p*0., None if w is None else w*0., d, mean, arm)

    material = _Material(s, grid, z, (group,), 3, stages, "radau5")
    k = 2*np.pi/s.wavelengths_m
    np.testing.assert_allclose(material(pump)[0, 3, 3:5], .25j*k[0])
    actual = material(pump, weak)
    expected = .25j*np.diag([k[1], -k[2]])
    for ix in (3, 4):
        np.testing.assert_allclose(actual[0, 3, ix], expected)
    with pytest.raises(ValueError, match="integrator"):
        Controls(5, integrator="unknown")


def test_path_workers_preserve_deposit_order():
    s = replace(comparison_setup("Sim", radius_m=.01), pump_power_w=0.)
    grid = ParaxialGrid.square(.0027, 64)
    z = [0., s.cell.length_m]
    paths = transverse_crossing_paths(s.pump, s.temperature_k, z_m=z[-1]/2,
                                      n_impact=2, n_speed=1, n_axial=2, n_azimuth=2)
    controls = Controls(3, max_calls=1)
    a = solve_local(s, grid, z, [paths], controls)
    b = solve_local(s, grid, z, [paths], replace(controls, workers=2))
    np.testing.assert_array_equal(a.occupancy, b.occupancy)
    np.testing.assert_array_equal(a.weak.field, b.weak.field)
    assert a.diagnostics["workers"] == 1 and b.diagnostics["workers"] == 2
    with pytest.raises(ValueError):
        replace(controls, workers=0)


def _unit_modal_setup():
    s = comparison_setup("Sim", radius_m=.004)
    s = replace(s, probe=s.pump, conjugate=s.pump)
    grid = ParaxialGrid.square(.0027, 64)
    return s, grid


def _echo(setup, path, time, p, weak, *, stage_samples=None):
    """Synthetic local response proportional to the sampled drive."""
    d = dict(state_valid=True, minimum_pump_eigenvalue=0., max_pump_trace_error=0.,
             max_pump_hermiticity_error=0., max_response_trace_error=0.,
             max_grating_step_rad=0., max_time_step_s=np.diff(time).max(), steps=len(time)-1)
    if stage_samples is None:
        return Sources(p, weak, d)
    # Poison endpoints and interval means. A modal receiver must use
    # the unaveraged collocation samples and the receiver at those stages.
    return Sources(p*0., None if weak is None else weak*0., d,
                   np.zeros_like(time[:-1]), None, *stage_samples)


@pytest.mark.parametrize("integrator", ["sdirk2", "radau5"])
def test_modal_transit_gather_and_deposit_with_exact_gaussian_overlap(integrator):
    from gabes.fwm_spatial_local import _Material

    s, grid = _unit_modal_setup()
    z = np.array([0., s.cell.length_m])
    w = s.pump.waist_m
    # One full-diameter transit. Along y a single Gauss-Hermite node
    # integrates the fundamental-mode intensity exactly.
    width = 12*w
    area = width*w*np.sqrt(np.pi/2)
    path = Path((-width/2, 0., z[1]/2), (200., 0., 400.), width/200., 1.)
    group = _Group((path,), width/2, (0., 0.), area, 0)
    m = _Material(s, grid, z, (group,), 96, _echo, integrator, mode_order=0)
    u = np.sqrt(2/np.pi)/w*np.exp(-grid.radius_squared_m2/w**2)
    p = np.stack((u*(1.+1j), u*(2.-1j)))
    basis = np.array([[1j, .5-.2j], [.9+.4j, -2j]])
    weak = p[..., None, None]*basis
    ks = 2*np.pi/s.wavelengths_m
    np.testing.assert_allclose(m(p)[0], .5j*ks[0]*1.5*u, rtol=2e-12)
    expected = (.5j*1.5*u[..., None, None]*np.array([ks[1], -ks[2]])[:, None]*basis)
    np.testing.assert_allclose(m(p, weak)[0], expected, rtol=2e-12)
    assert m.occupancy_error < 1.e-12
    assert m.diagnostics["grid_occupancy_error"] > 1.
    assert m.diagnostics["mode_count"] == 1
    assert m.diagnostics["mode_grid_error"] < 1.e-12
    assert m.diagnostics["steps"] == 96
    # The two outer ends of the trajectory lie beyond the FFT box.
    assert m.occupancy[0, -1, -1] == 0.


def _vacuum_response(setup, path, time, p, weak, *, stage_samples=None):
    zeros = None if stage_samples is None else tuple(
        None if a is None else 0.*a for a in stage_samples)
    return _echo(setup, path, time, 0.*p, None if weak is None else 0.*weak,
                 stage_samples=zeros)


def test_modal_density_preflight_matches_both_axial_directions_and_detects_missing_modes():
    from gabes import constants
    from gabes.fwm_spatial_chords import CylinderPathSet
    from gabes.fwm_spatial_global_solve import solve_global
    from gabes.fwm_spatial_local import density_preflight

    s, grid = _unit_modal_setup()
    z = np.linspace(0., s.cell.length_m, 4)
    # Two window paths with opposite velocities and exact HG00 weight.
    # They cannot integrate any first-order intensity (zero on axis).
    weight = .5*(s.pump.waist_m/s.cell.radius_m)**2
    paths = tuple(Path((0., 0., z[i]), (0., 0., v), z[-1]/abs(v), weight/2)
                  for i, v in ((0, 135.), (-1, -240.)))
    rays = CylinderPathSet(paths, s.cell, s.temperature_k, constants.MASS_85RB, 1., 1., 0.)
    controls = Controls(2, mode_order=0, integrator="radau5")
    for order in (0, 1):
        params = replace(controls, mode_order=order)
        free = density_preflight(s, grid, z, rays, params)
        solution = solve_global(s, grid, z, rays, params, initial=None, response=_vacuum_response)
        assert solution.fixed_point_converged
        assert free.occupancy_error == solution.occupancy_error
        assert free.grid_occupancy_error == solution.diagnostics["grid_occupancy_error"]
        assert free.grid_occupancy_error > 1.
        assert free.mode_grid_error < 1.e-12
        np.testing.assert_array_equal(free.occupancy, solution.occupancy)
        assert free.resolved == (order == 0)
        assert solution.status == ("REFINEMENT_REQUIRED" if order == 0 else "UNRESOLVED")
        np.testing.assert_allclose(solution.receiver.transfer, np.eye(2), atol=LIMITS.mode)
    with pytest.raises(ValueError):
        replace(controls, mode_order=True)
    with pytest.raises(ValueError):
        replace(controls, mode_order=-1)


def test_modal_local_preflight_pixel_control_and_worker_order():
    from gabes.fwm_spatial_local import density_preflight

    s, grid = _unit_modal_setup()
    z = [0., s.cell.length_m]
    paths = transverse_crossing_paths(s.pump, s.temperature_k, z_m=z[-1]/2,
                                     n_impact=2, n_speed=1, n_axial=2, n_azimuth=2)
    c = Controls(5, mode_order=2, max_calls=1)
    pixel = density_preflight(s, grid, z, [paths], replace(c, mode_order=None))
    modal = density_preflight(s, grid, z, [paths], c)
    assert pixel.mode_grid_error is None
    assert pixel.occupancy_error == pytest.approx(modal.grid_occupancy_error)
    a = solve_local(s, grid, z, [paths], c, response=_echo)
    b = solve_local(s, grid, z, [paths], replace(c, workers=2), response=_echo)
    assert a.occupancy_error == b.occupancy_error == modal.occupancy_error
    np.testing.assert_array_equal(a.pump.field, b.pump.field)
    assert a.diagnostics["mode_count"] == 6
