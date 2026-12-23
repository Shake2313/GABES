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


def _plane_case(nz=12, scale=1., controls=None, pump_phase=.03):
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
    pump_drift = scale*(-.06+1j*pump_phase)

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


def _short_modal_case(local):
    """Interior test chords of both signs. Only the middle two slabs are active."""
    from gabes.fwm_spatial_contracts import Beam, Cell, Setup

    s = Setup(310., 2*np.pi*.41e9, 2*np.pi*3e6, .003, 1e-9, Cell(.002, .002),
              Beam(.00035, .001, .001), Beam(.00021, .001, .001, angle_rad=.006),
              Beam(.00024, .001, .001, (.00003, 0.), angle_rad=-.005))
    grid = ParaxialGrid.square(.002, 40)
    z = np.linspace(0., s.cell.length_m, 5)
    paths = tuple(Path((-.00025, sign*.00008, .001-sign*.00035),
                       (180., 25., sign*280.), 2.5e-6, .5) for sign in (-1., 1.))
    groups = [_Group(paths, .0005, (0., 0.), 2.e-7, 1)] if local else [
        _Group(paths, .0005, (0., 0.), 4.e-10, None)]
    return s, grid, z, groups


def _random_drives(basis):
    rng = np.random.default_rng(292)
    shape = (len(basis.z_m), basis.count)

    def complex_normal(dims):
        return rng.normal(size=dims)+1j*rng.normal(size=dims)

    pump = basis.synthesize(.01*complex_normal(shape))
    weak = basis.synthesize(complex_normal(shape+(2, 2)))
    return pump, weak


@pytest.mark.parametrize("local", [True, False])
def test_fixed_pump_operator_matches_zeeman_for_random_complex_columns(local):
    from gabes.fwm_spatial_history import path_response
    from gabes.fwm_spatial_local import _Material
    from gabes.fwm_spatial_modal_operator import build_operator

    s, grid, z, groups = _short_modal_case(local)
    m = _Material(s, grid, z, groups, 24, path_response, "radau5", mode_order=1)
    pump, weak = _random_drives(m.basis)
    expected = m(pump, weak)
    assert np.linalg.norm(expected) > 0.
    diagnostics = dict(m.diagnostics)
    apply = build_operator(m, pump)
    assert m.diagnostics["operator_paths"] == 2
    # The slice uses one set of columns for its two faces. The two
    # finite-cell trajectories each cross one internal face in opposite
    # directions. Three of the five faces carry active drive columns.
    cols = 6 if local else 18
    assert m.diagnostics["operator_max_columns"] == cols
    assert m.diagnostics["operator_columns"] == 2*cols
    assert m.diagnostics["operator_bytes"] == 16*4*6*5*6
    assert diagnostics["max_grating_step_rad"] == m.diagnostics["max_grating_step_rad"]
    assert np.linalg.norm(apply(weak)-expected) < 1e-12*np.linalg.norm(expected)
    # Rebuilding changes the susceptibility without invalidating the old map.
    other = build_operator(m, 0.*pump)
    assert np.linalg.norm(other(weak)-expected) > 1e-5*np.linalg.norm(expected)
    mix = np.array([[1.+.3j, 0.], [-.4, 2.j]])
    assert np.linalg.norm(apply(weak@mix)-expected@mix) < 1e-12*np.linalg.norm(expected)


def _causal_response(setup, path, time, p, weak, *, stage_samples):
    """Manufactured complex arm mixing with time-ordered memory."""
    pump, drive = stage_samples
    stages = None
    if weak is not None:
        drift = np.array([[1.+.7j, -.3j], [.2-.6j, .5j]])
        weight = (np.diff(time)/time[-1])[:, None, None, None]
        stages = 2.e-7*(drift @ np.cumsum(weight*drive, axis=0))
    return _echo(setup, path, time, p, weak, stage_samples=(pump*0., stages))


@pytest.mark.parametrize("direction", [-1, 1])
def test_operator_transports_one_face_drive_across_an_undriven_layer(direction):
    from gabes.fwm_spatial_local import _Material
    from gabes.fwm_spatial_modal_operator import build_operator

    s, grid, z, groups = _short_modal_case(False)
    group = groups[0]
    path = next(p for p in group.paths if direction*p.velocity_m_s[2] > 0.)
    m = _Material(s, grid, z, [replace(group, paths=(path,))], 8, _causal_response,
                  "radau5", mode_order=1)
    pump, weak = _random_drives(m.basis)
    origin, dest = (1, 2) if direction == 1 else (3, 1)
    weak[np.arange(len(z)) != origin] = 0.
    direct = m(pump, weak)
    assert np.linalg.norm(direct[dest]) > 1e-4
    cached = build_operator(m, pump)(weak)
    np.testing.assert_allclose(cached, direct, rtol=1.e-12, atol=1.e-12)
    np.testing.assert_array_equal(cached[[0, 3]], 0.)


def test_fixed_pump_krylov_reuses_one_build_and_workers_preserve_order():
    s, grid = _unit_modal_setup()
    z = np.linspace(0., s.cell.length_m, 3)
    paths = [transverse_crossing_paths(s.pump, s.temperature_k, z_m=mid,
                                       n_impact=3, n_speed=1, n_axial=2, n_azimuth=2,
                                       speed_cut=3., axial_cut=2.)
             for mid in .5*(z[1:]+z[:-1])]
    c = Controls(8, mode_order=1, integrator="radau5")
    direct = solve_local(s, grid, z, paths, c, response=_causal_response)
    npaths = sum(len(group.paths) for group in paths)
    calls = []

    def counted(setup, path, time, p, weak, *, stage_samples):
        if weak is not None:
            calls.append(weak.shape[-1])
        return _causal_response(setup, path, time, p, weak, stage_samples=stage_samples)

    c = replace(c, cache_operator=True)
    cached = solve_local(s, grid, z, paths, c, response=counted)
    parallel = solve_local(s, grid, z, paths, replace(c, workers=2), response=_causal_response)
    assert calls == [6]*npaths
    assert not direct.diagnostics["cache_operator"]
    assert cached.diagnostics["cache_operator"] and cached.diagnostics["operator_build_s"] > 0.
    assert parallel.diagnostics["operator_paths"] == npaths
    assert direct.fixed_point_converged and cached.fixed_point_converged
    assert direct.weak_calls == cached.weak_calls > 2
    assert abs(direct.receiver.transfer[1, 0]) > 1e-6
    assert direct.occupancy_error == cached.occupancy_error
    np.testing.assert_allclose(direct.weak.field, cached.weak.field, atol=2.e-11, rtol=1.e-12)
    np.testing.assert_array_equal(cached.weak.field, parallel.weak.field)
    np.testing.assert_allclose(direct.receiver.transfer, cached.receiver.transfer, atol=1.e-12)


def test_modal_operator_rejects_unsupported_settings_and_missing_stage_sources():
    from gabes.fwm_spatial_local import _Material
    from gabes.fwm_spatial_modal_operator import build_operator

    with pytest.raises(ValueError, match="cache_operator"):
        Controls(5, mode_order=1, cache_operator=True)
    with pytest.raises(ValueError, match="cache_operator"):
        Controls(5, integrator="radau5", cache_operator=True)
    with pytest.raises(TypeError, match="cache_operator"):
        Controls(5, integrator="radau5", mode_order=1, cache_operator=1)

    def endpoints(setup, path, time, p, weak, *, stage_samples):
        return _echo(setup, path, time, p, weak)

    m = _Material(*_short_modal_case(False), 6, endpoints, "radau5", mode_order=0)
    pump, _ = _random_drives(m.basis)
    with pytest.raises(ValueError, match="stage sources"):
        build_operator(m, pump)


def test_global_cached_zeeman_preserves_unresolved_density_and_field_solution():
    from gabes import constants
    from gabes.fwm_spatial_chords import CylinderPathSet
    from gabes.fwm_spatial_global_solve import solve_global

    s, _, z, _ = _short_modal_case(False)
    grid = ParaxialGrid.square(.002, 56)
    paths = tuple(Path((-.00025, sign*.00008, .001-sign*.001),
                       (80., 12., sign*280.), .002/280., .01) for sign in (-1., 1.))
    rays = CylinderPathSet(paths, s.cell, s.temperature_k, constants.MASS_85RB, 1., 1., 0.)
    c = Controls(40, mode_order=1, integrator="radau5")
    direct = solve_global(s, grid, z, rays, c, initial=None)
    cached = solve_global(s, grid, z, rays, replace(c, cache_operator=True), initial=None)
    assert direct.fixed_point_converged and cached.fixed_point_converged
    assert direct.status == cached.status == "UNRESOLVED"
    assert direct.occupancy_error == cached.occupancy_error > LIMITS.relative_occupancy
    assert cached.diagnostics["state_valid"] and cached.diagnostics["operator_paths"] == 2
    assert cached.diagnostics["operator_max_columns"] == 30
    lagged = solve_global(s, grid, z, rays,
                          replace(c, cache_operator=True, lagged_pump=True), initial=None)
    assert lagged.fixed_point_converged and lagged.diagnostics["lagged_pump"]
    np.testing.assert_allclose(lagged.receiver.transfer, direct.receiver.transfer,
                               atol=1.e-6, rtol=1.e-6)
    assert np.linalg.norm(lagged.pump.field-direct.pump.field) < (
        2.e-6*np.linalg.norm(direct.pump.field))
    np.testing.assert_array_equal(cached.pump.field, direct.pump.field)
    np.testing.assert_allclose(cached.receiver.transfer, direct.receiver.transfer, atol=1.e-12,
                               rtol=1.e-12)
    assert np.linalg.norm(cached.weak.field-direct.weak.field) < 1e-12*np.linalg.norm(direct.weak.field)


def test_lagged_iteration_keeps_the_same_fixed_point_and_work():
    cfg = Controls(3)
    direct, _, _ = _plane_case(8, controls=cfg, pump_phase=4.7)
    fast, _, _ = _plane_case(8, controls=replace(cfg, lagged_pump=True), pump_phase=4.7)
    assert direct.fixed_point_converged and fast.fixed_point_converged
    assert fast.pump_calls < direct.pump_calls
    assert fast.diagnostics["lagged_pump"]
    # The discrete midpoint map has an exact rational solution.
    x = (-.06+4.7j)/16
    target = ((1+x)/(1-x))**np.arange(9)
    for sol in (direct, fast):
        np.testing.assert_allclose(sol.pump.field[:, 0, 0]/sol.pump.field[0, 0, 0],
                                   target, rtol=2e-6)
    np.testing.assert_allclose(fast.pump.field, direct.pump.field, rtol=2e-6)
    np.testing.assert_allclose(fast.pump.power_w, direct.pump.power_w, rtol=2e-6)


@pytest.mark.parametrize("mix", [False, True])
def test_stagnant_lagged_field_cannot_pass_true_residual(monkeypatch, mix):
    from gabes import fwm_spatial_local as local
    original = local.propagate_pump

    def stuck(*args, **kw):
        if kw.pop("lagged_field", None) is not None:
            kw.pop("source_per_m")
        return original(*args, **kw)

    monkeypatch.setattr(local, "propagate_pump", stuck)
    sol, _, _ = _plane_case(8, controls=Controls(3, max_calls=5, lagged_pump=True,
                                                anderson_pump=mix))
    assert sol.status == "UNCONVERGED" and sol.weak is None
    assert sol.pump_calls == 5 and sol.pump_residual > .01


@pytest.mark.parametrize("lagged", [False, True])
def test_mixed_pump_keeps_the_entrance_and_the_physical_power_ledger(lagged):
    cfg = Controls(3, anderson_pump=True, lagged_pump=lagged)
    mixed, _, _ = _plane_case(8, controls=cfg, pump_phase=2.1)
    direct, _, _ = _plane_case(8, controls=Controls(3), pump_phase=2.1)
    assert mixed.fixed_point_converged and direct.fixed_point_converged
    assert mixed.diagnostics["anderson_pump"] and not direct.diagnostics["anderson_pump"]
    assert mixed.pump_calls < direct.pump_calls
    np.testing.assert_array_equal(mixed.pump.field[0], direct.pump.field[0])
    np.testing.assert_allclose(mixed.pump.field, direct.pump.field, rtol=4e-6)
    change = mixed.pump.material_power_density_change_w_m2.sum(axis=(1, 2))
    np.testing.assert_allclose(np.diff(mixed.pump.power_w),
                               change*mixed.grid.pixel_area_m2, atol=1e-13)
    np.testing.assert_allclose(mixed.pump.power_w[-1]-mixed.pump.power_w[0],
                               mixed.pump.material_power_change_w, atol=1e-13)
    np.testing.assert_allclose(mixed.pump.power_w, direct.pump.power_w, rtol=4e-6)


def test_mixed_pump_does_not_accept_linear_dependence_as_convergence():
    with pytest.raises(TypeError, match="anderson_pump"):
        Controls(3, anderson_pump=1)
    sol, _, _ = _plane_case(8, controls=Controls(3, max_calls=4, relaxation=1e-18,
                                                anderson_pump=True), pump_phase=3.)
    assert sol.status == "UNCONVERGED" and sol.weak is None
    assert sol.pump_calls == 4 and sol.pump_residual > .01
