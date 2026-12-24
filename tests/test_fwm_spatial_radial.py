"""Radial pump controls for propagation, chord sampling and pump reuse."""
from dataclasses import replace

import numpy as np
import pytest

from gabes import constants, paraxial
from gabes.fwm_spatial_beams import transverse_crossing_paths
from gabes.fwm_spatial_chords import cylinder_importance_paths
from gabes.fwm_spatial_contracts import LIMITS, Path, comparison_setup
from gabes.fwm_spatial_global_solve import solve_global
from gabes.fwm_spatial_history import Sources, path_response
from gabes.fwm_spatial_local import Controls, _Group, _Material, _relative, _solve, solve_local
from gabes.fwm_spatial_modal_operator import build_operator
from gabes.fwm_spatial_modes import incident_modes
from gabes.fwm_spatial_pump import propagate_pump
from gabes.fwm_spatial_radial import free_gas_chi


def _source(t, p, weak, stages=None, weak_stages=None):
    diagnostics = dict(state_valid=True, minimum_pump_eigenvalue=0., max_pump_trace_error=0.,
                       max_pump_hermiticity_error=0., max_response_trace_error=0.,
                       max_grating_step_rad=0., max_time_step_s=np.diff(t).max(), steps=len(t)-1)
    return Sources(p, weak, diagnostics, pump_stages=stages, weak_stages=weak_stages)


def _case():
    setup = comparison_setup("P", radius_m=.006)
    grid = paraxial.ParaxialGrid.square(.0038, 80)
    z = np.linspace(0., setup.cell.length_m, 9)
    slices = [transverse_crossing_paths(
        setup.pump, setup.temperature_k, z_m=mid, n_impact=3, n_speed=1, n_axial=1,
        n_azimuth=2, impact_cut=3.) for mid in .5*(z[1:]+z[:-1])]
    return setup, grid, z, slices


def _lens(phase):
    s, grid, z, slices = _case()
    w2 = s.pump.waist_m**2
    k = 2*np.pi/s.wavelengths_m[0]
    scale = phase/(.5*k*z[-1])

    def response(setup, path, t, p, weak):
        xyz = path.at(t)
        chi = scale*np.exp(-2.*(xyz[:, 0]**2+xyz[:, 1]**2)/w2)
        return _source(t, p*chi, None if weak is None else 0.*weak)

    controls = Controls(48, mode_order=0, pump_map="radial", lagged_pump=True)
    sol = solve_local(s, grid, z, slices, controls, response=response)
    chi = scale*np.exp(-2.*grid.radius_squared_m2/w2)
    fine = paraxial.propagate(sol.pump.field[0], grid, wavelength_m=s.wavelengths_m[0],
                              length_m=z[-1], steps=128, susceptibility=lambda intensity: chi)
    return sol, fine


@pytest.mark.parametrize("phase", [4., -4., 0.])
def test_prescribed_phase_and_vacuum(phase):
    sol, fine = _lens(phase)
    pump = sol.pump
    assert sol.fixed_point_converged and sol.pump_calls <= 3
    assert sol.diagnostics["pump_map"] == "radial" and not sol.diagnostics["lagged_pump"]
    assert sol.occupancy_error > LIMITS.relative_occupancy  # no density gate relaxation
    centre = tuple(n//2 for n in sol.grid.shape)
    ratio = abs(pump.field[-1][centre]/fine.final_field[centre])**2
    assert abs(ratio-1.) < .005
    np.testing.assert_allclose(pump.power_w/pump.power_w[0], 1., atol=1.e-12, rtol=0.)
    assert abs(pump.material_power_density_change_w_m2).max() < (
        1.e-12*pump.incident_material_intensity_w_m2.max())
    if not phase:
        assert _relative(pump.field[-1], fine.final_field) < 1.e-12
        assert sol.pump_calls == 1


def _uniform(fraction):
    # Manufactured uniform, zero-velocity gas on a periodic plane.
    # Radial quadrature of the whole square out to its farthest corner.
    # A long exposure separates the steady limit from the entry transient.
    from gabes import hyperfine
    s = replace(comparison_setup("P", radius_m=.006), temperature_k=345.,
                pump_power_w=1.e-14, entry_f3_fraction=fraction)
    grid = paraxial.ParaxialGrid.square(.003, 48)
    z = np.array([0., s.cell.length_m])
    k = 2*np.pi/s.wavelengths_m[0]
    radius = np.sqrt(2.)*abs(grid.x_m[0])
    x = grid.x_m[:25]
    edges = np.r_[x[0], .5*(x[:-1]+x[1:]), 0.]
    weights = -np.diff(edges**2)/edges[0]**2
    paths = tuple(Path((a, a, z[1]/2), (0., 0., 0.), 5.e-4, weight)
                  for a, weight in zip(x, weights))
    group = _Group(paths, radius, (0., 0.), np.pi*radius**2, 0)
    launch = np.full(grid.shape, np.sqrt(s.pump_power_w/grid.pixel_area_m2/np.prod(grid.shape)))
    controls = Controls(8, cache_operator=True, pump_map="radial", mode_order=0, integrator="radau5")
    sol = _solve(s, grid, z, (group,), controls, entrance=(launch, incident_modes(s, grid)))
    density = hyperfine.number_density(s.temperature_k)
    gamma = .5*(hyperfine.self_broadened_gamma(density)
                + constants.ground_coherence_dephasing(s.temperature_k, density, floor=0.))
    pop = hyperfine.GROUND_POP if fraction is None else {2: 1.-fraction, 3: fraction}
    chi = 0j
    for (g, e), strength in hyperfine.CF2.items():
        det = s.detuning_rad_s+(g == 3)*constants.OMEGA_HF+(e == 2)*constants.OMEGA_EXCITED_HF
        chi -= (density*hyperfine.DIPOLE_SQ/(constants.EPS_0*constants.HBAR)
                * pop[g]/(2*g+1)*strength/(det+1j*gamma))
    return sol, np.exp(.5j*k*z[-1]*chi)


def _small():
    s = replace(comparison_setup("P", radius_m=.004), temperature_k=315., pump_power_w=.01)
    grid = paraxial.ParaxialGrid.square(.0038, 64)
    z = np.linspace(0., s.cell.length_m, 3)
    rays = cylinder_importance_paths(s.cell.sampled(.0028), s.temperature_k, n_paths=16, seed=7)
    c = Controls(steps=32, max_calls=18, mode_order=0, integrator="radau5",
                 pump_map="radial", cache_operator=True, anderson_pump=True)
    return s, grid, z, rays, c


@pytest.mark.parametrize("fraction", [None, 1.])
def test_weak_uniform_atom_absorption_and_phase(fraction):
    sol, expected = _uniform(fraction)
    assert sol.fixed_point_converged
    transmission = sol.pump.field[-1]/sol.pump.field[0]
    np.testing.assert_allclose(1.-abs(transmission)**2, 1.-abs(expected)**2, rtol=1.e-3)
    np.testing.assert_allclose(np.angle(transmission), np.angle(expected), rtol=1.e-3)


def test_radial_order_and_residual_on_returned_physical_pump():
    from gabes.fwm_spatial_global_solve import _cell_group

    s, grid, z, rays, c = _small()
    sol = solve_global(s, grid, z, rays, c, initial=None)
    other = solve_global(s, grid, z, rays, replace(c, radial_order=12), initial=None)
    assert sol.fixed_point_converged and other.fixed_point_converged
    assert sol.occupancy_error == other.occupancy_error
    assert abs(abs(sol.pump.field[-1, 32, 32]/other.pump.field[-1, 32, 32])**2-1.) < .01
    m = _Material(s, grid, z, (_cell_group(s, rays),), c.steps, path_response,
                  c.integrator, c.mode_order, c.pump_map, c.radial_order)
    check = propagate_pump(s, grid, z, sol.pump.field[0], susceptibility=m(sol.pump.field))
    assert _relative(check.field, sol.pump.field) == pytest.approx(sol.pump_residual, abs=1.e-14)
    assert _relative(check.power_w[-1:], sol.pump.power_w[-1:]) == pytest.approx(
        sol.transmission_residual, abs=1.e-14)


def test_full_pump_endpoints_and_stages_identical_in_cached_and_direct_weak_calls():
    from gabes.fwm_spatial_atom_fast import stage_times

    s, grid, z, _, c = _small()
    # A non-HG drive and a backwards chord crossing the interior z face.
    path = Path((-.0014, .00015, z[-1]), (140., -17., -600.), z[-1]/600., 1.)
    group = _Group((path,), .002, (0., 0.), 1.e-8, None)
    seen = []

    def field(x, y, depth):
        return (1.+1j*x/.001)*(1.-y/.002)*(1.+.1j*depth/z[-1])

    def response(setup, ray, t, p, weak, *, stage_samples):
        ps, ws = stage_samples
        seen.append((p.copy(), ps.copy()))
        for times, samples in ((t, p), (stage_times(t), ps)):
            xyz = ray.at(times)
            np.testing.assert_allclose(samples, field(*np.moveaxis(xyz, -1, 0)), atol=1.e-13)
        # The endpoint source is deliberately wrong. Radau must deposit
        # the unaveraged stages at their own positions on the chord.
        return _source(t, p*0., None, 2.e-6j*ps, None if ws is None else ps[..., None, None]*ws)

    m = _Material(s, grid, z, (group,), c.steps, response, c.integrator, 0, "radial")
    pump = field(grid.x_m, grid.y_m[:, None], z[:, None, None])
    weak = np.broadcast_to(incident_modes(s, grid), pump.shape+(2, 2))
    chi = m(pump)
    assert np.isfinite(chi).all() and np.linalg.norm(chi) > 0.
    direct = m(pump, weak)
    cached = build_operator(m, pump)(weak)
    assert len(seen) == 3 and np.linalg.norm(direct) > 0.
    for endpoints, stages in seen[1:]:
        np.testing.assert_array_equal(endpoints, seen[0][0])
        np.testing.assert_array_equal(stages, seen[0][1])
    assert _relative(direct, cached) < 1.e-12


def test_free_gas_continuation_at_dark_and_missing_samples():
    from scipy.integrate import quad_vec
    from gabes import hyperfine
    from gabes.fwm_spatial_radial import RadialBasis

    s, grid, *_ = _small()
    s = replace(s, entry_f3_fraction=.8)
    rho = hyperfine.number_density(s.temperature_k)
    width = .5*(hyperfine.self_broadened_gamma(rho)
                + constants.ground_coherence_dephasing(s.temperature_k, rho, floor=0.))
    sigma = constants.thermal_speed(s.temperature_k, constants.MASS_85RB)

    def integrand(x):
        delta = s.detuning_rad_s - x*sigma*s.wavevectors_rad_m[0, 2]
        result = 0j
        for (g, e), cf in hyperfine.CF2.items():
            freq = delta+(g == 3)*constants.OMEGA_HF+(e == 2)*constants.OMEGA_EXCITED_HF
            pop = .8/7 if g == 3 else .2/5
            result -= cf*pop/(freq+1j*width)
        return result*np.exp(-.5*x*x)/np.sqrt(2*np.pi)

    expected = (quad_vec(integrand, -10., 10.)[0]*hyperfine.DIPOLE_SQ*rho
                / (constants.HBAR*constants.EPS_0))
    assert free_gas_chi(s) == pytest.approx(expected, rel=1.e-10, abs=1.e-16)
    radial = RadialBasis(s, grid, 8)
    moments = radial.moments(2)
    # A carried dipole can be nonzero when the sampled field vanishes.
    radial.deposit(moments, np.zeros((1, 2, 3)), np.array([0]), np.ones((1, 2)),
                   np.array([[0., 1.e-100j]]), np.ones((1, 2)))
    chi = radial.estimate(moments, 1.)
    np.testing.assert_allclose(chi[:, ~radial.outside], expected, rtol=1.e-10)
    np.testing.assert_array_equal(chi[:, radial.outside], 0.)


def test_reuse_only_with_identical_pump_data_and_rebuild_weak_response():
    s, grid, z, rays, c = _small()
    first = solve_global(s, grid, z, rays, c, initial=None)
    shifted = replace(s, delta_rad_s=s.delta_rad_s+2*np.pi*3.e6)
    warm = solve_global(shifted, grid, z, rays, c, initial=first)
    cold = solve_global(shifted, grid, z, rays, c, initial=None)
    assert warm.fixed_point_converged and cold.fixed_point_converged
    assert warm.pump is first.pump and warm.pump_calls == 0
    assert warm.diagnostics["pump_reused"] and warm.weak_calls > 0
    np.testing.assert_array_equal(warm.pump.field, cold.pump.field)
    assert _relative(warm.weak.field, cold.weak.field) < LIMITS.residual
    assert _relative(warm.weak.field, first.weak.field) > LIMITS.residual
    seeded = solve_global(replace(shifted, seed_power_w=0.), grid, z, rays, c, initial=warm)
    assert seeded.pump is first.pump and seeded.pump_calls == 0
    assert seeded.budget.positive_arms.cumulative == 0.
    assert seeded.occupancy_error == first.occupancy_error
    # With three calls the pump has passed its test, while the weak
    # iteration runs out of calls. A changed weak problem starts afresh.
    partial = solve_global(s, grid, z, rays, replace(c, max_calls=3), initial=None)
    assert not partial.fixed_point_converged and partial.weak_residual > LIMITS.residual
    resumed = solve_global(shifted, grid, z, rays, c, initial=partial)
    assert resumed.fixed_point_converged and resumed.pump_calls == 0
    np.testing.assert_array_equal(resumed.weak.field, cold.weak.field)
    with pytest.raises(ValueError, match="initial solution"):
        solve_global(replace(s, pump_power_w=.02), grid, z, rays, c, initial=first)
    with pytest.raises(ValueError, match="initial solution"):
        solve_global(shifted, grid, z, rays, c, initial=replace(first, pump_residual=.2))
    for changed, paths in ((replace(c, steps=33), rays), (replace(c, radial_order=12), rays),
                           (c, replace(rays, paths=rays.paths[::-1]))):
        sol = solve_global(shifted, grid, z, paths, replace(changed, max_calls=1), initial=first)
        assert sol.pump_calls == 1 and not sol.diagnostics["pump_reused"]


def test_radial_controls_and_capped_relaxation():
    assert Controls(2).pump_map == "modal"
    for invalid in (dict(pump_map="unknown"), dict(radial_order=0), dict(radial_order=True)):
        with pytest.raises(ValueError):
            Controls(2, **invalid)
    s, grid, z, slices = _case()
    shifted = replace(s, pump=replace(s.pump, offset_xy_m=(1.e-6, 0.)))
    c = Controls(24, max_calls=3, mode_order=0, pump_map="radial",
                 anderson_pump=True, relaxation=1.e-20)
    with pytest.raises(ValueError, match="centred"):
        solve_local(shifted, grid, z, slices, c)
    with pytest.raises(ValueError, match="pump direction"):
        replace(s, pump=replace(s.pump, angle_rad=.001))

    def response(setup, path, t, p, weak):
        return _source(t, 1.e-5*p*(1.+p.imag/1000.), None if weak is None else weak*0.)

    sol = solve_local(s, grid, z, slices, c, response=response)
    assert sol.pump_calls == 3 and sol.status == "UNCONVERGED"
    assert sol.pump_residual > .01 and sol.weak is None


@pytest.mark.parametrize("mode", [None, 0])
def test_sampled_density_correction_and_local_reuse(mode):
    s, grid, z, slices = _case()
    # Freeze the medium on one slab. The two path classes carry different
    # polarizations on identical tracks. The sampled density is deliberately
    # wrong and must still be visible to the unmodified density check.
    z = z[[0, -1]]
    width = 5.6*s.pump.waist_m
    one = Path((-width/2, 0., z[1]/2), (200., 0., 0.), width/200., .1)
    both = (one, replace(one, weight=.3))
    disk = replace(slices[0], paths=both, z_m=z[1]/2)
    calls = []

    def response(setup, ray, t, p, weak):
        if weak is None:
            calls.append(ray)
        chi = (1. if ray is one else 3.)*1.e-6j
        return _source(t, p*chi, None if weak is None else 0.*weak)

    c = Controls(48, mode_order=mode, pump_map="radial")
    sol = solve_local(s, grid, z, [disk], c, response=response)
    assert sol.fixed_point_converged and sol.occupancy_error > LIMITS.relative_occupancy
    assert len(calls) == 2*sol.pump_calls
    chi = np.where(grid.radius_squared_m2 <= disk.support_radius_m**2, 2.5e-6j, 0j)
    reference = propagate_pump(s, grid, z, sol.pump.field[0], susceptibility=lambda i: chi)
    assert _relative(sol.pump.field, reference.field) < 1.e-11
    calls.clear()
    warm = solve_local(replace(s, seed_power_w=0.), grid, z, [disk], c,
                       response=response, initial=sol)
    assert not calls and warm.pump_calls == 0 and warm.pump is sol.pump
    assert warm.fixed_point_converged and warm.weak_calls > 0
    assert warm.occupancy_error == sol.occupancy_error
