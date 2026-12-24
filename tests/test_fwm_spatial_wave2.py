"""Joints between stratified chords, rotated copies, the weak radial map and the time grid."""
from dataclasses import replace

import numpy as np
import pytest

from gabes.fwm_spatial_chords import cylinder_importance_paths
from gabes.fwm_spatial_contracts import Path, comparison_setup
from gabes.fwm_spatial_global_solve import _cell_group
from gabes.fwm_spatial_history import Sources, chord_times
from gabes.fwm_spatial_local import Controls, _solve, density_preflight
from gabes.paraxial import ParaxialGrid

SETUP = comparison_setup("P", radius_m=2.e-3)
GRID = ParaxialGrid.square(2.8e-3, 64)
Z = np.linspace(0., SETUP.cell.length_m, 3)
CONTROLS = Controls(8, mode_order=2, integrator="radau5", pump_map="radial",
                    weak_map="radial", weak_radial_order=4, azimuthal_order=1,
                    cache_operator=True, boundary_tolerance=None)


def rays(rotations):
    return cylinder_importance_paths(SETUP.cell, SETUP.temperature_k, strata=(4, 4, 4),
                                     rotations=rotations, seed=5, core_radii_m=6.e-4)


def linear(_setup, path, t, pump, weak=None, *, stage_samples=None, **_):
    p, w = stage_samples
    n = len(t)-1
    chi = 2.e-6+3.e-7j
    diagnostics = dict(state_valid=True, minimum_pump_eigenvalue=0., max_pump_trace_error=0.,
                       max_pump_hermiticity_error=0., max_response_trace_error=0.,
                       max_grating_step_rad=0., max_time_step_s=0., steps=n)
    return Sources(chi*pump, None if weak is None else chi*weak, diagnostics,
                   pump_stages=chi*p, weak_stages=None if w is None else chi*w)


def test_an_orbit_enters_the_solver_once():
    """The group holds representatives; copies come from its count, never from both."""
    sampled = rays(4)
    group = _cell_group(SETUP, sampled)
    assert len(group.paths) == 64 and group.rotations == 4
    grouped = density_preflight(SETUP, GRID, Z, sampled, CONTROLS)
    flat = density_preflight(SETUP, GRID, Z, replace(sampled, paths=tuple(sampled)), CONTROLS)
    np.testing.assert_allclose(grouped.occupancy, flat.occupancy, atol=1e-12)
    assert grouped.occupancy_error == pytest.approx(flat.occupancy_error, rel=1e-10)


def test_grouped_and_written_out_copies_give_one_gain():
    sampled = rays(4)
    gains = []
    for paths in (sampled, replace(sampled, paths=tuple(sampled))):
        sol = _solve(SETUP, GRID, Z, (_cell_group(SETUP, paths),), CONTROLS, response=linear)
        assert sol.fixed_point_converged
        gains.append(sol.receiver.whole_gain)
    np.testing.assert_allclose(gains[0], gains[1], rtol=1e-10, atol=1e-14)


@pytest.mark.parametrize("velocity", [(300., 0., 50.), (0., 0., 200.)])
def test_centre_step_bounds_the_grid_only_near_the_axis(velocity):
    path = Path((-3.e-3 if velocity[0] else 1.e-4, 1.e-4, 0.), velocity, 2.e-5, 1.)
    edges = np.linspace(-4.e-3, 4.e-3, 3)
    plain, _ = chord_times(path, edges, edges, steps=10)
    fine, _ = chord_times(path, edges, edges, steps=10, centre=(.75e-3, 2.e-8))
    near = np.hypot(*path.at(.5*(fine[1:]+fine[:-1]))[:, :2].T) < .75e-3
    assert np.diff(fine)[near].max() <= 2.e-8*(1+1e-9)
    assert np.isin(plain, fine).all() or np.abs(plain[:, None]-fine).min(1).max() < 1e-18
    if velocity[0]:
        assert np.diff(fine)[~near].max() == pytest.approx(2.e-6)
        far = Path((-3.e-3, 1.e-3, 0.), velocity, 2.e-5, 1.)
        np.testing.assert_array_equal(chord_times(far, edges, edges, steps=10)[0],
                                      chord_times(far, edges, edges, steps=10, centre=(.75e-3, 2.e-8))[0])
