"""Checks on opt-in replay against the original full radial equations."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from gabes import core
from gabes.fwm_spatial_basis import WeakRadialBasis
from gabes.fwm_spatial_chords import cylinder_importance_paths
from gabes.fwm_spatial_contracts import LIMITS, comparison_setup
from gabes.fwm_spatial_global_solve import solve_global
from gabes.fwm_spatial_history import path_response
from gabes.fwm_spatial_local import Controls, _relative
from gabes.fwm_spatial_modal_operator import _weak_source, _weak_window
from gabes.fwm_spatial_modes import incident_modes, propagate_weak
from gabes.fwm_spatial_replay import Replay, _green, _project, refinement_ladder
from gabes.paraxial import ParaxialGrid


def _case():
    s = replace(comparison_setup("P", radius_m=.004), temperature_k=337.)
    grid = ParaxialGrid.square(.0032, 64)
    c = Controls(24, mode_order=2, pump_map="radial", weak_map="radial",
                 weak_radial_order=4, azimuthal_order=1, integrator="radau5",
                 anderson_pump=True, centre_step_s=160.e-9)
    return s, grid, c


def _paths(s, k=1, n=3, seed=5):
    return cylinder_importance_paths(s.cell.sampled(.00285), s.temperature_k,
                                     strata=(2, 2, n), rotations=k, seed=seed,
                                     core_radii_m=.0004, background_fraction=.08)


def _compare(a, b):
    assert a.fixed_point_converged and b.fixed_point_converged
    for name in ("whole_gain", "modal_gain"):
        x, y = (getattr(sol.receiver, name) for sol in (a, b))
        assert np.max(abs(np.log(x/y))) <= 1.e-5
    assert np.max(abs(a.receiver.transfer-b.receiver.transfer)) <= 1.e-5
    assert _relative(a.pump.field, b.pump.field) <= 1.e-6
    assert a.occupancy_error == pytest.approx(b.occupancy_error, abs=1.e-10)
    np.testing.assert_allclose(a.occupancy, b.occupancy, rtol=1.e-10, atol=1.e-10)


@pytest.mark.parametrize("drive", ["linear", "slab_mean"])
def test_projected_propagation_matches_physical_planes(drive):
    s, grid, c = _case()
    z = np.linspace(0., s.cell.length_m, 5)
    b = WeakRadialBasis(s, grid, z, c.weak_radial_order, c.azimuthal_order, .00285)
    op = SimpleNamespace(setup=s, grid=grid, basis=b, mean=drive == "slab_mean")
    rng = np.random.default_rng(21)
    source = rng.normal(size=(4*b.count*2, 2, 2)) @ np.array([1., 1j])
    with core.blas_single_thread():
        field = propagate_weak(s, grid, z, np.zeros_like(incident_modes(s, grid)),
                               source_per_m=_weak_source(s, b, 1.e-5*source),
                               boundary_tolerance=None).field
        np.testing.assert_allclose(_green(op) @ (1.e-5*source), _project(op, field),
                                   rtol=2.e-12, atol=2.e-13)


@pytest.mark.parametrize("drive,k,layers", [("linear", 1, 2), ("slab_mean", 8, 3)])
def test_coarse_pump_and_replay_use_full_residual(drive, k, layers):
    s, grid, c = _case()
    c = replace(c, drive=drive)
    z = np.linspace(0., s.cell.length_m, layers+1)
    rays = _paths(s, k)
    direct = solve_global(s, grid, z, rays, c, initial=None)
    replay = Replay(_paths(s, n=2), warm_pump=True, radius_m=.0025)
    fast = solve_global(s, grid, z, rays, c, replay=replay, initial=None)
    _compare(direct, fast)
    d = fast.diagnostics
    assert d["coarse_paths"] == 8 and d["coarse_pump_calls"] > 0
    assert d["full_passes"] >= 2 and d["screened_passes"] >= 1
    assert d["pump_path_bytes"] == 0 and fast.weak_calls == d["weak_passes"]
    assert fast.weak_residual <= LIMITS.residual


def test_window_keeps_whole_pump_and_skips_only_weak_prefix_and_tail():
    s, _, _ = _case()
    path = _paths(s)[0]
    t = np.linspace(0., path.duration_s, 25)
    p = np.full(len(t), 400.+2j)
    ps = np.full((24, 3), p[0])
    w = np.ones((len(t), 2, 2), complex)
    ws = np.ones((24, 3, 2, 2), complex)
    result = path_response(s, path, t, p, w, stage_samples=(ps, ws), weak_window=(5, 18))
    ws[:5] = 0.
    w[:6] = 0.
    ref = path_response(s, path, t, p, w, stage_samples=(ps, ws))
    np.testing.assert_array_equal(result.pump_stages, ref.pump_stages)
    np.testing.assert_array_equal(result.weak_stages[5:18], ref.weak_stages[5:18])
    assert not result.weak_stages[:5].any() and not result.weak_stages[18:].any()
    assert _weak_window(np.array([[1., 1., 0.], [2., 2., 0.]]), .1) is None
    with pytest.raises(ValueError, match="window"):
        path_response(s, path, t, p, w, stage_samples=(ps, ws), weak_window=(5, 25))


def test_ladder_rescales_seed_reuses_pump_and_interpolates_guesses():
    s, grid, c = _case()
    rays = _paths(s, 2)
    z = np.linspace(0., s.cell.length_m, 3)
    zz = np.linspace(0., s.cell.length_m, 5)
    high = replace(c, weak_radial_order=5)
    seed = replace(s, seed_power_w=2*s.seed_power_w)
    fresh = _paths(s, 2, seed=9)
    a, b, d, e, f = refinement_ladder(grid, [
        (s, z, rays, c), (seed, z, rays, c), (s, z, rays, high),
        (s, zz, rays, high), (s, zz, fresh, high)])
    assert b.weak is a.weak and b.pump is a.pump and b.pump_calls == b.weak_calls == 0
    assert b.budget.positive_arms.cumulative == pytest.approx(2*a.budget.positive_arms.cumulative)
    assert d.pump is a.pump and d.pump_calls == 0 and d.weak_calls > 0
    assert e.pump_calls and e.diagnostics["initial_guess"] == "interpolated"
    assert f.pump_calls and f.diagnostics["initial_guess"] == "supplied"
    _compare(solve_global(s, grid, zz, fresh, high, initial=None), f)


def test_short_screen_restarts_with_the_true_full_map():
    s, grid, c = _case()
    z = np.linspace(0., s.cell.length_m, 3)
    rays = _paths(s)
    direct = solve_global(s, grid, z, rays, c, initial=None)
    # No sampled stage is this close to the axis. A screened residual
    # alone would stop after the first two Krylov directions.
    result = solve_global(s, grid, z, rays, c, initial=None, replay=Replay(radius_m=1.e-12))
    assert result.diagnostics["screened_passes"] and result.diagnostics["full_passes"] > 2
    _compare(direct, result)


def test_replay_guards_and_cap():
    s, grid, c = _case()
    z = np.linspace(0., s.cell.length_m, 3)
    rays = _paths(s)
    with pytest.raises(ValueError, match="coarse"):
        Replay(warm_pump=True)
    with pytest.raises(ValueError, match="radial"):
        solve_global(s, grid, z, rays, replace(c, weak_map="modal"), initial=None, replay=Replay())
    with pytest.raises(ValueError, match="cylinder"):
        solve_global(s, grid, z, rays, c, initial=None,
                     replay=Replay(replace(rays, cell=s.cell)))
    capped = solve_global(s, grid, z, rays, replace(c, max_calls=1), initial=None, replay=Replay())
    assert not capped.fixed_point_converged and capped.pump_calls == 1
