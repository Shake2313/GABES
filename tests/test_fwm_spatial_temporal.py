"""Temporal projection against full radial Radau matrices, including translated phases."""
from dataclasses import replace

import numpy as np
import pytest

from gabes.fwm_spatial_chords import cylinder_importance_paths
from gabes.fwm_spatial_contracts import Path, comparison_setup
from gabes.fwm_spatial_global_solve import solve_global
from gabes.fwm_spatial_history import path_response
from gabes.fwm_spatial_local import Controls, _Group, _Material
from gabes.fwm_spatial_modal_operator import build_operator
from gabes.paraxial import ParaxialGrid


def _controls(**options):
    return replace(Controls(14, mode_order=2, integrator="radau5", pump_map="radial",
                            weak_map="radial", cache_operator=True, drive="slab_mean",
                            weak_radial_order=4, azimuthal_order=1), **options)


def _case():
    s = replace(comparison_setup("P", radius_m=.004), temperature_k=337.)
    g = ParaxialGrid.square(.0032, 64)
    return s, g, np.linspace(0., s.cell.length_m, 5)


def _operator(paths, c, copies=4, phase=.48, response=path_response):
    s, g, z = _case()
    group = _Group(paths, .002, (0., 0.), np.pi*.002**2*z[-1], None, copies)
    m = _Material(s, g, z, [group], c.steps, response, c.integrator,
                  c.mode_order, c.pump_map, c.radial_order)
    pump = (650.*np.exp(-g.radius_squared_m2/s.pump.waist_m**2)
            *np.exp(1j*phase*np.arange(len(z)))[:, None, None])
    return build_operator(m, pump, controls=c), m.diagnostics


def _relative(x, y):
    return np.linalg.norm(x-y)/np.linalg.norm(y)


@pytest.mark.parametrize("copies", [1, 8])
def test_full_temporal_rank_recovers_every_coupling_on_reverse_flight(copies):
    p = Path((-.00199, .00015, .012), (390., -10., -1200.), 1.e-5, 1.)
    direct, _ = _operator((p,), _controls(), copies)
    fast, d = _operator((p,), _controls(time_order=100), copies)
    assert not fast.matrix.flags.writeable
    assert d["weak_factorizations_per_pass"] == 1
    assert d["operator_columns"] == 6*d["steps"]
    assert _relative(fast.matrix, direct.matrix) < 2.e-10
    # m=0 to m=1 and a coherence travelling against the light.
    assert np.linalg.norm(fast.matrix[16:24, 8:16]) > 0.
    assert np.linalg.norm(fast.matrix[:24, 24:48]) > 0.


def test_translated_pump_gauge_grating_and_whitening():
    # A linear phase increment per face gives the same complex history
    # up to the known phase for each translated wall-to-wall flight.
    paths = tuple(Path((-.002, 0., .0002+j*.003), (400., 0., 340.), 1.e-5, weight)
                  for j, weight in enumerate((.1, .2, .7)))
    direct, _ = _operator(paths, _controls())
    fast, d = _operator(paths, _controls(time_order=100, axial_nodes=1))
    assert d["integrated_paths"] == d["axial_families"] == 1
    assert d["operator_paths"] == 3
    assert _relative(fast.matrix, direct.matrix) < 2.e-10
    mid, d = _operator(paths, _controls(time_order=100, axial_nodes=2))
    assert d["integrated_paths"] == 2
    assert _relative(mid.matrix, direct.matrix) < 2.e-10


def test_windows_and_unaligned_histories_do_not_share():
    paths = tuple(Path((-.002, 0., z0), (400., 0., 80.), 1.e-5, .25)
                  for z0 in (0., .0003, .0035, .0067))
    direct, _ = _operator(paths, _controls())
    fast, d = _operator(paths, _controls(time_order=100, axial_nodes=1))
    assert d["integrated_paths"] == 4
    assert _relative(fast.matrix, direct.matrix) < 2.e-10


def test_adjoint_in_photon_coordinates_and_multiple_incident_modes():
    p = Path((-.002, 0., .0002), (400., 0., 340.), 1.e-5, 1.)
    op, _ = _operator((p,), _controls(time_order=20))
    rng = np.random.default_rng(9)
    x, y = rng.normal(size=(2, len(op.matrix), 2)) @ np.array([1., 1j])
    k = np.tile(2*np.pi/op.setup.wavelengths_m[1:], len(x)//2)
    sign = np.tile([1., -1.], len(x)//2)
    dz = op.setup.cell.length_m/4
    kick = .5j*dz*sign*np.sqrt(k)*(op.matrix @ (np.sqrt(k)*x))
    np.testing.assert_allclose(np.vdot(y, kick), np.vdot(op.drive_adjoint(y), x), rtol=1.e-12)
    with pytest.raises(ValueError, match="receiver"):
        op.drive_adjoint(y[:-1])


def test_resolution_changes_reuse_only_the_pump():
    s, g, z = _case()
    rays = cylinder_importance_paths(s.cell.sampled(.002), s.temperature_k,
                                     n_paths=4, rotations=2, seed=2)
    c = _controls(time_order=24, anderson_pump=True)
    a = solve_global(s, g, z, rays, c, initial=None)
    b = solve_global(s, g, z, rays, c, initial=a)
    assert a.assembled_weak is b.assembled_weak
    assert a.diagnostics["initial_direct_residual"] > 1.e-6
    assert a.diagnostics["defect_corrections"] > 0
    assert b.diagnostics["direct_checks"] == b.weak_calls == 0
    for other in (replace(c, time_order=48), replace(c, axial_nodes=2),
                  replace(c, time_order=None)):
        sol = solve_global(s, g, z, rays, other, initial=a)
        assert sol.fixed_point_converged and sol.pump_calls == 0
        assert sol.assembled_weak is not a.assembled_weak
        assert _relative(a.weak.field, sol.weak.field) < 2.e-6


def test_call_cap_cannot_certify_the_compressed_residual():
    s, g, z = _case()
    rays = cylinder_importance_paths(s.cell.sampled(.002), s.temperature_k,
                                     n_paths=4, rotations=2, seed=2)
    c = _controls(time_order=8, anderson_pump=True, max_calls=4)
    sol = solve_global(s, g, z, rays, c, initial=None)
    assert sol.weak_calls == 4 and sol.diagnostics["direct_checks"] == 2
    assert sol.weak_residual > 1.e-6
    assert sol.status == "UNCONVERGED"


def test_explicit_opt_in_and_physical_response_only():
    c = _controls()
    assert c.time_order is None and c.axial_nodes == 0
    with pytest.raises(ValueError, match="axial_nodes"):
        replace(c, axial_nodes=1)
    for kw in (dict(time_order=0), dict(time_order=True), dict(time_order=1, axial_nodes=-1),
               dict(time_order=4, drive="linear"), dict(time_order=4, cache_operator=False),
               dict(time_order=4, pump_map="modal")):
        with pytest.raises(ValueError):
            replace(c, **kw)
    p = Path((-.002, 0., .0002), (400., 0., 340.), 1.e-5, 1.)
    with pytest.raises(ValueError, match="path_response"):
        _operator((p,), replace(c, time_order=12), response=lambda *args: None)
