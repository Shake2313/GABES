"""Spatial weak splines, moving gratings and reciprocal midplane drives."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.linalg import expm

from gabes import core, paraxial
from gabes.fwm_spatial_contracts import Path, comparison_setup
from gabes.fwm_spatial_history import Sources, path_response
from gabes.fwm_spatial_local import Controls, _Group, _Material, _solve, _rotated
from gabes.fwm_spatial_modal_operator import build_operator
from gabes.fwm_spatial_modes import incident_modes, propagate_weak, readout
from gabes.fwm_spatial_pump import _weak_half
from gabes.fwm_spatial_atom_fast import stage_times


def _point():
    return replace(comparison_setup("P", radius_m=.004),
                   delta_rad_s=-2*np.pi*(3051.7-3035.732)*1.e6)


def _controls(**kw):
    return replace(Controls(1, mode_order=2, integrator="radau5", pump_map="radial",
                            weak_map="radial", cache_operator=True, drive="slab_mean"), **kw)


def _checks():
    return dict(state_valid=True, minimum_pump_eigenvalue=0., max_pump_trace_error=0.,
                max_pump_hermiticity_error=0., max_response_trace_error=0.,
                max_grating_step_rad=0., max_time_step_s=0., steps=1)


def _rings(s, z, *, scale=1., count=40):
    # Gauss integration in radius, including the area Jacobian.
    x, w = np.polynomial.legendre.leggauss(count)
    radius = .002
    groups = []
    for k, depth in enumerate(.5*(z[1:]+z[:-1])):
        paths = tuple(Path((radius*(1.+u)/2, 0., depth), (0., 0., 0.), 1.e-6,
                           scale*weight*(1.+u)/2) for u, weight in zip(x, w))
        groups.append(_Group(paths, radius, (0., 0.), np.pi*radius**2, k, 12))
    return groups


def _lens(s, matrix):
    # Prescribe the full signed Maxwell generator, including phase and exchange.
    _, ks, kc = 2*np.pi/s.wavelengths_m
    response = matrix/(.5j*np.array([ks, -kc])[:, None]*s.cell.length_m)

    def evaluate(setup, path, t, pump, weak, *, stage_samples):
        p, w = stage_samples
        source = None
        if weak is not None:
            xyz = path.at(stage_times(t))
            u = np.exp(-2*(xyz[..., 0]**2+xyz[..., 1]**2)/s.pump.waist_m**2)
            source = u[..., None, None]*(response @ w)
        return Sources(0.*pump, None, _checks(), pump_stages=0.*p, weak_stages=source)

    return evaluate


def _fine(s, grid, matrix):
    # Local pointwise matrix exponential between 128 pairs of free half steps.
    n = 128
    half = _weak_half(s, grid, s.cell.length_m/n)
    u = np.exp(-2*grid.radius_squared_m2/s.pump.waist_m**2)
    step = expm(u[..., None, None]*matrix/n)
    field = incident_modes(s, grid)
    for _ in range(n):
        field = paraxial._diffract(step @ paraxial._diffract(field, half), half)
    return readout(s, grid, field)


def _log_error(a, b):
    return max(float(abs(np.log(getattr(a, name)/getattr(b, name))).max())
               for name in ("whole_gain", "modal_gain"))


def test_tilted_lens_doubling_ledger_and_commutator():
    s = _point()
    grid = paraxial.ParaxialGrid.square(.0024, 80)
    z = np.linspace(0., s.cell.length_m, 9)
    # J-skew-Hermitian. Probe and conjugate have opposite walk-off.
    matrix = np.array([[.61j, .36-.12j], [.36+.12j, -.34j]])
    response = _lens(s, matrix)
    groups = _rings(s, z)
    with core.blas_single_thread():
        ref = _fine(s, grid, matrix)
        sol = _solve(s, grid, z, groups, _controls(), response=response)
        fine = _solve(s, grid, z, groups, _controls(weak_radial_order=16, azimuthal_order=4),
                      response=response)
    assert sol.fixed_point_converged and fine.fixed_point_converged
    err = _log_error(sol.receiver, ref)
    doubled = _log_error(sol.receiver, fine.receiver)
    # Include all transverse output channels in T^H J T.
    field = sol.weak.field[-1]
    signed = np.einsum("yxai,a,yxaj->ij", field.conj(), [1., -1.], field)*grid.pixel_area_m2
    comm = abs(signed-np.diag([1., -1.])).max()
    ledger = abs(sol.weak.power_balance_error_w).sum(axis=0).max()
    print("lens", err, "doubled", doubled, "commutator", comm, "ledger", ledger)
    assert err <= .005 and doubled <= .005
    assert ledger <= 1.e-3 and comm <= 1.e-8


def test_no_atoms_and_raw_density():
    s = _point()
    grid = paraxial.ParaxialGrid.square(.0024, 64)
    z = np.linspace(0., s.cell.length_m, 3)
    response = _lens(s, np.zeros((2, 2)))
    groups = _rings(s, z, scale=.7)
    result = _solve(s, grid, z, groups, _controls(), response=response)
    vacuum = propagate_weak(s, grid, z, incident_modes(s, grid))
    err = np.linalg.norm(result.weak.field-vacuum.field)/np.linalg.norm(vacuum.field)
    print("vacuum", err, "uncorrected density", result.occupancy_error)
    assert err <= 1.e-12 and result.occupancy_error > .29
    assert result.status == "UNRESOLVED"


def _operator(s, g, z, group, c, response=path_response):
    m = _Material(s, g, z, [group], c.steps, response, c.integrator, c.mode_order,
                  c.pump_map, c.radial_order)
    pump = np.broadcast_to(np.sqrt(2/np.pi)/s.pump.waist_m
                           *np.exp(-g.radius_squared_m2/s.pump.waist_m**2),
                           (len(z),)+g.shape).astype(complex)
    return build_operator(m, pump, controls=c), m


@pytest.mark.parametrize("drive", ["linear", "slab_mean"])
def test_backward_orbit_replay_and_explicit_rotations(drive):
    s = _point()
    grid = paraxial.ParaxialGrid.square(.0024, 64)
    z = np.linspace(0., s.cell.length_m, 4)
    p = Path((-.0015, 50.e-6, z[-1]), (300., 0., -1200.), 1.e-5, 1.)
    group = _Group((p,), .002, (0., 0.), np.pi*.002**2*z[-1], None, 4)
    explicit = replace(group, paths=tuple(_rotated(p, i, 4) for i in range(4)), rotations=1)
    c = _controls(steps=48, drive=drive, weak_radial_order=5)
    field = propagate_weak(s, grid, z, incident_modes(s, grid)).field
    with core.blas_single_thread():
        assembled, m = _operator(s, grid, z, group, c)
        separate, _ = _operator(s, grid, z, explicit, c)
        uncached, _ = _operator(s, grid, z, group, replace(c, reuse_pump_path=False))
        replay, d = _operator(s, grid, z, group, replace(c, cache_operator=False))
        y = assembled(field)
        assert m.diagnostics["weak_passes"] == 1
        assert m.diagnostics["largest_pump_path_bytes"] > 0
        np.testing.assert_array_equal(y, uncached(field))
        np.testing.assert_array_equal(replay(field), replay(field))
        assert d.diagnostics["pump_path_bytes"] == 1128*d.diagnostics["steps"]+24
        for other in (separate, replay):
            delta = np.linalg.norm(y-other(field))/np.linalg.norm(y)
            print(drive, "orbit or replay", delta)
            assert delta < 1.e-9
        # The same assembled response must accept a different entrance.
        np.testing.assert_allclose(assembled(2j*field), 2j*y, rtol=1.e-12, atol=1.e-10)
        assert m.diagnostics["weak_passes"] == 1


def test_angular_off_diagonal_and_no_sampled_layer():
    s = _point()
    g = paraxial.ParaxialGrid.square(.0024, 64)
    z = np.linspace(0., s.cell.length_m, 3)
    group = _rings(s, z)[0]

    def angular(setup, path, t, p, w, *, stage_samples):
        ps, ws = stage_samples
        x = path.position_m[0]
        return Sources(0.*p, None, _checks(), pump_stages=0.*ps,
                       weak_stages=ws*(x/s.probe.waist_m))

    c = _controls()
    # Isolate an m=0 input without a carrier or a walk-off phase.
    c = replace(c, drive="linear")
    op, m = _operator(s, g, z, group, c, angular)
    a = np.exp(-g.radius_squared_m2/s.probe.waist_m**2)
    field = np.broadcast_to(a[..., None, None]*np.eye(2), (len(z),)+g.shape+(2, 2))
    out = op(field)
    assert m.diagnostics["weak_sample_ranks"][1] == 0
    assert np.count_nonzero(out[1]) == 0
    # An x-weighted polarization goes entirely to m=+/-1.
    xmode = a*g.x_m/s.probe.waist_m
    expected = .5j*(2*np.pi/s.wavelengths_m[1])*xmode
    err = np.linalg.norm(out[0, ..., 0, 0]-expected)/np.linalg.norm(expected)
    print("angular", err)
    assert err < .005
    smaller, _ = _operator(s, g, z, replace(group, measure=.3*group.measure), c, angular)
    assert np.linalg.norm(out-smaller(field))/np.linalg.norm(out) < 1.e-10


def test_hermite_slab_mean_uses_material_planes():
    s = _point()
    g = paraxial.ParaxialGrid.square(.0024, 64)
    z = np.linspace(0., s.cell.length_m, 3)
    groups = _rings(s, z, count=12)
    c = _controls(weak_map="modal")
    lens = _lens(s, np.array([[.1j, .04], [.04, -.06j]]))
    cached = _solve(s, g, z, groups, c, response=lens)
    direct = _solve(s, g, z, groups, replace(c, cache_operator=False), response=lens)
    assert cached.fixed_point_converged and direct.fixed_point_converged
    assert cached.receiver.whole_gain[1, 0] > 1.e-4
    assert _log_error(cached.receiver, direct.receiver) < 1.e-10


def test_controls():
    assert Controls(1).weak_map == "modal" and Controls(1).drive == "linear"
    for kw in (dict(drive="invalid"), dict(weak_map="bad"), dict(azimuthal_order=-1),
               dict(weak_radial_order=0), dict(azimuthal_order=True), dict(integrator="sdirk2")):
        with pytest.raises(ValueError):
            _controls(**kw)


def test_reuse_at_fixed_pump_and_beat_only():
    s = _point()
    g = paraxial.ParaxialGrid.square(.0024, 64)
    z = np.array([0., s.cell.length_m])
    groups = _rings(s, z, count=12)
    c = _controls()
    lens = _lens(s, np.array([[.1j, .04], [.04, -.06j]]))
    calls = []

    def response(*args, **kwargs):
        calls.append(1)
        return lens(*args, **kwargs)

    a = _solve(s, g, z, groups, c, response=response)
    calls.clear()
    dark = replace(s, seed_power_w=0.)
    b = _solve(dark, g, z, groups, c, initial=a, response=response,
               entrance=(a.pump.field[0], 1j*a.weak.field[0]))
    assert not calls and b.diagnostics["operator_reused"]
    assert b.diagnostics["operator_paths"] == b.pump_calls == 0
    assert b.budget.positive_arms.cumulative == 0.
    assert np.linalg.norm(b.weak.field-1j*a.weak.field)/np.linalg.norm(a.weak.field) < 1.e-6
    shifted = replace(s, delta_rad_s=s.delta_rad_s+2*np.pi*1.e6)
    other = _solve(shifted, g, z, groups, c, initial=b, response=response)
    assert calls and other.pump_calls == 0 and not other.diagnostics["operator_reused"]


def _ideal(s, z, count=5, copies=8, vz=0.):
    radius = .0024
    x, w = np.polynomial.legendre.leggauss(count)
    b = np.array([0., .00045, .0012, radius])
    groups = []
    for i, depth in enumerate(.5*(z[:-1]+z[1:])):
        paths = []
        for lo, hi in zip(b, b[1:]):
            for a, weight in zip(.5*((hi-lo)*x+hi+lo), .5*(hi-lo)*w):
                length = 2*np.sqrt(radius**2-a*a)
                for sign in (-1, 1):
                    paths.append(Path((-length/2, sign*a, depth), (300., 0., vz), length/300.,
                                      length*weight/(np.pi*radius**2)))
        groups.append(_Group(tuple(paths), radius, (0., 0.), np.pi*radius**2, i, copies))
    return groups


def test_p_ideal_chords_against_six_modes():
    # Equal transverse speed, zero axial Doppler, both signs of impact.
    # A controlled discretization check, not a thermal Kim prediction.
    s = _point()
    z = np.linspace(0., s.cell.length_m, 3)
    g = paraxial.ParaxialGrid.square(.0032, 80)
    groups = _ideal(s, z)
    c = _controls(steps=128, drive="linear", anderson_pump=True)
    ref = _solve(s, g, z, groups, replace(c, weak_map="modal"))
    radial = _solve(s, g, z, groups, c, initial=ref)
    assert ref.fixed_point_converged and radial.fixed_point_converged
    assert radial.pump is ref.pump
    np.testing.assert_array_equal(ref.occupancy, radial.occupancy)
    assert ref.occupancy_error == radial.occupancy_error < .02
    err = _log_error(ref.receiver, radial.receiver)
    print("P ideal", err, "density", ref.occupancy_error, "residual", radial.weak_residual)
    assert err <= .01
