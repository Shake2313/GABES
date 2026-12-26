"""Axial Galerkin gain, with the physical photon signs and both directions of flight."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.linalg import expm

from gabes import paraxial
from gabes.fwm_spatial_basis import WeakRadialBasis
from gabes.fwm_spatial_contracts import Path, comparison_setup
from gabes.fwm_spatial_history import Sources
from gabes.fwm_spatial_local import Controls, _Group, _Material, _pump_discretization, _solve
from gabes.fwm_spatial_modal_operator import build_operator
from gabes.fwm_spatial_modes import project
from gabes.fwm_spatial_seeded_solve import noise_spectrum


def _controls(**changes):
    base = Controls(steps=4, integrator="radau5", mode_order=0, cache_operator=True,
                    pump_map="radial", weak_map="radial", weak_radial_order=1,
                    azimuthal_order=0, drive="slab_linear")
    return replace(base, **changes)


def _case(n):
    s = comparison_setup("P", radius_m=.004)
    g = paraxial.ParaxialGrid.square(.003, 64)
    z = np.linspace(0., s.cell.length_m, n+1)
    # Both directions include a Radau endpoint exactly on each interior face.
    paths = tuple(Path((0., 0., start), (0., 0., direction*300.), z[-1]/300., .5)
                  for start, direction in ((0., 1.), (z[-1], -1.)))
    return s, g, z, _Group(paths, .002, (0., 0.), np.pi*.002**2*z[-1], None)


def _uniform(monkeypatch, n, drive):
    # Isolate axial transfer. A unitary identity in both FFT halves keeps
    # the one retained spatial mode invariant, with no aperture error.
    monkeypatch.setattr(paraxial, "_half_diffraction",
                        lambda grid, *a, **kw: np.ones(grid.shape, complex))
    s, g, z, group = _case(n)
    b = WeakRadialBasis(s, g, z, 1, 0, group.radius)
    modes = np.repeat(b.profiles.reshape(*g.shape, 1), 2, axis=-1)
    entrance = (np.zeros(g.shape, complex), modes[..., None]*np.eye(2))
    generator = np.array([[1.3j, .81-.23j], [.81+.23j, -.4j]])
    k = 2*np.pi/s.wavelengths_m[1:]
    chi = generator / (.5j*z[-1]*k*[1., -1.])[:, None]

    def response(setup, path, t, p, w, *, stage_samples):
        ps, ws = stage_samples
        checks = dict(state_valid=True, minimum_pump_eigenvalue=0., max_pump_trace_error=0.,
                      max_pump_hermiticity_error=0., max_response_trace_error=0.,
                      max_grating_step_rad=0., max_time_step_s=0., steps=len(t)-1)
        return Sources(0.*p, None, checks, pump_stages=0.*ps,
                       weak_stages=None if ws is None else chi @ ws)

    c = _controls(steps=n, drive=drive)
    sol = _solve(s, g, z, (group,), c, response=response, entrance=entrance,
                 receiver=lambda setup, grid, field: project(field, modes, grid))
    assert sol.fixed_point_converged
    assert np.max(abs(sol.weak.power_balance_error_w)) < 1.e-12
    return sol, c, generator


@pytest.mark.parametrize("drive, order", [("slab_mean", 2), ("slab_linear", 4)])
def test_uniform_transfer_and_order(monkeypatch, drive, order):
    errors = []
    for n in (2, 4, 8):
        sol, c, a = _uniform(monkeypatch, n, drive)
        x = a/n
        d = np.eye(2) + (x @ x/12 if order == 4 else 0.)
        step = np.linalg.solve(d-.5*x, d+.5*x)
        t = sol.receiver.transfer
        np.testing.assert_allclose(t, np.linalg.matrix_power(step, n), atol=2.e-7, rtol=0.)
        errors.append(np.linalg.norm(t-expm(a)))
        if order == 4:
            for finite in (False, True):
                with pytest.raises(ValueError, match="slab_mean"):
                    noise_spectrum(sol, 0., c, finite_seed=finite)
    assert np.allclose(np.log2(np.array(errors[:-1])/errors[1:]), order, atol=.12)


def test_weighted_drive_and_emission_are_adjoint():
    s, g, z, group = _case(3)
    # A real position-dependent response gives a Hermitian projected map.
    # The z term makes the off-diagonal moment block nonzero.
    def response(setup, path, t, p, w, *, stage_samples):
        from gabes.fwm_spatial_atom_fast import stage_times
        u = path.at(stage_times(t))[..., 2]/z[-1]
        return Sources(p, None, dict(state_valid=True, minimum_pump_eigenvalue=0.,
                       max_pump_trace_error=0., max_pump_hermiticity_error=0.,
                       max_response_trace_error=0., max_grating_step_rad=0.,
                       max_time_step_s=0., steps=len(t)-1),
                       weak_stages=(1.+u[..., None, None])*stage_samples[1])

    c = _controls()
    m = _Material.from_controls(s, g, z, [group], c, response)
    op = build_operator(m, np.ones((len(z),)+g.shape), controls=c)
    np.testing.assert_allclose(op.matrix, op.matrix.conj().T, atol=1.e-13)
    np.testing.assert_allclose(op.matrix[0, 2], 1/(3*np.sqrt(12.)), atol=1.e-13)
    rng = np.random.default_rng(19)
    x, y = rng.normal(size=(2, len(op.matrix), 2)) @ np.array([1., 1j])
    k = np.tile(2*np.pi/s.wavelengths_m[1:], len(x)//2)
    sign = np.tile([1., -1.], len(x)//2)
    kick = .5j*z[1]*sign*np.sqrt(k)*(op.matrix @ (np.sqrt(k)*x))
    np.testing.assert_allclose(np.vdot(y, kick), np.vdot(op.drive_adjoint(y), x), rtol=1.e-13)


def test_temporal_and_direct_on_reverse_and_forward_paths():
    s, g, z, group = _case(3)
    s = replace(s, temperature_k=320.)
    c = _controls(steps=12, anderson_pump=True)
    direct = _solve(s, g, z, (group,), c)
    fast = _solve(s, g, z, (group,), replace(c, time_order=60), initial=direct)
    assert direct.fixed_point_converged and fast.fixed_point_converged
    assert not fast.diagnostics["operator_reused"] and fast.pump_calls == 0
    np.testing.assert_allclose(fast.assembled_weak.matrix, direct.assembled_weak.matrix,
                               atol=1.e-15, rtol=1.e-10)
    np.testing.assert_allclose(fast.receiver.transfer, direct.receiver.transfer, atol=1.e-11)
    old = _solve(s, g, z, (group,), replace(c, drive="slab_mean", time_order=60), initial=fast)
    assert old.assembled_weak is not fast.assembled_weak
    assert not old.diagnostics["operator_reused"]
    assert old.pump is fast.pump


def test_default_and_unsupported_controls():
    assert Controls(steps=12).drive == "linear" and not Controls(steps=12).polar_pump
    for kw in (dict(cache_operator=False), dict(pump_map="modal"),
               dict(weak_map="modal"), dict(mode_order=None)):
        with pytest.raises(ValueError, match="slab_linear"):
            _controls(**kw)
    with pytest.raises(ValueError, match="polar_pump"):
        Controls(12, polar_pump=True)
    with pytest.raises(TypeError, match="polar_pump"):
        _controls(polar_pump=1)


def test_pump_phase_ramp_dark_face_and_cache_key():
    s, g, z, group = _case(2)
    normal, polar = _controls(), _controls(polar_pump=True)
    assert _pump_discretization(normal) != _pump_discretization(polar)
    assert _pump_discretization(normal) == _pump_discretization(_controls(drive="slab_mean"))
    # Cross the principal phase cut, then fade to zero with no phase data
    # on the last face. Transverse profiles are constant in this test.
    phase = np.array([2.8, 4., 0.])
    a = np.array([1., 3., 0.])*np.exp(1j*phase)
    p = np.broadcast_to(a[:, None, None], (3,)+g.shape)
    coords = np.zeros((5, 3))
    coords[:, 2] = np.linspace(0., z[-1], len(coords))
    def sample(c):
        m = _Material.from_controls(s, g, z, [group], c)
        return m._pump_on_path(p, coords)

    faces, stages = sample(polar)
    target = [a[0], 2.*np.exp(3.4j), a[1], .5*a[1], 0.]
    np.testing.assert_allclose(faces, target, atol=1.e-13)
    np.testing.assert_array_equal(stages[:, -1], faces[1:])
    np.testing.assert_allclose(sample(normal)[0][1], (a[0]+a[1])/2, atol=1.e-13)


def test_omitted_drive_is_bit_identical_to_original_face_interpolation():
    s, g, z, group = _case(2)
    c = Controls(steps=6, integrator="radau5", mode_order=0, pump_map="radial",
                 weak_map="radial", weak_radial_order=1, azimuthal_order=0, cache_operator=True)
    pump = np.full((len(z),)+g.shape, 350.+120j)

    def matrix(controls):
        m = _Material.from_controls(s, g, z, [group], controls)
        return build_operator(m, pump, controls=controls).matrix

    a = matrix(c)
    assert a.shape == (4, 6)
    assert a.tobytes() == matrix(replace(c, drive="linear")).tobytes()
