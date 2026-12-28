"""Checker's tests of the Radau kernel: own oracle, own drives, both detuning signs."""
import numpy as np
import pytest

from gabes.fwm_spatial_atom import evolve_atom as sdirk
from gabes.fwm_spatial_atom_fast import RADAU_NODES, RADAU_WEIGHTS, evolve_atom, stage_times
from test_fwm_spatial_atom_independent import BETA, D, EMISSION_MODES, OMEGA, T, _fields, _oracle


def _drives(t, length):
    p, s, c = _fields(t, length)
    w = np.zeros(np.shape(t) + (2, 2), complex)
    w[..., 0, 0], w[..., 1, 1] = s, c
    return p, w


@pytest.mark.parametrize("mode", EMISSION_MODES)
def test_against_the_finite_field_master_equation(mode):
    length = 30e-9
    times = np.linspace(0., length, 6)[1:]
    mean, pump_pol, weak = _oracle(length, times, mode)
    t = np.linspace(0., length, 1001)
    h = evolve_atom(T, D, BETA, t, *_drives(t, length),
                    stage_samples=_drives(stage_times(t), length), emission_mode=mode)
    pick = np.rint(times/length*1000).astype(int)
    assert h.diagnostics["state_valid"]
    np.testing.assert_allclose(np.diagonal(h.density[pick], axis1=1, axis2=2).real,
                               np.diagonal(mean, axis1=1, axis2=2).real, atol=1e-7)
    np.testing.assert_allclose(h.pump_polarization[pick], pump_pol,
                               atol=1e-6*np.max(abs(pump_pol)))
    for i, j in np.ndindex(2, 2):
        ref = weak[:, i, j]
        assert np.max(abs(h.weak_polarization[pick, i, j] - ref)) < 3e-4*np.max(abs(ref))


@pytest.mark.parametrize("detuning,delta,temperature", [
    (2*np.pi*.9e9, 8e6, 380.15), (-2*np.pi*1.04858e9, -16e6, 362.15),
    (-2*np.pi*.2e9, 26e6, 364.15)])
def test_crossing_integral_against_extrapolated_reference(detuning, delta, temperature):
    """Both detuning signs, a chirped pump and four independent drive elements."""
    length = 4e-6
    beat = -2*np.pi*(3*1011.910813e6 - delta)

    def fields(t):
        x = np.asarray(t)/length - .5
        g = np.exp(-(x/.16)**2)
        weak = np.exp(-(x/.12)**2)[..., None, None]*np.array(
            [[1., .3j], [-.2 + .1j, .8]])*np.exp(5j*x)[..., None, None]
        return .8*OMEGA*g*np.exp(1.7j*x*x), weak

    def reference(n):
        t = np.linspace(0., length, n + 1)
        p, w = fields(t)
        h = sdirk(temperature, detuning, beat, t, p, w)
        probe = w[:, 0, 0].conj()
        return (np.tensordot(probe, h.weak_polarization, axes=1)*length/n,
                np.sum(p.conj()*h.pump_polarization)*length/n)

    a, b = reference(8192), reference(16384)
    exact = [(4*y - x)/3 for x, y in zip(a, b)]
    t = np.linspace(0., length, 1025)
    ts = stage_times(t)
    p, w = fields(ts)
    h = evolve_atom(temperature, detuning, beat, t, *fields(t), stage_samples=(p, w))
    dt = np.diff(t)[:, None]*RADAU_WEIGHTS
    weak = np.einsum("ks,ks,ksij->ij", dt, w[..., 0, 0].conj(), h.stage_weak_polarization)
    pump = np.sum(dt*p.conj()*h.stage_pump_polarization)
    assert np.linalg.norm(weak - exact[0]) < 5e-5*np.linalg.norm(exact[0])
    assert abs(pump - exact[1]) < 5e-5*abs(exact[1])


def test_radau_rule_is_exact_to_degree_four():
    for power in range(5):
        assert RADAU_WEIGHTS @ RADAU_NODES**power == pytest.approx(1/(power + 1), rel=1e-14)


def test_many_columns_are_independent_linear_responses():
    """Superposition with random complex mixing, and one column at a time."""
    length = 2e-6
    t = np.linspace(0., length, 201)
    ts = stage_times(t)
    rng = np.random.default_rng(4)
    shape = rng.normal(size=(2, 5)) + 1j*rng.normal(size=(2, 5))
    speed = rng.uniform(-6., 6., 5)

    def fields(x):
        g = np.exp(-((np.asarray(x)/length - .5)/.2)**2)
        return OMEGA*g, g[..., None, None]*shape*np.exp(1j*speed*np.asarray(x)[..., None, None]/length)

    def run(select):
        p, w = fields(t)
        sp, sw = fields(ts)
        return evolve_atom(T, D, BETA, t, p, w @ select, stage_samples=(sp, sw @ select))

    full = run(np.eye(5)).stage_weak_polarization
    mix = rng.normal(size=(5, 2)) + 1j*rng.normal(size=(5, 2))
    np.testing.assert_allclose(run(mix).stage_weak_polarization, full @ mix,
                               atol=1e-11*np.max(abs(full)))
    one = run(np.eye(5)[:, 3:4]).stage_weak_polarization
    np.testing.assert_allclose(one[..., 0], full[..., 3], atol=1e-12*np.max(abs(full)))
