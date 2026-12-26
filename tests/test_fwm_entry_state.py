"""Atoms leaving bare glass: independent atom, independent transport and exact limits."""

from dataclasses import replace

import numpy as np
import pytest

from gabes import constants, kernels
from gabes.fwm_entry_state import (THERMAL_F3, _flight, core_average, crossing_map,
                                   solve_glass_entry)
from gabes.fwm_spatial_contracts import Path, comparison_setup

pytestmark = pytest.mark.skipif(not kernels.NUMBA_AVAILABLE, reason="optional Radau JIT not enabled")
P = comparison_setup("P", radius_m=2.85e-3)
SIM = comparison_setup("Sim", radius_m=2.85e-3)
RADIUS = 11e-3
COARSE = dict(polar=8, azimuth=8, speeds=4)


def _uncoupled():
    """85Rb states from |m_J m_I> alone: (F, m, vector) for J = 1/2, I = 5/2."""
    def spin(j):
        m = np.arange(j, -j-1, -1)
        plus = np.diag(np.sqrt(j*(j+1)-m[1:]*(m[1:]+1)), 1)
        return np.diag(m), plus
    (jz, jp), (iz, ip) = spin(.5), spin(2.5)
    h = np.kron(jz, iz) + .5*(np.kron(jp, ip.T)+np.kron(jp.T, ip))
    fz = np.kron(jz, np.eye(6)) + np.kron(np.eye(2), iz)
    energy, v = np.linalg.eigh(h+1e-6*fz)
    states = [(3 if e > 0 else 2, round(v[:, i] @ fz @ v[:, i]), v[:, i]) for i, e in enumerate(energy)]
    return sorted(states, key=lambda s: s[:2])


STATES = _uncoupled()
UPPER = np.array([f == 3 for f, _, _ in STATES])


def _dipoles():
    s = np.sqrt(1/3)
    electron = (np.diag([s, -s]), np.array([[0, np.sqrt(2)*s], [0, 0]]), np.array([[0, 0], [np.sqrt(2)*s, 0]]))
    basis = np.array([v for _, _, v in STATES])
    return [basis @ np.kron(d, np.eye(6)) @ basis.T for d in electron]


def _pumping_rates(rabi, detuning, gamma):
    """dp/dt = R p for the light-dressed ground states of one pi beam, spontaneous jumps only.

    rabi is dE/hbar for the J=1/2 to 1/2 dipole. No optical Bloch equations and no gabes code.
    """
    d = _dipoles()
    ground = constants.OMEGA_HF*UPPER
    excited = np.where(UPPER, 0., -2*np.pi*361.58e6)
    drive = .5*rabi*d[0]
    h = np.block([[np.diag(ground).astype(complex), drive],
                  [drive.T, np.diag(excited-detuning-.5j*gamma)]])
    value, vector = np.linalg.eig(h/1e9)
    rates = np.zeros((12, 12))
    for i in range(12):
        k = np.argmax(abs(vector[i])**2/np.linalg.norm(vector, axis=0)**2)
        amplitude = vector[12:, k]/np.linalg.norm(vector[:, k])
        rates[:, i] = gamma*sum(abs(q @ amplitude)**2 for q in d)
    return rates - np.diag(rates.sum(0))


def _rate_equation_exit(setup, impact, vx, vz, fraction, steps=160):
    w = setup.pump.waist_m
    peak = 2*setup.pump_power_w/np.pi/w**2
    rabi = constants.DIPOLE_D1*np.sqrt(2*peak/(constants.EPS_0*constants.C_LIGHT))/constants.HBAR
    detuning = setup.detuning_rad_s - setup.wavevectors_rad_m[0, 2]*vz
    x = np.linspace(-3.2, 3.2, steps+1)*w
    p = np.where(UPPER, fraction/7, (1-fraction)/5)
    h = (x[1]-x[0])/vx
    for middle in (x[1:]+x[:-1])/2:
        rate = _pumping_rates(rabi*np.exp(-(middle**2+impact**2)/w**2), detuning, constants.GAMMA)
        a = .5*h*rate
        p = np.linalg.solve(np.eye(12)-a, (np.eye(12)+a) @ p)
    return p[UPPER].sum()


@pytest.mark.parametrize("setup", [P, SIM], ids=["P", "Sim"])
def test_one_crossing_matches_independent_rate_equations(setup):
    """Self-broadening is in the 24-level atom only, hence the wider Sim tolerance."""
    w, vx = setup.pump.waist_m, 300.
    cases = [(b*w, vz) for b in (0., .7, 1.4) for vz in (-250., 0., 250.)]
    x = [(-4*w, b, 0.) for b, _ in cases]
    v = [(vx, 0., vz) for _, vz in cases]
    actual = crossing_map(setup, x, v, np.full(len(cases), 8*w/vx))
    expected = [[_rate_equation_exit(setup, b, vx, vz, f) for f in (0., 1.)] for b, vz in cases]
    thermal = np.array([1-THERMAL_F3, THERMAL_F3])
    tolerance = .008 if setup is P else .025
    np.testing.assert_allclose(actual @ thermal, np.array(expected) @ thermal, rtol=0, atol=tolerance)


def test_one_electron_randomization_erases_the_hyperfine_imbalance():
    """An F=3 state even in m loses all of its imbalance when the glass randomizes only the electron."""
    v = np.array([vector for _, _, vector in STATES])
    rho = v[UPPER].T @ v[UPPER]/7
    nucleus = np.einsum("aiaj->ij", rho.reshape(2, 6, 2, 6))
    after = np.kron(np.eye(2)/2, nucleus)
    assert np.trace(v[UPPER] @ after @ v[UPPER].T) == pytest.approx(THERMAL_F3, abs=1e-12)


def test_exact_limits():
    lost = solve_glass_entry(P, RADIUS, 0., polar=3, azimuth=3, speeds=2, steps=8)
    dark = solve_glass_entry(replace(P, pump_power_w=0.), RADIUS, .9, polar=3, azimuth=3, speeds=2, steps=8)
    for entry in (lost, dark):
        for f in (entry.entrance, entry.exit, entry.wall):
            np.testing.assert_allclose(f, THERMAL_F3, rtol=0, atol=1e-9)
    for bad in (-.1, 1.1, np.nan):
        with pytest.raises(ValueError):
            solve_glass_entry(P, RADIUS, bad)
    with pytest.raises(ValueError, match="clear"):
        solve_glass_entry(P, 3e-3, .5)


@pytest.fixture(scope="module")
def bare():
    return solve_glass_entry(P, RADIUS, (.2, .5), **COARSE)


def test_window_value_matches_a_random_walk(bare):
    """Independent transport: trace atoms back over four glass hits."""
    rng = np.random.default_rng(4)
    sigma = constants.thermal_speed(P.temperature_k, constants.MASS_85RB)
    cell, n, s = bare[1].cell, 1500, .5
    x = np.zeros((n, 3))
    normal = np.tile([0., 0., 1.], (n, 1))
    mean, factor = np.zeros(n), np.full(n, s)
    for _ in range(4):
        first = np.where(abs(normal[:, 2:]) > .5, [[1., 0., 0.]], [[0., 0., 1.]])
        second = np.cross(normal, first)
        v = sigma*(np.sqrt(-2*np.log(rng.random((n, 1))))*normal
                   + rng.normal(size=(n, 1))*first + rng.normal(size=(n, 1))*second)
        time = np.array([_flight(cell, a, b) for a, b in zip(x*(1-1e-12), v)])
        x = x + time[:, None]*v
        exits = crossing_map(P, x, -v, time)
        mean += factor*(exits @ [1-THERMAL_F3, THERMAL_F3] - THERMAL_F3)
        factor = factor*s*(exits[:, 1]-exits[:, 0])
        side = np.minimum(x[:, 2], cell.length_m-x[:, 2]) > 1e-9
        normal = np.where(side[:, None], -x*[1., 1., 0.]/cell.radius_m,
                          np.array([0., 0., 1.])*np.sign(cell.length_m/2-x[:, 2:]))
    error = mean.std()/np.sqrt(n)
    assert error < .004
    assert THERMAL_F3 + mean.mean() == pytest.approx(bare[1].entrance[0], abs=.004+3*error)


def test_side_atoms_stay_near_thermal_and_window_atoms_do_not(bare):
    low, high = bare
    assert np.all(high.wall-THERMAL_F3 < .02) and np.all(high.wall > THERMAL_F3)
    assert high.entrance[0]-THERMAL_F3 > .15
    assert np.all(low.entrance < high.entrance)
    # Red of F=2, blue of F=3: the Doppler shift makes the two windows unequal.
    assert high.entrance[0]-high.exit[0] > .05
    mean, share = core_average(high, P, 300e-6, samples=3000)
    assert .15 < share < .27
    assert THERMAL_F3 < mean < .625


def test_entry_of_a_sampled_chord(bare):
    entry, cell = bare[1], P.cell
    v = (100., 0., 200.)
    window = Path((1e-3, 0., 0.), v, 1e-6, 1.)
    assert entry.for_path(window) == pytest.approx(np.interp(1e-3, entry.radii_m, entry.entrance))
    side = Path((-cell.radius_m, 0., .5*cell.length_m), (300., 0., 0.), 1e-6, 1.)
    assert entry.for_path(side) == pytest.approx(entry.wall[2])


def test_spin_exchange_moves_the_side_glass_towards_thermal(bare):
    exchanged = solve_glass_entry(P, RADIUS, .5, spin_exchange=True, **COARSE)
    assert np.all(exchanged.wall < bare[1].wall) and np.all(exchanged.wall > THERMAL_F3)
