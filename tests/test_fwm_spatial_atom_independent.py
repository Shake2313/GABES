"""Checker's oracle for the finite-age Zeeman24 atom.

The 24 levels are rebuilt from uncoupled |mJ>|mI> states. The seed and the
conjugate enter as real finite fields in one full master equation; the linear
response comes from antisymmetric field differences. No operator, basis,
dissipator or integrator of the module under test is used.
"""
from functools import lru_cache

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.sparse import csr_matrix
from sympy import Rational as R
from sympy.physics.quantum.cg import CG

from gabes import constants, hyperfine
from gabes.fwm_spatial_atom import evolve_atom
from gabes.fwm_zeeman_response import EMISSION_MODES

T = 380.15
GAMMA = 2*np.pi*5.75e6
HFS_G, HFS_E = 2*np.pi*3*1011.910813e6, 2*np.pi*3*120.527e6
D, BETA = 2*np.pi*.9e9, -HFS_G + 2*np.pi*8e6
OMEGA = 2*np.pi*300e6


@lru_cache(maxsize=2)
def _atom(mode):
    half, spin = R(1, 2), R(5, 2)
    mj = [-half, half]
    mi = [-spin + k for k in range(6)]
    states = [(f, -f + k) for f in (2, 3) for k in range(2*f + 1)]
    # Columns: coupled states in the uncoupled basis, same for both manifolds.
    u = np.array([[float(CG(half, a, spin, b, f, m).doit()) for f, m in states]
                  for a in mj for b in mi])
    f = np.array([s[0] for s in states])
    # Lowering dipole <g mJ| d_q |e mJ'> in J, normalized to unit total decay.
    low = {}
    for q in (-1, 0, 1):
        d = np.array([[float(CG(half, b, 1, q, half, a).doit()) for b in mj] for a in mj])
        low[q] = u.T @ np.kron(d, np.eye(6)) @ u
    total = sum(d.T @ d for d in low.values())
    np.testing.assert_allclose(total, total[0, 0]*np.eye(12), atol=1e-12)
    low = {q: d/np.sqrt(total[0, 0]) for q, d in low.items()}
    lower = {}
    for q, d in low.items():
        lower[q] = np.zeros((24, 24))
        lower[q][:12, 12:] = d
    fs = np.r_[f, f]
    energy = np.r_[np.where(f == 3, HFS_G, 0.), np.where(f == 3, 0., -HFS_E)]
    pump = np.sqrt(3)*lower[0]
    weak = np.sqrt(1.5)*(lower[-1] - lower[1])
    density = hyperfine.number_density(T)
    ground = constants.ground_coherence_dephasing(T, density, floor=0.)
    optical = .5*(hyperfine.self_broadened_gamma(density) - constants.GAMMA)
    e = np.arange(24) >= 12
    decay = np.zeros((24, 24))
    decay += .5*GAMMA*(e[:, None].astype(float) + e[None, :])
    decay += optical*(e[:, None] != e[None, :])
    decay += .5*ground*(~e[:, None]*1. + ~e[None, :]*1.)
    decay -= ground*(~e[:, None] & ~e[None, :] & (fs[:, None] == fs[None, :]))
    jumps = [np.sqrt(GAMMA)*lower[q]*((fs[:, None] == fg) & (fs[None, :] == fe))
             for q in (-1, 0, 1) for fg in (2, 3) for fe in (2, 3)]
    if mode == "global_polarization":
        # One jump per emitted polarization, from both excited levels to both ground levels.
        jumps = [np.sqrt(GAMMA)*lower[q] for q in (-1, 0, 1)]
    # vec(J rho J^T), row-major, as one sparse matrix.
    refill = csr_matrix(sum(np.kron(j, j) for j in jumps))
    return energy, pump, weak, decay, refill


def _fields(t, length):
    """Smooth switch-on, complex and unequal pump and weak envelopes."""
    x = np.asarray(t)/length
    ramp = np.sin(.5*np.pi*np.clip(x/.4, 0., 1.))**2
    pump = OMEGA*ramp*(1. + .3j*x)
    seed = ramp*np.exp(.9j*x)
    conj_star = ramp*(.7 - .4j*x)
    return pump, seed, conj_star


def _oracle(length, times, mode, eps=2*np.pi*2e4):
    energy, pump_op, weak_op, decay, refill = _atom(mode)
    # (which weak field, complex amplitude): +-eps and +-i eps for both fields.
    cases = [(arm, eps*z) for arm in (0, 1) for z in (1, -1, 1j, -1j)]
    arms = np.array([c[0] for c in cases])
    amps = np.array([c[1] for c in cases])
    h0 = energy.copy()
    h0[12:] -= D
    split = -1j*(h0[:, None] - h0[None, :]) - decay

    def rhs(t, y):
        rho = y.reshape(-1, 24, 24)
        p, s, c = _fields(t, length)
        rot = np.exp(-1j*BETA*t)
        # Raising amplitude: pump, seed at beat BETA, conjugate at -BETA. The
        # column of the conjugate is linear in conj(E_c).
        raise_amp = np.where(arms == 0, amps*s*rot, np.conj(amps*c*rot)) + p
        weak_amp = raise_amp - p
        h = .5*(p*pump_op.T + np.conj(p)*pump_op)[None] + .5*(
            weak_amp[:, None, None]*weak_op.T + weak_amp.conj()[:, None, None]*weak_op)
        out = split*rho - 1j*(h @ rho - rho @ h)
        return out.ravel() + (refill @ rho.reshape(-1, 576).T).T.ravel()

    start = np.tile(np.diag(np.r_[np.ones(12)/12, np.zeros(12)]).astype(complex), (8, 1, 1))
    sol = solve_ivp(rhs, (0., times[-1]), start.ravel(), method="DOP853", t_eval=times,
                    rtol=1e-11, atol=1e-14)
    assert sol.success
    rho = sol.y.T.reshape(len(times), 8, 24, 24)
    weak = np.empty((len(times), 2, 2), complex)
    for arm in (0, 1):
        r = rho[:, 4*arm:4*arm + 4]
        odd = .5*(r[:, 0] - r[:, 1]) - .5j*(r[:, 2] - r[:, 3])
        y = .5*odd/eps*np.exp(1j*BETA*times)[:, None, None]
        weak[:, 0, arm] = np.einsum("ij,tji->t", weak_op, y)
        weak[:, 1, arm] = np.einsum("ij,tji->t", weak_op.T, y)
    mean = rho.mean(axis=1)
    return mean, np.einsum("ij,tji->t", pump_op, mean), weak


@pytest.mark.parametrize("mode", EMISSION_MODES)
@pytest.mark.parametrize("length,steps", [(4e-9, 4000), (30e-9, 16000)])
def test_finite_field_master_equation_reproduces_pump_and_nambu_response(length, steps, mode):
    times = np.linspace(0., length, 6)[1:]
    mean, pump_pol, weak = _oracle(length, times, mode)
    t = np.linspace(0., length, steps + 1)
    p, s, c = _fields(t, length)
    drives = np.zeros((len(t), 2, 2), complex)
    drives[:, 0, 0], drives[:, 1, 1] = s, c
    h = evolve_atom(T, D, BETA, t, p, drives, emission_mode=mode)
    pick = np.rint(times/length*steps).astype(int)
    # Populations do not depend on the phase convention of the basis.
    np.testing.assert_allclose(np.diagonal(h.density[pick], axis1=1, axis2=2).real,
                               np.diagonal(mean, axis1=1, axis2=2).real, atol=2e-6)
    scale = np.max(abs(pump_pol))
    np.testing.assert_allclose(h.pump_polarization[pick], pump_pol, atol=1e-5*scale)
    # Row and column phases of the weak polarization operator cancel in ss and
    # c*c*; the crossed elements carry its sign squared, which is one.
    for element in np.ndindex(2, 2):
        ref = weak[(slice(None),) + element]
        got = h.weak_polarization[(pick,) + element]
        assert np.max(abs(got - ref)) < 2e-4*np.max(abs(ref)), element


def test_step_error_of_a_full_crossing_is_second_order():
    """A thermal crossing holds many Raman cycles, so the step sets the error."""
    def mode_integral(steps):
        length = 4e-6
        t = np.linspace(0., length, steps + 1)
        g = np.exp(-((t - length/2)/(length/8))**2)
        drives = np.einsum("t,ij->tij", g, np.eye(2, dtype=complex))
        h = evolve_atom(T, D, BETA, t, OMEGA*g, drives)
        return np.tensordot(g, h.weak_polarization, axes=1)*length/steps

    coarse, middle, fine = (mode_integral(n) for n in (2048, 4096, 8192))
    ratio = np.linalg.norm(coarse - middle)/np.linalg.norm(middle - fine)
    assert 3.4 < ratio < 4.6
    assert np.linalg.norm(middle - fine) < 1e-3*np.linalg.norm(fine)
