"""The two emission models of the spatial FWM atom. The default keeps the excited hyperfine coherence."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.sparse.linalg import expm_multiply
from scipy.sparse import csr_matrix

from gabes import constants, core, fwm_spatial_atom as reference, fwm_spatial_atom_fast as fast
from gabes import fwm_spatial_noise as noise, fwm_zeeman_response as zeeman
from gabes.fwm_spatial_contracts import LIMITS, Path, comparison_setup
from gabes.fwm_spatial_history import path_response

SECULAR, COMPLETE = zeeman.EMISSION_MODES
SIM = comparison_setup("Sim", radius_m=.004)
T, D, BEAT = SIM.temperature_k, SIM.detuning_rad_s, SIM.beat_rad_s
OMEGA = 2*np.pi*300e6
NAMES = ("density", "pump_polarization", "weak_polarization")
compiled = pytest.mark.skipif(not fast.NUMBA_AVAILABLE, reason="Radau requires Numba")


def _rel(a, b):
    return np.linalg.norm(a-b)/np.linalg.norm(b)


def _fields(t):
    x = t/t[-1]
    weak = np.exp(.12j*x[..., None, None])*np.array([[1., -.13j], [.68j, 1.+.4j]])
    return OMEGA*(1.+.2j*x), weak


def _run(solver, duration, steps, **kw):
    t = np.linspace(0., duration, steps+1)
    return solver.evolve_atom(T, D, BEAT, t, *_fields(t), **kw)


def test_setup_accepts_only_the_two_modes_and_keeps_the_default():
    assert SIM.emission_mode == COMPLETE
    assert replace(SIM, emission_mode=SECULAR).emission_mode == SECULAR
    for bad in ("all", None, 1):
        with pytest.raises(ValueError, match="emission_mode"):
            replace(SIM, emission_mode=bad)


@pytest.mark.parametrize("solver", [reference, pytest.param(fast, marks=compiled)])
def test_default_atom_is_the_complete_one_to_the_bit(solver):
    a, b, c = (_run(solver, 1e-9, 64, **kw) for kw in ({}, dict(emission_mode=COMPLETE), dict(emission_mode=SECULAR)))
    for name in NAMES:
        assert getattr(a, name).tobytes() == getattr(b, name).tobytes()
        assert getattr(a, name).tobytes() != getattr(c, name).tobytes()


def test_only_canceled_emission_products_are_dropped():
    for mode in zeeman.EMISSION_MODES:
        b = reference._blocks(T, mode)
        for q, ops in ((0, b.pump), (-1, b.weak)):
            raw = b.model.sector_bases[q]+b.model.sector_lindblad[q]
            if q == 0:
                raw = (zeeman._model_pump_cache(b.model)["dual"] @ raw @ b.basis).real
            assert np.max(abs(ops[0]-raw)) < 1e-14*np.max(abs(raw))
            if mode == SECULAR:
                np.testing.assert_array_equal(ops[0], raw)


@compiled
@pytest.mark.parametrize("duration,steps,refine", [(20e-12, 32, 16), (1e-9, 128, 64)])
def test_fast_and_reference_atoms_agree(duration, steps, refine):
    a = _run(fast, duration, steps, emission_mode=COMPLETE)
    b = _run(reference, duration, steps*refine, emission_mode=COMPLETE)
    assert a.diagnostics["state_valid"] and b.diagnostics["state_valid"]
    for name in NAMES:
        assert _rel(getattr(a, name), getattr(b, name)[::refine]) < LIMITS.relative_time_step


@compiled
def test_pump_state_equals_a_master_equation_with_three_polarization_jumps():
    """Full 576-dimensional generator, assembled here with one jump per emitted polarization."""
    m = zeeman.build_model(T, transit_rate=0.)
    n, one = len(m.level_F), np.eye(24)
    h = zeeman.pump_hamiltonian(OMEGA, m)-D*np.diag(np.isin(np.arange(n), m.atom.excited)*1.)
    jumps = [np.sqrt(constants.GAMMA)*m.dipoles[q] for q in (-1, 0, 1)]+list(m.atom.collapse_ops)
    loss = sum(c.conj().T @ c for c in jumps)
    generator = (np.kron(-1j*h-.5*loss, one)+np.kron(one, (1j*h-.5*loss).T)
                 + sum(np.kron(c, c.conj()) for c in jumps))
    t = np.linspace(0., 30e-9, 12001)
    pump = np.full(len(t), OMEGA+0j)
    exact = expm_multiply(csr_matrix(generator)*t[-1], m.thermal.astype(complex).ravel()).reshape(n, n)
    found = {mode: fast.evolve_atom(T, D, BEAT, t, pump, emission_mode=mode).density[-1]
             for mode in zeeman.EMISSION_MODES}
    assert _rel(found[COMPLETE], exact) < 1e-8
    assert _rel(found[SECULAR], exact) > 1e-4


@compiled
def test_free_exponential_for_both_sectors():
    with core.blas_single_thread():
        b, _, p, ps, ws, *_ = fast._plans(T, COMPLETE)
        assert len(ps.free_turning) and not len(ws.free_turning)
        assert not len(fast._plans(T, SECULAR)[3].free_turning)
        rng, h = np.random.default_rng(8), 1.35e-9
        for system, gen, order, ncol in zip((ps, ws), reference._generators(b, D, BEAT), (p, fast._order(b.weak)), (0, 3)):
            base = system.base-D*system.doppler+(1j*BEAT*system.diagonal if ncol else 0.)
            initial = rng.normal(size=(len(order), 2*ncol or 1))
            out = np.empty((3*len(order), initial.shape[1]))
            fast._free_step(system.free, system.free_turning, base, h, initial, out, ncol)
            if ncol:
                initial, out = (a[:, :ncol]+1j*a[:, ncol:] for a in (initial, out))
            for i, c in enumerate(fast.RADAU_NODES):
                assert _rel(out[i::3], expm(c*h*gen[np.ix_(order, order)]) @ initial) < 1e-12


@compiled
def test_stored_pump_path_belongs_to_its_emission_mode():
    t = np.linspace(0., 1e-9, 65)
    path = fast.evolve_atom(T, D, BEAT, t, *_fields(t), emission_mode=COMPLETE, return_pump_path=True).pump_path
    fast.evolve_atom(T, D, BEAT, t, *_fields(t), emission_mode=COMPLETE, pump_path=path)
    with pytest.raises(ValueError, match="pump path"):
        fast.evolve_atom(T, D, BEAT, t, *_fields(t), emission_mode=SECULAR, pump_path=path)


@pytest.mark.parametrize("radau", [False, pytest.param(True, marks=compiled)])
def test_path_response_takes_the_mode_from_setup(radau):
    path = Path((-1e-4, 0., .006), (200., 0., 30.), 1e-6, 1.)
    t = np.linspace(0., path.duration_s, 201)
    pump, weak = np.full(201, 1e3+0j), np.broadcast_to(np.eye(2), (201, 2, 2))
    stages = (np.full((200, 3), 1e3+0j), np.broadcast_to(np.eye(2), (200, 3, 2, 2))) if radau else None

    def source(setup):
        return path_response(setup, path, t, pump, weak, stage_samples=stages).weak_source
    base = source(SIM)
    np.testing.assert_array_equal(source(replace(SIM, emission_mode=COMPLETE)), base)
    assert 1e-6 < _rel(source(replace(SIM, emission_mode=SECULAR)), base) < .5


# --- Noise ------------------------------------------------------------------------

@compiled
def test_noise_atom_has_the_gain_response_and_a_closed_commutator():
    """One atom through a Gaussian pump, three slabs with a probe and a conjugate mode each."""
    from test_fwm_spatial_noise import COMMUTATOR, POSITIVE, SIGNS, WINDOW, _receivers, _scaled
    t = np.linspace(0., 6e-6, 181)
    x, layer = noise.radau_times(t), np.repeat(np.arange(3), 60)

    def pump(s):
        return 2*np.pi*250e6*np.exp(-((s/t[-1]-.5)*3.75)**2)+0j

    def receivers(s, slab):
        return _receivers((s/t[-1]-.5)*WINDOW/2.2+6.5, slab, 3, wave=(.4, -.3))
    stage, face = receivers(x, layer[:, None]*np.ones(3, int)), receivers(t, np.r_[0, layer])
    kernels = {mode: noise.chord_kernels(noise.ChordAtom.zeeman24(T, emission_mode=mode), D, BEAT, t, pump(x), stage)
               for mode in zeeman.EMISSION_MODES}
    history = fast.evolve_atom(T, D, BEAT, t, pump(t), face, stage_samples=(pump(x), stage), emission_mode=COMPLETE)
    gain = np.einsum("n,i,nipa,nipb->ab", np.diff(t), fast.RADAU_WEIGHTS, stage.conj(), history.stage_weak_polarization)
    assert _rel(-.5j*kernels[COMPLETE].response, gain) < 1e-10
    force = noise.slab_noise(_scaled(kernels[COMPLETE], 3e13), np.ones(4), np.tile(SIGNS, 2), 3)
    out, audit = noise.output_noise(noise.solve_slabs(force.drive, 3), force), force.audit()
    assert audit["commutator"] < COMMUTATOR and out.commutator_error < COMMUTATOR
    assert min(audit["minimum_eigenvalue"]) > POSITIVE
    assert _rel(kernels[COMPLETE].greater, kernels[SECULAR].greater) > 1e-4


@compiled
def test_seeded_plan_is_the_dense_atom_of_the_same_mode():
    from gabes import fwm_spatial_seeded as seeded, fwm_spatial_seeded_fast as compiled_seed
    from test_fwm_spatial_seeded import _chord, _seed
    t, x, pump, profile = _chord(24, 300.)
    seed = _seed(80., profile, .4, .5)
    detectors = profile[..., None, None]*np.array([[1.], [-.6], [1.], [-.6]])
    plan = compiled_seed.zeeman_plan(T, emission_mode=COMPLETE)
    found = compiled_seed.seeded_chord(plan, D, BEAT, t, pump, seed[..., None], detectors[:, :, :, None])
    drive = detectors[:, :, [2, 3, 0, 1]].conj()
    greater = np.einsum("njpk,njpb->kb", found.ordered[:, :, :, 0], drive)
    for mode in zeeman.EMISSION_MODES:
        exact = seeded.seeded_kernels(noise.SeededAtom.zeeman24(T, emission_mode=mode), D, BEAT, t, pump, seed, detectors)
        error = abs(greater-exact.greater).max()/abs(exact.greater).max()
        assert error < 1e-7 if mode == COMPLETE else error > 1e-5
