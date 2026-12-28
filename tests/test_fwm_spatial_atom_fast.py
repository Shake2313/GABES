"""Fixed-physics numerical checks for the optional Radau solver."""

import numpy as np
import pytest

from gabes import core, fwm_spatial_atom as reference, fwm_spatial_atom_fast as fast, kernels
from gabes.fwm_spatial_contracts import LIMITS, comparison_setup


SIM = comparison_setup("Sim", radius_m=.012)
T, D, BETA = SIM.temperature_k, SIM.detuning_rad_s, SIM.beat_rad_s
OMEGA = 2*np.pi*300e6
compiled = pytest.mark.skipif(not kernels.NUMBA_AVAILABLE, reason="optional Radau JIT not enabled")


def _rel(actual, expected):
    return np.linalg.norm(actual-expected)/np.linalg.norm(expected)


def _check(a):
    assert a.diagnostics["integrator"] == "radau_iia_5_numba"
    assert a.diagnostics["max_radau_solve_residual"] <= 1e-10
    assert a.diagnostics["state_valid"]
    assert a.diagnostics["max_pump_trace_error"] <= LIMITS.trace
    assert a.diagnostics["max_pump_hermiticity_error"] <= LIMITS.hermiticity
    assert a.diagnostics["max_response_trace_error"] <= LIMITS.trace
    assert a.diagnostics["minimum_pump_eigenvalue"] >= LIMITS.min_eigenvalue


@compiled
def test_full_collocation_system_without_elimination():
    # One complex step, compare all stages to unpermuted dense collocation.
    # Construct I - h*A*L instead of A_inv/h - L and do not eliminate.
    rng = np.random.default_rng(109)
    duration = 13e-12
    nodes = fast.stage_times([0., duration])[0]
    pump = OMEGA * (1.+.4j*np.sin(nodes/duration))
    weak = rng.normal(size=(3, 2, 2)) + 1j*rng.normal(size=(3, 2, 2))
    result = fast.evolve_atom(T, D, BETA, [0., duration], [OMEGA, pump[-1]],
                              [np.eye(2), weak[-1]], stage_samples=(pump[None], weak[None]))
    b = reference._blocks(T)
    p0, w0 = reference._generators(b, D, BETA)

    def solve(base, terms, rhs):
        n = len(base)
        h_a = duration*fast._A
        g = np.stack([base + u.real*terms[2] + u.imag*terms[3] for u in pump])
        mat = np.eye(3*n)-np.einsum("ij,jab->iajb", h_a, g).reshape(3*n, 3*n)
        return np.linalg.solve(mat, rhs.reshape(3*n, -1)).reshape(3, n, -1)

    with core.blas_single_thread():
        r = solve(p0, b.pump, np.tile(b.initial, (3, 1)))[:, :, 0]
        src = np.einsum("vik,sk,svb->sib", b.sources, r, weak)
        y = solve(w0, b.weak, duration*np.einsum("ij,jab->iab", fast._A, src))
    pol = b.model.pump_coupling.T.ravel()[b.model.sectors[0]]
    assert _rel(result.stage_pump_polarization[0], r @ b.basis.T @ pol) < 1e-12
    assert _rel(result.stage_weak_polarization[0], b.readout @ y) < 1e-12


@compiled
def test_gaussian_crossing_against_converged_sdirk():
    # Frozen in-memory control. Reference SDIRK 16,384 and 32,768 steps
    # with second-order Richardson extrapolation, not an experimental fit.
    # They were made with the hyperfine-secular emission.
    oracle = 1e-12*np.array([[-2.50135746-4.23262857j, 11.6895267+1.11120631j],
                            [11.6932789+1.08232068j, 10.1173015-.293659285j]])

    def fields(t):
        x = -4.+t*5e5
        return OMEGA*np.exp(-x*x), np.exp(-4*x*x)[..., None, None]*np.eye(2)

    t = np.linspace(0., 16e-6, 2049)
    samples = fields(fast.stage_times(t))
    a = fast.evolve_atom(T, D, BETA, t, *fields(t), stage_samples=samples,
                         emission_mode="hyperfine_secular")
    _check(a)
    weight = fast.RADAU_WEIGHTS * np.diff(t)[:, None]
    w = samples[1][:, :, 0, 0]
    observed = np.einsum("ij,ijab->ab", weight*w, a.stage_weak_polarization)/np.sum(weight*w*w)
    assert _rel(observed, oracle) < LIMITS.relative_time_step


@compiled
def test_batch_complex_measure_pairing_and_transient_convergence():
    def fields(t):
        x = t/t[-1]
        pump = OMEGA*(1.+.2j*x)
        drive = np.exp(.12j*x[:, None, None])*np.array([[1., -.13j], [.68j, 1.+.4j]])
        return pump, drive

    t = np.linspace(0., 20e-12, 33)
    pump, drive = fields(t)
    p, q = fast.evolve_batch(T, [D, D], [BETA, -BETA], [t, t], [pump, pump],
                             [drive, drive[:, ::-1].conj()])
    _check(p)
    _check(q)
    assert _rel(q.weak_polarization, p.weak_polarization[:, ::-1].conj()) < LIMITS.pairing
    tf = np.linspace(0., t[-1], 513)
    ref = reference.evolve_atom(T, D, BETA, tf, *fields(tf))
    assert ref.diagnostics["state_valid"]
    for name in ("density", "pump_polarization", "weak_polarization"):
        assert _rel(getattr(p, name), getattr(ref, name)[::16]) < LIMITS.relative_time_step


@compiled
def test_dark_and_long_uniform_and_independent_path_grids():
    t = np.r_[0., np.geomspace(3e-9, 1e-3, 256)]
    p = np.full_like(t, OMEGA)
    w = np.broadcast_to(np.eye(2), (len(t), 2, 2))
    ref = reference.evolve_atom(T, D, BETA, t, p, w)
    a = fast.evolve_atom(T, D, BETA, t, p, w)
    b, dark = fast.evolve_batch(T, [D, -D], BETA, [t, t/2], [p, p*0])
    for result in (a, b, dark):
        _check(result)
    assert b.weak_polarization is None and b.stage_weak_polarization is None
    assert not np.any(dark.pump_polarization)
    assert np.max(abs(dark.density - np.diag(np.r_[np.ones(12)/12, np.zeros(12)]))) < LIMITS.trace
    np.testing.assert_allclose(b.pump_polarization, a.pump_polarization, rtol=1e-12)
    assert _rel(a.weak_polarization[-1], ref.weak_polarization[-1]) < LIMITS.relative_uniform


def test_no_silent_fallback():
    with kernels.numpy_only(), pytest.raises(RuntimeError, match="Numba"):
        fast.evolve_atom(T, D, BETA, [0., 1e-9], [1., 2.])


@compiled
def test_invalid_drive_or_times():
    with pytest.raises(ValueError, match="endpoint"):
        fast.evolve_atom(T, D, BETA, [0., 1e-9], [1., 2.])
    with pytest.raises(ValueError, match="endpoints"):
        fast.evolve_atom(T, D, BETA, [0., 1e-9], [1., 2.], stage_samples=(np.ones((1, 3)), None))
    with pytest.raises(ValueError, match="time"):
        fast.evolve_atom(T, D, BETA, [0., 0.], [1., 1.])


@compiled
@pytest.mark.parametrize("columns", [1, 5, 12, 40])
def test_shared_factorization_agrees_with_independent_drive_pairs(columns):
    rng = np.random.default_rng(121)
    t = np.linspace(0., 1e-6, 17)
    pump = OMEGA*np.exp(-np.linspace(-4., 4., len(t))**2)
    # An unrelated second detuning, time grid and pump also exercise
    # independence between paths sharing the compiled batch.
    drives = rng.normal(size=(2, len(t), 2, columns)) + 1j*rng.normal(size=(2, len(t), 2, columns))
    if columns > 1:
        drives[..., 1] = 0.
    args = ([D, -D], [BETA, BETA], [t, t*.8], [pump, pump*.3j])
    paths = fast.evolve_batch(T, *args, drives)
    for i, path in enumerate(paths):
        assert path.weak_polarization.shape == (len(t), 2, columns)
        assert path.stage_weak_polarization.shape == (len(t)-1, 3, 2, columns)
        if columns > 1:
            assert not path.stage_weak_polarization[..., 1].any()
        for j in range(0, columns, 2):
            pair = np.zeros((len(t), 2, 2), complex)
            count = min(2, columns-j)
            pair[..., :count] = drives[i, ..., j:j+count]
            ref = fast.evolve_atom(T, *(a[i] for a in args), pair)
            np.testing.assert_array_equal(path.density, ref.density)
            for name in ("weak_polarization", "stage_weak_polarization"):
                np.testing.assert_allclose(getattr(path, name)[..., j:j+count],
                                           getattr(ref, name)[..., :count], rtol=1e-12, atol=1e-24)


@compiled
def test_reject_invalid_column_shapes():
    t = np.linspace(0., 1e-6, 8)
    for shape in [(8, 2, 0), (8, 1, 3), (8, 2)]:
        with pytest.raises(ValueError, match="ncol"):
            fast.evolve_atom(T, D, BETA, t, t, np.zeros(shape))
    with pytest.raises(ValueError, match="stage samples"):
        fast.evolve_atom(T, D, BETA, t, t, np.ones((8, 2, 3)),
                         stage_samples=(fast.stage_times(t), np.ones((7, 3, 2, 2))))


@compiled
def test_pump_residual_correction_on_slow_complex_crossing():
    # A stiff, chirped Gaussian flight exercises the solve at all three
    # stages. Only linear accuracy is tested here, not mesh convergence.
    duration = 1.2e-3
    t = np.linspace(0., duration, 201)

    def field(times):
        x = 6*times/duration-3
        return OMEGA*np.exp(-x*x+1j*(1.3*x-.4))

    args = (T, D, BETA, t, field(t))
    ps = field(fast.stage_times(t))
    corrected = fast.evolve_atom(*args, stage_samples=(ps, None))
    _check(corrected)
    assert corrected.diagnostics["max_pump_trace_error"] < 1.e-12
    assert corrected.diagnostics["max_radau_solve_residual"] < 1.e-15

    # Both arms use the same corrected pump stages as the isolated pump.
    weak = np.broadcast_to(np.eye(2), (len(t), 2, 2))
    ws = np.broadcast_to(np.eye(2), (*ps.shape, 2, 2))
    coupled = fast.evolve_atom(*args, weak, stage_samples=(ps, ws))
    _check(coupled)
    np.testing.assert_array_equal(coupled.density, corrected.density)
    np.testing.assert_array_equal(coupled.stage_pump_polarization, corrected.stage_pump_polarization)
