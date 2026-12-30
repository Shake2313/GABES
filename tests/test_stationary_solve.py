"""The one trace-bordered steady-state solve in gabes.core and its callers."""
import numpy as np
import pytest

from gabes import core


def _lindblad(n, seed):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    L = core.comm_super(0.5 * (a + a.conj().T))
    for _ in range(3):
        c = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        L = L + core.dissipator(0.6 * c)
    return L


def test_population_trace_rows():
    assert np.array_equal(core.population_trace(3), [1, 0, 0, 0, 1, 0, 0, 0, 1])
    assert np.array_equal(core.population_trace(3, "hermitian"), [1, 1, 1, 0, 0, 0, 0, 0, 0])
    assert not core.population_trace(3).flags.writeable
    with pytest.raises(ValueError):
        core.population_trace(3, "spherical")


@pytest.mark.parametrize("n", [2, 4, 6])
def test_stationary_solve_is_trace_one_null_vector(n):
    L = np.stack([_lindblad(n, seed) for seed in range(3)])
    kept = L.copy()
    x = core.stationary_solve(L, core.population_trace(n))
    assert np.array_equal(L, kept)                     # input untouched by default
    assert np.allclose(x @ core.population_trace(n), 1.0, atol=1e-13)
    residual = np.einsum("bij,bj->bi", L, x)
    assert np.max(np.abs(residual)) < 1e-12 * np.max(np.abs(L))
    rho = core.steady_state_from_liouvillian(L, n)
    assert np.array_equal(rho.reshape(3, n * n), x)


@pytest.mark.parametrize("n", [2, 3, 5])
def test_real_hermitian_frame_matches_complex_vec_frame(n):
    L0 = _lindblad(n, 7)
    S_v = core.comm_super(np.diag(np.linspace(-1.0, 1.0, n)).astype(complex))
    deff = np.linspace(-2.0, 2.0, 5)
    real = core.steady_state_batched(L0, deff, S_v, n)
    vec = core.steady_state_from_liouvillian(L0[None] - deff[:, None, None] * S_v[None], n)
    assert np.max(np.abs(real - vec)) < 1e-12


def test_coupled_regions_share_one_global_trace():
    n, M = 3, 9
    light, dark = _lindblad(n, 1), _lindblad(n, 2)
    g_out, g_in = 0.4, 0.15
    eye = np.eye(M)
    A = np.block([[light - g_out * eye, g_in * eye], [g_out * eye, dark - g_in * eye]])
    trace = np.concatenate((core.population_trace(n),) * 2)
    x = core.stationary_solve(A, trace)
    occupation = x[:M] @ core.population_trace(n)
    assert abs(x @ trace - 1.0) < 1e-13
    assert abs(occupation - g_in / (g_in + g_out)) < 1e-12   # exchange balance


@pytest.mark.parametrize("dtype", [complex, float])
def test_factored_states_and_trace_zero_response(dtype):
    n = 3
    L = np.stack([_lindblad(n, seed) for seed in range(4)])
    if dtype is float:                                 # real Hermitian frame
        L = core.to_real_liouvillian(L, n)
        trace = core.population_trace(n, "hermitian")
    else:
        trace = core.population_trace(n)
    states, factors = core.stationary_factored(L, trace)
    assert np.max(np.abs(states - core.stationary_solve(L, trace))) < 1e-12
    forcing = np.random.default_rng(3).standard_normal(states.shape).astype(states.dtype)
    response = core.stationary_response(factors, forcing)
    assert np.max(np.abs(response @ trace)) < 1e-12     # row 0 carries the trace
    residual = np.einsum("bij,bj->bi", L, response) + forcing
    assert np.max(np.abs(residual[:, 1:])) < 1e-11 * np.max(np.abs(L))


def test_floquet_solve_is_truncated_order_one():
    n = 4
    L0 = _lindblad(n, 11)
    V = np.tril(np.random.default_rng(5).standard_normal((n, n)), -1).astype(complex)
    Cp, Cm = core.comm_super(V), core.comm_super(V.conj().T)
    S_v = core.comm_super(np.diag([0.0, 0.0, 1.0, 1.0]).astype(complex))
    deff = np.linspace(-1.0, 1.0, 4)
    old = core.floquet_solve(L0, Cp, Cm, 0.8, deff, S_v, n)
    new = core.floquet_solve_truncated(L0, Cp, Cm, 0.8, deff, S_v, n, n_f=1)
    for a, b in zip(old, new):
        assert np.array_equal(a, b)


# R02a: one real-basis converter for every real-frame call path.

def _reference_real(L, n):
    """Independent arithmetic: the projection written out with the basis."""
    U = core.hermitian_basis(n)
    return np.real(U.conj().T @ L @ U)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_shared_converter_is_bit_identical_on_stationary_and_velocity_terms(n):
    L0 = _lindblad(n, 21)
    S_v = core.comm_super(np.diag(np.linspace(-1.0, 1.0, n)).astype(complex))
    for operator in (L0, S_v, np.stack([L0, S_v])):
        assert np.array_equal(core.to_real_liouvillian(operator, n), _reference_real(operator, n))
    # steady_state_batched consumes exactly these two real coefficients.
    deff = np.linspace(-1.5, 1.5, 4)
    U = core.hermitian_basis(n)
    A = _reference_real(L0, n)[None] - deff[:, None, None] * _reference_real(S_v, n)[None]
    r = core.stationary_solve(A, core.population_trace(n, "hermitian"), overwrite_a=True)
    expected = (r @ U.T).reshape(deff.size, n, n)
    assert np.array_equal(core.steady_state_batched(L0, deff, S_v, n), expected)


def test_compiled_real_frame_callers_use_the_shared_converter(monkeypatch):
    import inspect
    from gabes import kernels

    source = inspect.getsource(kernels)
    assert "np.real(Uh @" not in source and "@ U).real" not in source
    assert source.count("core.to_real_liouvillian(") >= 9
    calls = []
    original = core.to_real_liouvillian
    monkeypatch.setattr(core, "to_real_liouvillian",
                        lambda L, n: calls.append(n) or original(L, n))
    n = 3
    core.steady_state_batched(_lindblad(n, 4), np.zeros(2),
                              core.comm_super(np.eye(n, dtype=complex)), n)
    assert calls == [n, n]


# R02b: Hermiticity preservation of the complete generator is checked before
# the real projection; a failure takes the complex path or raises a diagnostic.

def _non_preserving_two_level():
    """Track-B R02 counterexample: H = A = [[0, 1], [0, 0]] (not Hermitian)."""
    A = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)
    return core.comm_super(A) + core.dissipator(A)


def test_non_preserving_generator_is_rejected_by_the_real_converter():
    L = _non_preserving_two_level()
    with pytest.raises(core.HermiticityPreservationError) as caught:
        core.to_real_liouvillian(L, 2)
    error = caught.value
    assert error.index == ()
    assert abs(error.max_imag - np.sqrt(0.5)) < 1e-12      # the dropped part
    assert error.max_imag > error.rtol * error.scale
    # Batched: the worst matrix is located, the valid one does not hide it.
    stack = np.stack([_lindblad(2, 1), L])
    with pytest.raises(core.HermiticityPreservationError) as caught:
        core.to_real_liouvillian(stack, 2)
    assert caught.value.index == (1,)


def test_non_preserving_generator_takes_the_complex_steady_state_path():
    L = _non_preserving_two_level()
    S_v = np.zeros_like(L)
    deff = np.array([0.0])
    with pytest.warns(core.HermiticityPreservationWarning):
        rho = core.steady_state_batched(L, deff, S_v, 2)
    expected = core.steady_state_from_liouvillian(L[None], 2)
    assert np.array_equal(rho, expected)
    assert abs(np.trace(rho[0]) - 1.0) < 1e-14
    assert np.linalg.norm(L @ rho[0].reshape(-1)) < 1e-13   # the complex solve solves L
    # The old silent projection would have returned a state that does not.
    U = core.hermitian_basis(2)
    projected = np.real(U.conj().T @ L @ U)
    r = core.stationary_solve(projected[None], core.population_trace(2, "hermitian"))
    old = (r @ U.T).reshape(2, 2)
    assert np.linalg.norm(L @ old.reshape(-1)) > 0.2         # Track-B: 0.2357


def test_velocity_term_is_checked_not_assumed_from_the_hamiltonian():
    # A Hermitian L0 with a non-preserving velocity coefficient must still fail.
    n = 2
    L0 = _lindblad(n, 3)
    bad_velocity = core.comm_super(np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex))
    with pytest.raises(core.HermiticityPreservationError):
        core.to_real_liouvillian(bad_velocity, n)
    with pytest.warns(core.HermiticityPreservationWarning):
        core.steady_state_batched(L0, np.linspace(-1.0, 1.0, 3), bad_velocity, n)


@pytest.mark.parametrize("n", [2, 3, 4, 6])
def test_valid_dissipators_and_roundoff_pass_bit_identically(n):
    rng = np.random.default_rng(40 + n)
    L0 = _lindblad(n, 50 + n)
    # Large Hamiltonian scale beside small decay rates: roundoff stays relative.
    H = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    big = core.comm_super(1e9 * (H + H.conj().T)) + L0
    reset = core.thermal_reset_superoperator(0.3, np.full(n, 1.0 / n))
    batch = np.stack([L0, big, L0 + reset, np.zeros_like(L0)])
    U = core.hermitian_basis(n)
    for operator in (L0, big, batch):
        C = U.conj().T @ operator @ U
        assert core.hermiticity_violation(C) is None
        assert np.array_equal(core.to_real_liouvillian(operator, n), np.real(C))


def test_tolerance_sits_between_roundoff_and_a_small_physical_violation():
    n = 3
    L0 = _lindblad(n, 7)
    U = core.hermitian_basis(n)
    scale = np.max(np.abs(U.conj().T @ L0 @ U))
    A = np.zeros((n, n), dtype=complex)
    A[0, 1] = 1.0
    tiny = core.comm_super(A) * scale * 1e-9                   # physical, small
    with pytest.raises(core.HermiticityPreservationError):
        core.to_real_liouvillian(L0 + tiny, n)
    assert core.HERMITICITY_RTOL < 1e-9


def test_xq_all_migrated_real_superoperator_projections_are_guarded():
    """Closing evidence for DAG XQ: no unchecked real-basis discard remains in migrated files."""
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    # Verify dead unchecked attribute was removed from transport.py.
    transport_src = (root / "gabes" / "quantum" / "transport.py").read_text(encoding="utf-8")
    assert "_dissipator_drift" not in transport_src

    # Verify magneto._exact_doppler_average uses core.to_real_liouvillian.
    magneto_src = (root / "gabes" / "schemes" / "magneto.py").read_text(encoding="utf-8")
    assert "(Uh @ X @ U).real" not in magneto_src
    assert "core.to_real_liouvillian(X, n)" in magneto_src

    # Every projection still goes through the same per-matrix guard.
    # Check the two shared entry points and every named call site.
    import ast
    import inspect
    guard = inspect.getsource(core.checked_real_projection)
    assert "hermiticity_violation(" in guard and "raise HermiticityPreservationError" in guard
    assert "checked_real_projection(" in inspect.getsource(core.real_operator_in_basis)
    sites = {
        "gabes/schemes/fwm/longitudinal.py": {
            "__init__": "real_operator_in_basis",
            "_mean_atomic_harmonics": "real_operator_in_basis",
        },
        "gabes/optical_bloch.py": {"_pi_mirror_model": "real_operator_in_basis"},
        "gabes/_field_sdirk.py": {
            "inverse": "checked_real_projection",
            "prepare": "checked_real_projection",
        },
        "gabes/fwm_zeeman_response.py": {
            "_build_weak_source_maps": "checked_real_projection",
            "_mirror_gen_cache": "real_operator_in_basis",
        },
    }
    for rel, expected in sites.items():
        tree = ast.parse((root / rel).read_text(encoding="utf-8"))
        for name, guard_name in expected.items():
            functions = [f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name == name]
            assert any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                       and isinstance(node.func.value, ast.Name) and node.func.value.id == "core"
                       and node.func.attr == guard_name
                       for f in functions for node in ast.walk(f)), (rel, name, guard_name)


def test_xq_non_preserving_counterexample_rejected_by_hermiticity_guard():
    """A non-Hermiticity-preserving projection must raise instead of silently dropping Im."""
    from gabes.schemes.magneto import SinglePairMagnetoReference

    bad = _non_preserving_two_level()
    # Direct helper check matches exact dropped imaginary part.
    U = core.hermitian_basis(2)
    C = U.conj().T @ bad @ U
    failure = core.hermiticity_violation(C)
    assert failure is not None
    with pytest.raises(core.HermiticityPreservationError):
        core.to_real_liouvillian(bad, 2)

    # Magneto single-pair reference must reject a non-preserving generator via to_real_liouvillian.
    class _BadAtom:
        n_levels = 2
        S_v = bad
        couplings = {+1: (), -1: ()}

    with pytest.raises(core.HermiticityPreservationError):
        SinglePairMagnetoReference._exact_doppler_average(
            _BadAtom(), np.zeros((4, 4), dtype=complex), np.zeros((4, 4), dtype=complex),
            None, np.zeros(1), 0.0, 0.0, 1.0, 0.0, 1.0, 300.0, None, {},
        )
