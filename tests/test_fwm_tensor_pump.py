"""The tensor pump is an opt-in reference. Default routes retain their labels."""
from dataclasses import replace

import numpy as np
import pytest

from gabes import core, fwm_zeeman_response as z
from gabes.polarization_tensor import pi_even_tensor_basis


MHZ = 2*np.pi*1e6
DETUNINGS = MHZ*np.array([0., -100., -1048.58])


def _pump_readout(p):
    return np.trace(p.model.pump_coupling @ p.pump_state,
                    axis1=-2, axis2=-1)/p.pump_rabi_rad_s


def _matrix_parity(x, ref):
    # Compare each matrix independently, including both complex quadratures.
    err = np.linalg.norm(x - ref, axis=(-2, -1))
    assert np.all(err <= 1e-12*np.linalg.norm(ref, axis=(-2, -1)))


@pytest.mark.parametrize("emission_mode", z.EMISSION_MODES)
@pytest.mark.parametrize("omega", [1*MHZ, 100*MHZ, 300*MHZ])
def test_tensor_recovers_pump_sources_and_transverse_response(omega, emission_mode):
    kw = dict(chunk_size=2, emission_mode=emission_mode, velocity_weights=[1., 3., 2.])
    ref = z.prepare_pump(omega, DETUNINGS, **kw)
    p = z.prepare_pump(omega, DETUNINGS, tensor_pump=True, **kw)
    assert "tensor_pump_status" not in ref.diagnostics
    assert p.diagnostics["tensor_pump_status"] == "applied"
    assert p.diagnostics["steady_sector_dimension"] == 44
    assert p.diagnostics["max_pump_normalized_residual"] < 1e-12
    assert p.diagnostics["max_pump_trace_error"] < 1e-12
    assert p.diagnostics["max_pump_hermiticity_error"] < 1e-12
    assert p.diagnostics["minimum_pump_eigenvalue"] > -1e-12
    _matrix_parity(p.pump_state, ref.pump_state)
    np.testing.assert_allclose(_pump_readout(p), _pump_readout(ref), rtol=1e-12, atol=0.)
    for q in (-1, 1):
        _matrix_parity(p.sources[q], ref.sources[q])
        for name in ("response_bases", "velocity_diagonals", "readouts"):
            np.testing.assert_array_equal(getattr(p, name)[q], getattr(ref, name)[q])

    def response(prepared):
        return z.evaluate_prepared(prepared, MHZ*np.array([-2., 0., 3.]),
                                   analysis_frequency_axis_rad_s=[0., MHZ],
                                   return_velocity_chi=True, use_mirror_symmetry=False)

    a, b = response(p), response(ref)
    assert a.provenance["pump_solver"] == "tensor_schur_44"
    _matrix_parity(a.mean_pump_state, b.mean_pump_state)
    _matrix_parity(a.velocity_chi_matrix, b.velocity_chi_matrix)
    _matrix_parity(a.positive_frequency_chi_matrix, b.positive_frequency_chi_matrix)


def test_elimination_keeps_feedback_even_if_only_rank_one_is_observed():
    # Independent dense Schur complement using the full generator. Only
    # 20 low moments remain during the solve. The high 24 are reconstructed.
    omega, delta = 100*MHZ, -100*MHZ
    p = z.prepare_pump(omega, [delta], tensor_pump=True)
    assert p.diagnostics["tensor_pump_status"] == "applied"
    m = p.model
    s = m.sectors[0]
    frame = pi_even_tensor_basis(m.level_F, m.level_m, np.arange(24) >= 12, s)
    w = frame.basis
    h = z.pump_hamiltonian(omega, m) - delta*np.diag(np.repeat([0., 1.], 12))
    full = core.comm_super(h) + m.atom.lindblad
    with core.blas_single_thread():
        rho = core.steady_state_from_liouvillian(full, 24)
        lifted = np.zeros((576, 44), complex)
        lifted[s] = w
        op = (lifted.conj().T @ full @ lifted).real
        np.testing.assert_allclose(full @ lifted, lifted @ op, atol=np.max(abs(full))*1e-13, rtol=0.)
    op[0] = frame.trace
    low = np.count_nonzero(frame.ranks <= 2)
    assert low == 20
    a, b = op[:low, :low], op[:low, low:]
    c, d = op[low:, :low], op[low:, low:]
    source = np.eye(low)[0]
    response = np.linalg.solve(d, c)
    x = np.linalg.solve(a - b @ response, source)
    exact = w @ np.r_[x, -response @ x]
    np.testing.assert_allclose(exact, rho.ravel()[s], atol=1e-13, rtol=0.)
    np.testing.assert_allclose(p.pump_state[0], rho, atol=1e-13, rtol=0.)
    naive = w[:, :low] @ np.linalg.solve(a, source)
    read = m.pump_coupling.T.ravel()[s]
    assert abs(read @ (naive-exact)) > abs(read @ exact)
    truncated = np.zeros_like(rho)
    truncated.flat[s] = naive
    assert np.linalg.eigvalsh(truncated).min() < -1e-3


def test_explicit_tensor_solver_overrides_automatic_mirror_choice():
    def evaluate(**opts):
        return z.pump_weak_response_reference(
            100*MHZ, [MHZ], DETUNINGS, method=z.OPTICAL_ELIMINATION, **opts)
    assert evaluate().provenance["pump_solver"] == "mirror_real_44"
    out = evaluate(tensor_pump=True)
    assert out.provenance["pump_solver"] == "tensor_schur_44"
    assert out.diagnostics["tensor_pump_status"] == "applied"


@pytest.mark.parametrize("fault", ["pivot", "bad_state", "trace", "nonfinite", "nonreal"])
def test_rejected_second_chunk_replays_the_entire_dense_batch(monkeypatch, fault):
    original = core.solve_rank_chain
    calls = 0

    def corrupt(matrix, rhs, ranks):
        nonlocal calls
        calls += 1
        x = original(matrix, rhs, ranks)
        if calls == 2:
            if fault == "pivot":
                raise np.linalg.LinAlgError("singular")
            if fault == "trace":
                return 2*x
            x[:, -1] += {"bad_state": .1, "nonfinite": np.nan, "nonreal": 1j}[fault]
        return x

    monkeypatch.setattr(core, "solve_rank_chain", corrupt)
    ref = z.prepare_pump(100*MHZ, DETUNINGS, chunk_size=2)
    p = z.prepare_pump(100*MHZ, DETUNINGS, chunk_size=2, mirror_pump=True, tensor_pump=True)
    assert calls == 2
    assert p.diagnostics["tensor_pump_status"] == "solve_fallback"
    assert p.diagnostics["steady_sector_dimension"] == 88
    np.testing.assert_array_equal(p.pump_state, ref.pump_state)
    for q in (-1, 1):
        np.testing.assert_array_equal(p.sources[q], ref.sources[q])


def test_extra_rank_coupling_disables_tensor_reduction(monkeypatch):
    m = z.build_model()
    w = pi_even_tensor_basis(m.level_F, m.level_m, np.arange(24) >= 12, m.sectors[0]).basis
    # Hermiticity and trace preserving, but directly drives K=6 from K=0.
    ops = dict(m.sector_lindblad)
    ops[0] = ops[0] + 100.*np.outer(w[:, -1], w[:, 0].conj())
    modified = replace(m, sector_lindblad=ops)
    monkeypatch.setattr(z, "build_model", lambda *args, **kwargs: modified)
    p = z.prepare_pump(MHZ, DETUNINGS, tensor_pump=True)
    assert p.diagnostics["tensor_pump_status"] == "structure_fallback"
    np.testing.assert_array_equal(p.pump_state, z.prepare_pump(MHZ, DETUNINGS).pump_state)


@pytest.mark.parametrize("omega,opts,status", [
    (0., {}, "zero_pump"), (100*MHZ, {"transit_rate": 0.}, "no_reset")])
def test_shortcuts_match_unreduced_behavior(omega, opts, status):
    ref = z.prepare_pump(omega, DETUNINGS, **opts)
    p = z.prepare_pump(omega, DETUNINGS, tensor_pump=True, **opts)
    assert p.diagnostics["tensor_pump_status"] == status
    np.testing.assert_array_equal(p.pump_state, ref.pump_state)
