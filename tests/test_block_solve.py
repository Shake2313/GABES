"""Restored optical solves, independently scaled sources and refusal paths."""
import numpy as np
import pytest

from gabes import core, kernels
from gabes.block_solve import columns_resolved
from gabes_lab.tools import check_block_solve as optics
from gabes_lab.tools.check_block_solve import BlockElimination


@pytest.mark.parametrize("real", [False, True])
def test_factor_once_restore_both_blocks_and_algebraic_transpose(real, monkeypatch):
    rng = np.random.default_rng(442)
    m = rng.normal(size=(6, 6)) + 20*np.eye(6)
    if not real:
        m = m + 1j*rng.normal(size=m.shape)
    original = m.copy()
    rhs = rng.normal(size=(6, 3)) + 1j*rng.normal(size=(6, 3))
    rhs *= [1., 1e-29, 0.]
    rows = rng.normal(size=(2, 6)) + 1j*rng.normal(size=(2, 6))
    plan = BlockElimination(m, [True, False, True, False, False, True])
    m[0, 0] += .75
    monkeypatch.setattr(optics, "_factor", lambda *a: pytest.fail("refactored"))
    for b in (rhs, rhs[:, 0]):
        np.testing.assert_allclose(plan.solve(b), np.linalg.solve(original, b), rtol=1e-12)
    y = plan.solve(rows.T, transpose=True).T
    np.testing.assert_allclose(y, core.solve_projected_rows(original, rows), rtol=1e-12)
    np.testing.assert_allclose(y @ rhs, rows @ plan.solve(rhs), rtol=1e-12)
    assert not np.allclose(y, core.solve_projected_rows(m, rows))


def test_weak_column_cannot_hide_behind_strong_source():
    rhs = np.diag([1., 1e-30, 0.])
    x = rhs.copy()
    x[1, 1] = 0.
    assert not columns_resolved(np.eye(3), x, rhs, rhs-x)
    assert columns_resolved(np.eye(3), rhs, rhs, rhs-rhs)


@pytest.mark.parametrize("pivot", [0., 1e-30])
def test_unresolved_block_replays_complete_system(pivot):
    m = np.array([[1., 2.], [3., pivot]])
    plan = BlockElimination(m, [False, True])
    b = np.array([4., 5.])
    actual = plan.solve(b, accept=lambda x: pytest.fail("unsafe pivot"))
    np.testing.assert_array_equal(actual, np.linalg.solve(m, b))


def test_singular_full_system_retains_direct_failure():
    plan = BlockElimination(np.ones((2, 2)), [True, False])
    with pytest.raises(np.linalg.LinAlgError):
        plan.solve([1., 1.])


def test_growing_defect_replays_both_sources(monkeypatch):
    rhs = np.diag([1., 1e-18])
    plan = BlockElimination(np.eye(2), [True, False])
    calls = []

    def bad_apply(source, transpose):
        calls.append(source.copy())
        return -source

    monkeypatch.setattr(plan, "_apply", bad_apply)
    x = plan.solve(rhs, accept=lambda x: pytest.fail("growing residual"))
    np.testing.assert_array_equal(x, rhs)
    np.testing.assert_array_equal(calls, [rhs, 2*rhs])


def test_readout_can_veto_an_exact_solution(monkeypatch):
    plan = BlockElimination(np.eye(2), [False, True])
    seen = []
    direct = np.linalg.solve

    def log(matrix, source):
        seen.append(matrix)
        return direct(matrix, source)

    monkeypatch.setattr(np.linalg, "solve", log)
    np.testing.assert_array_equal(plan.solve([1., 2.], accept=lambda x: False), [1., 2.])
    assert len(seen) == 1


@pytest.mark.parametrize("mask", [[False, False], [True], [0, 1], [True, True]])
def test_invalid_partition(mask):
    with pytest.raises(ValueError, match="partition"):
        BlockElimination(np.eye(2), mask)


def test_nonfinite_and_malformed_inputs():
    with pytest.raises(ValueError, match="finite"):
        BlockElimination(np.diag([1., np.inf]), [False, True])
    plan = BlockElimination(np.eye(2), [False, True])
    for rhs in (np.zeros((2, 0)), [np.nan, 1.], [1.], np.ones((2, 1, 1))):
        with pytest.raises(ValueError):
            plan.solve(rhs)


def test_real_eit_and_complex_sideband_optical_partitions():
    with core.blas_single_thread(), kernels.numpy_only():
        cases = [*optics.lambda_scan("eit", None, [0., .37]),
                 *optics.lambda_scan("cpt", .0001, [0., .000001]),
                 optics.rydberg_if(0., 40.), optics.rydberg_if(1.7, 500.)]
    for i, (m, b, row, optical, observed) in enumerate(cases):
        assert optical.sum() == (4 if i < 4 else 6)
        check = optics.check(m, b, row, optical, observed)
        assert check["selected_error"] <= 1e-12
        direct = np.linalg.solve(m, b)
        result = BlockElimination(m, optical).solve(
            b, accept=lambda state: np.allclose(state, direct, rtol=1e-12, atol=0.))
        np.testing.assert_allclose(result, direct, rtol=1e-12, atol=0.)
        np.testing.assert_allclose(row @ result, observed, rtol=1e-12, atol=0.)


def test_exact_columns_need_no_full_lu(monkeypatch):
    m = np.array([[3., 2.], [1., 2.]])
    plan = BlockElimination(m, [False, True])
    monkeypatch.setattr(np.linalg, "solve", lambda *a: pytest.fail("unexpected replay"))
    rhs = np.array([[5., 0.], [3., 0.]])
    np.testing.assert_array_equal(plan.solve(rhs), np.array([[1., 0.], [1., 0.]]))
    np.testing.assert_array_equal(plan.solve(m.T @ rhs, transpose=True), rhs)


def test_nonfinite_intermediate_replays_direct(monkeypatch):
    plan = BlockElimination(np.eye(2), [False, True])
    monkeypatch.setattr(plan, "_apply", lambda b, t: b*np.inf)
    np.testing.assert_array_equal(plan.solve([1., 0.]), [1., 0.])
