"""A finite but faulty Schur correction must fall back to the direct solve."""

import numpy as np
import pytest

from gabes.quantum import periodic


@pytest.mark.parametrize("projected", [False, True])
def test_correction_residual_replays_direct_solve(monkeypatch, projected):
    rotation = np.array([[1., 1j], [1j, 1.]])/np.sqrt(2.)
    drift = rotation @ np.array([[-.003+.27j, .4], [0., -1.2+.1j]]) @ rotation.conj().T
    projection = np.array([[2.+.4j, .5]]) if projected else None
    triangular = periodic.solve_triangular
    calls = []

    def faulty_correction(*args, **kwargs):
        calls.append(True)
        result = triangular(*args, **kwargs)
        if len(calls) == 2:
            return np.full_like(result, .01)
        return result

    monkeypatch.setattr(periodic, "solve_triangular", faulty_correction)
    solver = periodic._FloquetResolvent(drift, use_schur=True)
    actual, = solver.sweep([-.27], projection=projection)
    assert len(calls) == 2
    matrix = .27j*np.eye(2) - drift
    expected = (np.linalg.solve(matrix.T, projection.T).T if projected
                else np.linalg.solve(matrix, np.eye(2)))
    np.testing.assert_array_equal(actual, expected)
