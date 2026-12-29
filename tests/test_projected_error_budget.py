"""A computed observation row needs its own residual in the error budget."""

import numpy as np

from gabes import core


def test_approximate_dual_underestimates_a_weak_column_of_a_nonnormal_solve():
    # Powers of two keep the counterexample exact in binary64. The analytic
    # inverse is available for this triangular example only.
    gain = 2.**20
    a = np.array([[1., -gain], [0., 1.]])
    inverse = np.array([[1., gain], [0., 1.]])
    c = np.array([[1., 0.]])
    b = np.diag([1., 2.**-48])
    trial = np.diag([1., 0.])
    residual = b - a@trial
    row = core.solve_projected_rows(a, c)
    error = c@(inverse@b - trial)
    np.testing.assert_array_equal(row, c@inverse)
    np.testing.assert_array_equal(error, row@residual)
    assert np.max(abs(residual)) < 1e-12*np.max(abs(b))
    assert error[0, 1] == (c@inverse@b)[0, 1] > 0.

    approximate = row*(1. - 2.**-36)
    naive = abs(approximate)@abs(residual)
    assert naive[0, 1] < error[0, 1]
    defect = c - approximate@a
    corrected = naive + abs(defect)@abs(inverse)@abs(residual)
    np.testing.assert_array_equal(corrected, abs(error))
