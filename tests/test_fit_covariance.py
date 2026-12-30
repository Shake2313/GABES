"""One module for the covariance of a weighted fit (gabes.fit_covariance).

Each function returns, bit for bit, what its callers wrote out in place on public
main da33057. The three ways are then compared with each other: they agree within a
tolerance set by the condition number, stated before the comparison, and they do not
round alike, so choosing one for every caller is a user decision.
"""
import numpy as np
import pytest

from gabes import fit_covariance as F
from gabes import vapor_cell

RNG = np.random.default_rng(20261230)
JACOBIANS = [RNG.normal(size=(n, p)) * 10**RNG.uniform(-2, 2, p)
             for n, p in zip(RNG.integers(8, 400, 200), RNG.integers(2, 9, 200))]


def test_each_way_is_the_expression_its_callers_wrote():
    for j in JACOBIANS:
        assert np.array_equal(F.normal_matrix(j), j.T @ j)
        assert np.array_equal(F.normal_covariance(j), np.linalg.inv(j.T @ j))
        p = np.linalg.pinv(j)
        assert np.array_equal(F.pseudo_inverse_covariance(j), p @ p.T)
        assert np.array_equal(vapor_cell._least_squares_covariance(j), p @ p.T)
        y = RNG.normal(size=j.shape[0])
        q, r = np.linalg.qr(j)
        inverse = np.linalg.inv(r)
        fit, variances = F.qr_solution(j, y)
        assert np.array_equal(fit, inverse @ (q.T @ y))
        assert np.array_equal(variances, np.sum(inverse ** 2, axis=1))


def test_the_three_ways_agree_and_do_not_round_alike():
    """Tolerance: 50 cond(J)^2 machine epsilons of sqrt(C_ii C_jj)."""
    exact = 0
    for j in JACOBIANS:
        normal = F.normal_covariance(j)
        scale = np.sqrt(np.outer(np.diag(normal), np.diag(normal)))
        bound = 50 * np.linalg.cond(j) ** 2 * np.finfo(float).eps
        for other in (F.pseudo_inverse_covariance(j), F.qr_solution(j, j[:, 0])[1]):
            if other.ndim == 2:
                assert np.max(np.abs(other - normal) / scale) <= bound
            else:
                assert np.max(np.abs(other - np.diag(normal)) / np.diag(normal)) <= bound
        exact += np.array_equal(normal, F.pseudo_inverse_covariance(j))
    assert exact < len(JACOBIANS) // 2


def test_dependent_columns():
    j = np.column_stack([np.ones(5), np.arange(5.0), 2 * np.arange(5.0)])
    assert np.all(np.isfinite(F.pseudo_inverse_covariance(j)))
    with pytest.raises(np.linalg.LinAlgError):
        F.normal_covariance(np.column_stack([np.ones(5), np.ones(5)]))
