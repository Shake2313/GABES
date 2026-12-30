"""Finite velocity and Floquet controls for the rank-block solve."""

from unittest.mock import patch

import numpy as np
import pytest
from scipy.linalg import block_diag, hessenberg, null_space

from gabes import constants, core, doppler, dressed_cell_absorption
from test_dressed_cell_absorption import _local_settings, _rates


@pytest.mark.parametrize("damping", [0.8, 0.03])
def test_velocity_polynomials_recover_every_node_and_two_distinct_moments(damping):
    # Dimensionless affine pencil on the actual discrete Maxwell measure.
    velocity, w = doppler.maxwell_legendre_grid(394.15, order=24)
    x = velocity / constants.thermal_speed(394.15, constants.MASS_85RB)
    a = np.array([[damping - .36j, .21j], [.21j, damping + .1j]])
    b = 1j * np.diag([1., -.6])
    direct = np.linalg.solve(a + x[:, None, None]*b, np.broadcast_to(np.eye(2), (len(x), 2, 2)))
    mean = np.einsum("v,vij->ij", w, direct)

    # Fix the constant polynomial, then tridiagonalize multiplication by x.
    q = np.sqrt(w / w.sum())
    u = np.column_stack((q, null_space(q[None])))
    h, rotation = hessenberg(u.T @ (x[:, None]*u), calc_q=True)
    basis = u @ rotation
    np.testing.assert_allclose(basis.T @ basis, np.eye(len(x)), rtol=0., atol=1e-14)
    np.testing.assert_allclose(basis[:, 0], q, rtol=1e-14)
    np.testing.assert_allclose(x[:, None]*basis, basis @ np.triu(np.tril(h, 1), -1),
                               rtol=1e-13, atol=1e-14)

    def solve(n):
        diag = a + h.diagonal()[:n, None, None]*b
        lower, upper, rhs = (np.zeros_like(diag) for _ in range(3))
        lower[1:] = h.diagonal(-1)[:n-1, None, None]*b
        upper[:-1] = h.diagonal(1)[:n-1, None, None]*b
        rhs[0] = np.eye(2)
        return core._solve_block_tridiagonal(diag[None], lower[None], upper[None], rhs[None])[0]

    coeff = solve(len(x))
    recovered = np.einsum("vk,kij->vij", basis, coeff) / q[:, None, None]
    np.testing.assert_allclose(recovered, direct, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(w.sum()*coeff[0], mean, rtol=1e-12, atol=1e-14)
    local_square = w @ abs(direct[:, 0, 0])**2
    assert w.sum()*np.linalg.norm(coeff[:, 0, 0])**2 == pytest.approx(local_square, rel=1e-12)
    assert local_square > abs(mean[0, 0])**2
    # Cutting the chain drops its feedback even for the constant readout.
    assert np.max(abs(w.sum()*solve(12)[0] - mean)) > 1e-3*np.max(abs(mean))


@pytest.mark.parametrize("delta_mhz,velocity", [(0., 200.), (23.7, 0.)])
def test_connected_floquet_blocks_and_rates_match_full_solve(delta_mhz, velocity):
    local = dressed_cell_absorption._block_tridiagonal_action
    arms = []

    def compare(diag, lower, upper, rhs):
        # Open chain h = -3,...,3. Absorption, emission and commutator columns.
        n = len(diag)
        matrix = (block_diag(*diag) + np.kron(np.eye(n, k=-1), lower)
                  + np.kron(np.eye(n, k=1), upper))
        dense = np.linalg.solve(matrix, rhs.reshape(len(matrix), -1)).reshape(rhs.shape)
        with patch.object(core, "_solve_block_tridiagonal",
                          wraps=core._solve_block_tridiagonal) as shared:
            solution = local(diag, lower, upper, rhs)
            shared.assert_called_once()
        error = np.linalg.norm(solution - dense, axis=(0, 1))
        assert np.all(error < 1e-9*np.linalg.norm(dense, axis=(0, 1)))
        arms.append(solution.shape)
        return dense

    def rates():
        result = dressed_cell_absorption.local_dressed_absorption(
            **_local_settings(delta_mhz, velocity), method="connected-qrt")
        assert result["atomic_diagnostics"]["passed"]
        return _rates(result)

    with core.blas_single_thread():
        production = rates()
        with patch.object(dressed_cell_absorption, "_block_tridiagonal_action", compare):
            np.testing.assert_allclose(production, rates(), rtol=1e-9, atol=1e-8)
    assert arms == [(7, 15, 3)]*2


def test_invertible_full_system_can_require_a_pivot_between_sectors():
    diag = np.zeros((1, 2, 1, 1))
    neighbour = np.ones_like(diag)
    rhs = np.array([1., 2.]).reshape(diag.shape)
    np.testing.assert_array_equal(np.linalg.solve([[0., 1.], [1., 0.]], rhs.ravel()), [2., 1.])
    with pytest.raises(np.linalg.LinAlgError):
        core._solve_block_tridiagonal(diag, neighbour, neighbour, rhs)
