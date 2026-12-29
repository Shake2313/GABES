"""Signed Fourier shifts are independent of phase dimension and operator order."""

import numpy as np
import pytest

from gabes.quantum.periodic import _toeplitz
from gabes.quantum.spatial import lattice_matrix


def test_unsigned_modes_share_the_signed_difference_and_cache_entry():
    labels = [[-1, 0], [1, 0]]
    coeff = np.array([[[3]], [[7]]])
    for dtype in (np.uint8, int):
        modes = np.array([[0, 11], [1, 11]], dtype=dtype)
        with np.errstate(over="raise"):
            actual = lattice_matrix(labels, coeff, modes)
        np.testing.assert_array_equal(actual, [[0, 3], [7, 0]])


def test_one_phase_is_a_slice_of_a_two_phase_lattice():
    modes = np.array([2, -3, -1, 0, 1])
    labels = np.arange(-2, 3)
    coeff = np.arange(20).reshape(5, 2, 2) + 1j*np.arange(20, 40).reshape(5, 2, 2)
    lifted = _toeplitz(coeff, modes)
    # The second coordinate is fixed for every mode. A coefficient in that
    # direction cannot couple two of these modes, even at the central row.
    q = np.column_stack((labels, np.zeros_like(labels)))
    h = np.column_stack((modes, np.full_like(modes, 7)))
    actual = lattice_matrix(np.vstack((q, [0, 1])), np.concatenate((coeff, 9*coeff[:1])), h)
    np.testing.assert_array_equal(actual, lifted)
    expected = np.zeros_like(actual)
    for shift, block in zip(labels, coeff):
        expected += np.kron(modes[:, None] == modes[None, :] + shift, block)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(_toeplitz(coeff*3, modes), 3*expected)


@pytest.mark.parametrize("transposed", [False, True])
def test_two_phase_reordered_sparse_modes_do_not_transpose_the_shifts(transposed):
    labels = np.array([[0, 0], [1, -1], [-2, 1]])
    modes = np.array([[1, 0], [0, 1], [-1, 1], [2, -1]])
    coeff = (np.arange(12) + 3.j).reshape(3, 2, 2)
    if transposed:
        coeff = coeff.swapaxes(1, 2)
    expected = np.zeros((8, 8), complex)
    for q, block in zip(labels, coeff):
        matches = np.all(modes[:, None, :] == modes[None, :, :] + q, axis=-1)
        expected += np.kron(matches, block)
    actual = lattice_matrix(labels, coeff, modes)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(lattice_matrix(labels[::-1], coeff[::-1], modes), expected)
    actual[:] = 0.
    np.testing.assert_array_equal(lattice_matrix(labels, coeff, modes), expected)
