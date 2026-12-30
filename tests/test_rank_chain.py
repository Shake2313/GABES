"""Dense oracles and refusal cases for the descending rank-chain solve."""

import numpy as np
import pytest

from gabes.core import solve_rank_chain


@pytest.mark.parametrize("ranks", [[0, 0, 1, 2, 2, 2, 3, 3], [0, 0, 0]])
def test_high_rank_sources_reach_low_rank_readout_and_restore_all_coordinates(ranks):
    rng = np.random.default_rng(37)
    labels = np.asarray(ranks)
    n = len(labels)

    def sample(*shape):
        return rng.standard_normal(shape) + 1j*rng.standard_normal(shape)

    a = sample(2, n, n)
    a[:, abs(labels[:, None] - labels) > 1] = 0.
    a += 4*n*np.eye(n)
    rhs = sample(2, n, 3)
    rhs[:, labels != labels[-1]] = 0.
    readout = sample(2, n)
    readout[:, labels != 0] = 0.

    # Scale the equations, keeping the independent dense oracle well conditioned.
    expected = np.linalg.solve(a, rhs)
    scales = np.geomspace(1e-24, 1e24, n)
    scale = np.stack([scales, scales[::-1]])[..., None]
    restored = solve_rank_chain(scale*a, scale*rhs, ranks)
    np.testing.assert_allclose(restored, expected, rtol=1e-12, atol=1e-15)
    signal = readout @ expected
    assert np.all(abs(signal) > 1e-8)
    np.testing.assert_allclose(readout @ restored, signal, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("row,col", [(0, 2), (2, 0)])
def test_remote_coupling_in_one_batch_is_never_dropped(row, col):
    a = np.stack([np.eye(3), np.eye(3)])
    a[1, row, col] = 1e-30
    with pytest.raises(ValueError, match="adjacent"):
        solve_rank_chain(a, np.ones((2, 3, 1)), [0, 1, 2])


@pytest.mark.parametrize("ranks", [
    [0, 1], [0., 1., 2.], [1, 1, 2], [0, 0, 2], np.array([0, 1, 0], dtype=np.uint8),
])
def test_rank_labels_must_be_contiguous_integers_in_order(ranks):
    with pytest.raises(ValueError, match="rank"):
        solve_rank_chain(np.eye(3)[None], np.ones((1, 3, 1)), ranks)


@pytest.mark.parametrize("matrix_shape,rhs_shape", [
    ((2, 2), (1, 2, 1)), ((1, 2, 3), (1, 2, 1)), ((0, 2, 2), (0, 2, 1)),
    ((1, 2, 2), (1, 2)), ((1, 2, 2), (2, 2, 1)), ((1, 2, 2), (1, 2, 0)),
])
def test_requires_nonempty_matching_batches_and_sources(matrix_shape, rhs_shape):
    with pytest.raises(ValueError, match="matrix"):
        solve_rank_chain(np.ones(matrix_shape), np.ones(rhs_shape), [0, 1])


@pytest.mark.parametrize("bad_input", ["matrix", "rhs"])
def test_nonfinite_entries_are_rejected(bad_input):
    a, rhs = np.eye(2)[None], np.ones((1, 2, 1))
    (a if bad_input == "matrix" else rhs)[0, 1, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        solve_rank_chain(a, rhs, [0, 1])


@pytest.mark.parametrize("pivot", [0., 1e-20])
def test_invertible_system_can_have_an_unresolved_highest_rank_pivot(pivot):
    a = np.array([[1., 1.], [1., pivot]])
    rhs = np.array([0., 1.])
    np.testing.assert_allclose(np.linalg.solve(a, rhs), [1., -1.])
    with pytest.raises(np.linalg.LinAlgError, match="pivot"):
        solve_rank_chain(a[None], rhs[None, :, None], [0, 1])


def test_large_exact_source_cannot_hide_cancellation_in_a_second_source():
    # This pivot passes the singular-value check. Recovering the last
    # coordinate by subtracting two numbers near 2**40 loses precision.
    a = np.array([[1., 1.], [1., 2.**-40]])
    rhs = np.array([[2.**40, .2], [2.**40, 1.]])
    exact = solve_rank_chain(a[None], rhs[None, :, :1], [0, 1])
    np.testing.assert_array_equal(exact.ravel(), [2.**40, 0.])
    with pytest.raises(np.linalg.LinAlgError, match="backward"):
        solve_rank_chain(a[None], rhs[None], [0, 1])
