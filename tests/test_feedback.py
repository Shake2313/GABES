"""Dense feedback, projected readout and a change to the slab response."""
import numpy as np
import pytest
from scipy.linalg import block_diag

from gabes.feedback import ProjectedFeedback, feedback_matrix
from gabes.fwm_spatial_noise import solve_slabs


def _complex(rng, rows, cols):
    return rng.normal(size=(rows, cols)) + 1j*rng.normal(size=(rows, cols))


def test_projected_rows_and_solutions_keep_the_original_background():
    rng = np.random.default_rng(782)
    first, second = _complex(rng, 5, 5), _complex(rng, 5, 5)
    rhs = _complex(rng, 5, 2)*[1., 1e-14]
    rows = _complex(rng, 2, 5)
    matrix = np.eye(5) - first @ second
    np.testing.assert_array_equal(feedback_matrix(first, second), matrix)
    system = ProjectedFeedback(first, second)
    first[:] = second[:] = 0.
    np.testing.assert_allclose(system.solve(rhs), np.linalg.solve(matrix, rhs), rtol=1e-12)
    projected = rows @ np.linalg.solve(matrix, np.eye(5))
    np.testing.assert_allclose(system.project(rows), projected, rtol=1e-12)


def test_rectangular_maps_keep_direct_solves_when_only_the_factors_are_retained():
    rng = np.random.default_rng(12)
    first, second = _complex(rng, 6, 3), _complex(rng, 3, 6)
    matrix = np.eye(6) - first @ second
    rhs = _complex(rng, 6, 2)
    system = ProjectedFeedback(first, second, keep_system=False)
    np.testing.assert_allclose(system.solve(rhs), np.linalg.solve(matrix, rhs), rtol=1e-12)
    np.testing.assert_allclose(system.project(second) @ matrix, second, rtol=1e-12)
    with pytest.raises(ValueError, match="keep_system"):
        system.solve_updated(rhs, first, second, rtol=1e-12)


def test_cancellation_in_only_the_weak_column_requires_direct_replay():
    # The Woodbury denominator 1 + 2**54 rounds to 2**54. Subtraction loses
    # the second solution completely, yet the combined residual looks small.
    system = ProjectedFeedback(np.zeros((2, 2)), np.eye(2))
    rhs = np.diag([1., 2.**-65])
    column = np.array([[0.], [1.]])
    value = system.solve_updated(rhs, column, 2.**54*column.T, rtol=1e-12)
    np.testing.assert_array_equal(value, np.diag([1., 2.**-119]))
    with pytest.raises(np.linalg.LinAlgError):
        system.solve_updated(rhs, column, -column.T, rtol=1e-12)


def test_integer_factors_promoted_before_assembly_and_full_replay():
    column = np.array([[2**32]], dtype=np.int64)
    np.testing.assert_array_equal(
        feedback_matrix(column, column), [[1. - float(2**64)]])
    # Woodbury loses the entire solution to cancellation. Reassembly of
    # I + U V must also promote before multiplying the two integer maps.
    system = ProjectedFeedback(np.zeros((1, 1)), np.eye(1))
    value = system.solve_updated([1.], column, column, rtol=1e-12)
    np.testing.assert_array_equal(value, [2.**-64])


def test_incompatible_feedback_dimensions():
    with pytest.raises(ValueError):
        feedback_matrix(np.ones((2, 3)), np.ones((3, 4)))
    system = ProjectedFeedback(np.zeros((2, 2)), np.eye(2))
    with pytest.raises(ValueError):
        system.solve(np.ones((3, 1)))
    with pytest.raises(ValueError):
        system.project(np.ones((1, 3)))
    with pytest.raises(ValueError):
        system.solve_updated(np.eye(2), np.ones((2, 1)), np.ones((2, 2)), rtol=1e-12)


def test_changed_slab_drive_updates_both_incident_columns_and_output_projection():
    rng = np.random.default_rng(985)
    slabs, channels = 3, 4
    size = slabs*channels
    eye = np.eye(channels)
    free = np.zeros((slabs, channels, channels), complex)
    frames = [eye]
    for step in free:
        # Mix modes within each arm, preserving the signed photon flux.
        for arm in (0, 1):
            step[arm::2, arm::2] = np.linalg.qr(_complex(rng, 2, 2))[0]
        frames.append(step @ frames[-1])
    frame = block_diag(*frames[:-1])
    entry = np.vstack([eye]*slabs)
    mean = np.kron(np.tril(np.ones((slabs, slabs))) - .5*np.eye(slabs), eye)
    exit_rows = frames[-1] @ entry.T

    # Unit coupling. The Nambu signs act on the emitting rows of the response.
    signs = np.tile([1., -1.], size//2)[:, None]
    drive = -.03*signs*_complex(rng, size, size)
    left, right = -.01*signs*_complex(rng, size, 2), _complex(rng, 2, size)
    q = frame.conj().T @ drive @ frame
    system = ProjectedFeedback(q, mean)
    base = solve_slabs(drive, slabs, free=free)
    green = system.project(exit_rows) @ frame.conj().T
    np.testing.assert_allclose(green, base.green, rtol=1e-12, atol=1e-14)

    # A change in Q affects both I - Q B and Q E. Compare against reassembly.
    incident = _complex(rng, channels, 2)*[1., 1e-13]
    a, b = frame.conj().T @ left, right @ frame
    rhs = (q + a @ b) @ entry @ incident
    increments = system.solve_updated(rhs, -a, b @ mean, rtol=1e-12)
    output = frames[-1] @ incident + exit_rows @ increments
    changed = solve_slabs(drive + left @ right, slabs, free=free)
    np.testing.assert_allclose(output, changed.transfer @ incident, rtol=1e-12)
