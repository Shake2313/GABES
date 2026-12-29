"""Right-projected solves and selected two-phase atomic noise spectra."""
import numpy as np
import pytest

from gabes import core
from gabes.quantum.contracts import GeneratorFrequencyAxis
from gabes.quantum.reservoirs import CollapseChannel, ExplicitReservoirs
from gabes.quantum.spatial import lattice_matrix, rectangle, torus_atomic_noise


@pytest.mark.parametrize("count", [1, 2])
def test_complex_nonnormal_projected_rows(count):
    matrix = np.array([[1. + .5j, 3.j, -2.],
                       [0., -.4j, .2 - 1.j],
                       [0., 0., 2. + .7j]])
    rows = np.array([[2.j, .5, -.1j], [.3, 1. + .4j, -2.]])[:count]
    expected = np.linalg.solve(matrix.T, rows.T).T
    actual = core.solve_projected_rows(matrix, rows)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_allclose(actual @ matrix, rows, rtol=1e-12)


def test_projected_rows_preserve_singular_error():
    with pytest.raises(np.linalg.LinAlgError):
        core.solve_projected_rows(np.diag([1., 0.]), np.array([[1., 0.]]))


@pytest.mark.parametrize("matrix_shape, rows_shape", [
    ((2, 2, 2), (1, 2)),
    ((2, 3), (1, 2)),
    ((2, 2), (2,)),
    ((2, 2), (1, 3)),
])
def test_projected_rows_reject_invalid_shapes(matrix_shape, rows_shape):
    with pytest.raises(ValueError):
        core.solve_projected_rows(np.ones(matrix_shape), np.ones(rows_shape))


def test_two_output_error_bounds_survive_amplification_and_cancellation():
    # A weakly damped channel makes a small residual a poor error scale.
    a = np.diag(np.array([1., 2.**-32], complex))
    rows = np.array([[1., 1j], [1., -1j]])
    rhs = np.array([[1., .5j], [1j, .5]]) * [1., 2.**-40]
    exact = np.linalg.solve(a, rhs)
    trial = exact.copy()
    trial[1] *= 1. - 2.**-20
    residual = rhs - a @ trial
    y = core.solve_projected_rows(a, rows)
    value_error = rows @ (exact - trial)
    bound = np.abs(y) @ np.abs(residual)
    np.testing.assert_array_equal(value_error, y @ residual)
    assert np.all(np.abs(value_error) <= bound)
    assert np.all(bound > 1.e9 * np.max(np.abs(residual), axis=0))
    # Include the interference term in a power readout for each port.
    field = rows @ trial
    power_error = np.abs(np.abs(rows @ exact)**2 - np.abs(field)**2)
    assert np.all(power_error <= (2*np.abs(field) + bound) * bound)


def _torus_atom():
    lowering = np.array([[0., 1.], [0., 0.]])
    reservoirs = ExplicitReservoirs(2, (
        CollapseChannel("down", lowering, "decay", "two-phase test"),
        CollapseChannel("up", .4 * lowering.T, "pump", "two-phase test"),
    ))
    return torus_atomic_noise(
        [[0., .23j], [-.23j, -.4]], [(1, 0), (0, 1)],
        [.007 * lowering, .009j * lowering.T], reservoirs, [1.2, np.sqrt(2.)],
        mean_orders=(3, 3),
    )


def test_torus_spectrum_matches_full_ordered_covariance():
    axis = GeneratorFrequencyAxis([-.37, 0., .37], "two-phase test")
    selected = [(1, 0), (0, -1), (0, 0)]
    orders = (1, 1)
    with core.blas_single_thread():
        atom = _torus_atom()
        out = atom.spectrum(axis, response_orders=orders, output_labels=selected)
        labels = rectangle(orders)
        drift = lattice_matrix(atom.generator_labels, atom.drift_coefficients, labels)
        size = len(atom.operators)
        drift += np.diag(1j * np.repeat(labels @ atom.frequencies_rad_s, size))
        eye = np.eye(len(drift))
        r = np.array([np.linalg.solve(-1j * w * eye - drift, eye) for w in axis.omega_rad_s])
        blocks = list(map(tuple, labels))
        indices = [blocks.index(q) for q in selected]
        ids = np.arange(len(drift)).reshape(len(labels), size)[indices].ravel()
        for ordering in ("greater", "lesser"):
            expected = []
            for coefficients in atom.diffusion_by_reservoir:
                if ordering == "lesser":
                    coefficients = coefficients.swapaxes(-1, -2)
                diffusion = lattice_matrix(atom.state_labels, coefficients, labels)
                # Select blocks only after forming the full ordered covariance.
                full = r @ diffusion @ r.conj().swapaxes(-1, -2)
                expected.append(full[:, ids][:, :, ids])
            np.testing.assert_allclose(out[ordering + "_by_reservoir"], expected, rtol=1e-12, atol=1e-14)
            np.testing.assert_allclose(out[ordering], np.sum(expected, axis=0), rtol=1e-12, atol=1e-14)
    np.testing.assert_array_equal(out["output_labels"], selected)
    assert out["reservoir_names"] == ("down", "up")
    assert out["audit"]["passed"]
