"""Independent checks on structural support and each retained coordinate set."""

import numpy as np
import pytest
from scipy import sparse

from gabes import core, field_history, pole_doppler, psr_spectrum
from gabes._structural_components import structural_components
from gabes.psr_full_obe import solve_psr_pump
from gabes.psr_thermal_poles import ThermalPoleResponse


def _closure(seeds, *terms):
    """Flood each seed set along both matrix axes without constructing a graph."""
    active = np.zeros(len(terms[0]), bool)
    active[seeds] = True
    while True:
        old = active.copy()
        for term in terms:
            active |= np.any(term[old] != 0, axis=0)
            active |= np.any(term[:, old] != 0, axis=1)
        if np.array_equal(old, active):
            return np.flatnonzero(active)


@pytest.mark.parametrize("storage", [np.asarray, sparse.csc_matrix, sparse.csr_matrix])
def test_support_survives_cancellation_zero_drive_and_tiny_one_way_edges(storage):
    base = np.zeros((7, 7), complex)
    base[5, 0], base[4, 1] = 1j, np.nextafter(0., 1.)
    drive = np.zeros_like(base)
    drive[5, 0], drive[5, 3] = -1j, 2
    count, labels = structural_components(storage(base), storage(drive))
    assert count == 4
    for i in range(len(base)):
        np.testing.assert_array_equal(np.flatnonzero(labels == labels[i]), _closure(i, base, drive))
    # Either sampled parameter alone would wrongly split a valid component.
    assert _closure(0, base).tolist() == [0, 5]
    assert _closure(0, base + drive).tolist() == [0]
    counts, columns = pole_doppler._connected_blocks(base, drive)
    np.testing.assert_array_equal(counts, [3, 2, 1, 1])
    np.testing.assert_array_equal(columns, [[0, 3, 5], [1, 4, 0], [2, 0, 0], [6, 0, 0]])


def test_sparse_storage_zeros_are_not_edges_and_connected_blocks_need_no_packing():
    term = sparse.csc_matrix(([0., 1.], ([0, 1], [1, 2])), shape=(3, 3))
    count, labels = structural_components(term)
    assert count == 2 and labels[0] != labels[1] == labels[2]
    assert term.nnz == 2
    for n in (0, 1, 8):
        assert pole_doppler._connected_blocks(np.triu(np.ones((n, n)))) is None
    with pytest.raises(ValueError, match="square"):
        structural_components(np.zeros((2, 3)))
    with pytest.raises(ValueError, match="same shape"):
        structural_components(np.eye(3), np.eye(1))


def test_field_history_keeps_exactly_the_driven_initial_components(monkeypatch):
    # Bypass the cache so the full-space control cannot escape this test.
    args = ("Rb87", "D1", -107., (35., 0., 0.), (1., 0.), 0., "E")
    build = field_history._operators.__wrapped__
    reduced = build(*args)
    monkeypatch.setattr(field_history, "structural_components",
                        lambda a, b: (1, np.zeros(a.shape[0], dtype=int)))
    full = build(*args)
    indices = _closure(full.initial != 0, full.base.toarray(), full.driver.toarray())
    assert len(indices) == len(reduced.initial) < len(full.initial)
    for key in ("initial", "trace", "excited_population"):
        np.testing.assert_array_equal(getattr(reduced, key), getattr(full, key)[indices])
    for key in ("base", "driver"):
        expected = getattr(full, key)[indices, :][:, indices]
        np.testing.assert_array_equal(getattr(reduced, key).toarray(), expected.toarray())
    for rabi in (0., .25*full.gamma):
        def step(ops):
            a = sparse.eye(len(ops.initial), format="csc") - (ops.base + rabi*ops.driver)/ops.gamma
            return sparse.linalg.spsolve(a, ops.initial)

        lifted = np.zeros_like(full.initial)
        lifted[indices] = step(reduced)
        np.testing.assert_allclose(lifted, step(full), rtol=1e-12, atol=1e-15)
        assert abs(full.trace @ lifted - 1) < 1e-12


def test_psr_trace_row_and_transposed_port_blocks_reconstruct_full_solves():
    with core.blas_single_thread():
        pump = solve_psr_pump(400., intensity_mw_cm2=12.5, temp_c=70.,
                              ground_relaxation_hz=1e5, density_m3=1e16)
        response = ThermalPoleResponse(pump, [-4e5, 4e5])
        generator = pump["generator_s_inverse"]
        trace = core.population_trace(response.n)
        matrix = generator.copy()
        matrix[0] = np.max(abs(generator))*trace
        rhs = np.zeros(len(matrix), complex)
        rhs[0] = matrix[0, 0]
        np.testing.assert_array_equal(response.pump_indices, _closure(0, matrix))
        state = np.zeros_like(rhs)
        state[response.pump_indices] = response.steady._direct(0.)[:, 0]
        np.testing.assert_allclose(state, np.linalg.solve(matrix, rhs), rtol=2e-11, atol=1e-13)

        drift = generator[1:, 1:] - generator[1:, :1]*trace[None, 1:]
        readout = psr_spectrum._field_readout(psr_spectrum._atomic_coordinates()[1])[:, 1:]
        omega = response.axis.omega_rad_s[0]
        expected = np.linalg.solve((-1j*omega*np.eye(len(drift)) - drift).T, readout.T).T
        rows = np.zeros_like(expected)
        covered = np.zeros_like(expected, dtype=bool)
        for packed, ports, block in response.rf_blocks[0]:
            indices = response.row_coordinates.ravel()[packed] - 1
            assert not covered[np.ix_(ports, indices)].any()
            covered[np.ix_(ports, indices)] = True
            rows[np.ix_(ports, indices)] = block._direct(0.).T
        for port, row in enumerate(readout):
            np.testing.assert_array_equal(np.flatnonzero(covered[port]), _closure(row != 0, drift))
        np.testing.assert_allclose(rows, expected, rtol=2e-11, atol=1e-12*np.max(abs(expected)))


def test_partition_key_covers_exact_union_shape_and_sentinel():
    cache = pole_doppler._small_partition
    partition = pole_doppler._connected_blocks
    cache.cache_clear()
    try:
        # Both zero masks pack to the same byte. Only one is connected.
        assert partition(np.zeros((1, 1))) is None
        counts, columns = partition(np.zeros((2, 2)))
        np.testing.assert_array_equal(counts, [1, 1])
        np.testing.assert_array_equal(columns, [[0], [1]])
        edge = np.array([[0., np.nextafter(0., 1.)], [0., 0.]])
        assert partition(np.zeros_like(edge), edge) is None
        assert partition(-edge, edge) is None
        info = cache.cache_info()
        assert (info.hits, info.misses) == (1, 3)
        counts, columns = partition(sparse.eye(2, format="csr"))
        np.testing.assert_array_equal(counts, [1, 1])
        np.testing.assert_array_equal(columns, [[0], [1]])
        partition(np.eye(129))
        assert cache.cache_info() == info
    finally:
        cache.cache_clear()


def test_concurrent_partitions_keep_writable_arrays_private():
    from concurrent.futures import ThreadPoolExecutor

    base = np.eye(4)
    base[3, 0] = 1
    edge = np.zeros_like(base)
    edge[1, 2] = 1

    def check(i):
        drive = edge if i % 2 else 0*edge
        counts, columns = pole_doppler._connected_blocks(base, drive)
        np.testing.assert_array_equal(counts, [2, 2] if i % 2 else [2, 1, 1])
        np.testing.assert_array_equal(columns, [[0, 3], [1, 2]] if i % 2
                                      else [[0, 3], [1, 0], [2, 0]])
        counts.fill(-1)
        columns.fill(-1)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(check, range(24)))
    check(0)
    check(1)
