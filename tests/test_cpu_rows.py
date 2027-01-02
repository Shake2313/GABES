"""Threads for independent rows, and the BLAS guard that they run under."""
import sys
import threading

import numpy as np
import pytest

from gabes import _cpu, core, kernels, magneto_multilevel, preview


@pytest.fixture
def four_threads(monkeypatch):
    _cpu._pool.cache_clear()
    monkeypatch.setattr(_cpu, "threads", lambda: 4)
    yield
    _cpu._pool().shutdown()
    _cpu._pool.cache_clear()


def test_worker_count_obeys_the_container_and_the_thread_setting(monkeypatch):
    monkeypatch.setattr(_cpu.os, "cpu_count", lambda: 64)
    monkeypatch.setattr(_cpu.os, "sched_getaffinity", lambda pid: set(range(64)), raising=False)
    monkeypatch.delenv("NUMBA_NUM_THREADS", raising=False)
    assert _cpu.worker_count(quota=lambda: None) == 64
    assert _cpu.worker_count(quota=lambda: 2) == 2
    for value, expected in (("3", 3), ("0", 64), ("many", 64), ("", 64)):
        monkeypatch.setenv("NUMBA_NUM_THREADS", value)
        assert _cpu.worker_count(quota=lambda: None) == expected


def test_rows_keep_order_context_and_errors(four_threads):
    barrier = threading.Barrier(4, timeout=30)

    def row(x):
        barrier.wait()
        return x, kernels.numpy_only_active(), threading.get_ident()

    with kernels.numpy_only():
        rows = _cpu.map_rows(row, range(8))
    assert [x for x, *_ in rows] == list(range(8))
    assert all(active for _, active, _ in rows) and len({thread for *_, thread in rows}) == 4

    def fail(x):
        if x >= 3:
            raise ValueError(x)
    with pytest.raises(ValueError, match="3"):
        _cpu.map_rows(fail, range(8))


def test_magneto_rows_are_the_same_on_one_and_four_threads(four_threads, monkeypatch):
    settings = dict(b_ut=np.linspace(-20., 20., 9), b_x_ut=1., magnetic_derivative=True)
    threaded = magneto_multilevel.multilevel_response([-100., 40.], **settings)
    monkeypatch.setattr(_cpu, "threads", lambda: 1)
    serial = magneto_multilevel.multilevel_response([-100., 40.], **settings)
    for key, value in serial.items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(threaded[key], value, err_msg=key)
    assert threaded["diagnostics"] == serial["diagnostics"]


def test_a_superseded_request_stops_the_threaded_rows(four_threads):
    token = threading.Event()
    calls = []

    def row(x):
        calls.append(x)
        token.set()
        preview.checkpoint()

    with pytest.raises(preview.CancelledError), preview.cancellable(token):
        _cpu.map_rows(row, range(50))


@pytest.mark.skipif(core._ThreadpoolController is None, reason="threadpoolctl is missing")
def test_blas_guard_searches_again_after_an_import(monkeypatch):
    searches = []
    original = core._ThreadpoolController
    monkeypatch.setattr(core, "_ThreadpoolController", lambda: searches.append(1) or original())
    core._blas_libraries.cache_clear()
    for _ in range(3):
        with core.blas_single_thread():
            assert {x["num_threads"] for x in original().select(user_api="blas").info()} <= {1}
    assert len(searches) == 1
    monkeypatch.setitem(sys.modules, "gabes_test_new_module", sys)
    with core.blas_single_thread():
        pass
    assert len(searches) == 2
