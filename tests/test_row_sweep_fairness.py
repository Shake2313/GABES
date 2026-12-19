"""Sessions share the one spectrum worker row by row (DAG R19b)."""
import threading
import time

from gabes_ui import spectral_sweep
from gabes_ui.spectral_sweep import RowSweep


def _wait(runner, status, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        snap = runner.snapshot()
        if snap and snap["status"] == status:
            return snap
        time.sleep(0.005)
    raise AssertionError(f"runner did not reach {status}: {runner.snapshot()}")


def test_one_worker_and_round_robin_between_sessions():
    assert spectral_sweep._EXECUTOR._max_workers == 1
    order, gate = [], threading.Event()
    a, b = RowSweep(), RowSweep()

    def resolver(name):
        def solve(value):
            if (name, value) == ("A", 1):
                gate.wait(5)
            order.append(f"{name}{value}")
            return {"value": value}
        return solve

    a.start("fa", [1, 2, 3], resolver("A"))
    time.sleep(0.05)                       # A1 holds the worker
    b.start("fb", [1, 2], resolver("B"))
    gate.set()
    _wait(a, "complete"), _wait(b, "complete")
    assert order == ["A1", "B1", "A2", "B2", "A3"]


def test_cancel_and_stale_jobs_do_not_publish():
    order, gate = [], threading.Event()
    runner = RowSweep()

    def slow(value):
        gate.wait(5)
        order.append(value)
        return {"value": value}

    runner.start("old", [1, 2], slow)
    time.sleep(0.05)
    runner.start("new", [7], lambda value: order.append(value) or {"value": value})
    gate.set()
    snap = _wait(runner, "complete")
    assert snap["requested_values"] == [7] and [v for v, _ in snap["rows"]] == [7]
    assert 2 not in order                  # the stale job stopped after its in-flight row
    runner.start("c", [1, 2, 3], lambda value: time.sleep(0.02) or {"value": value})
    runner.cancel()
    assert runner.snapshot()["status"] == "cancelled"


def test_cache_stays_with_its_runner():
    a, b = RowSweep(), RowSweep()
    a.start("f", [1], lambda value: {"value": value})
    _wait(a, "complete")
    calls = []
    b.start("f", [1], lambda value: calls.append(value) or {"value": value})
    _wait(b, "complete")
    assert calls == [1]                    # b does not read a's cache
    a.start("f", [1], lambda value: calls.append(("again", value)) or {"value": value})
    assert a.snapshot()["status"] == "complete" and a.snapshot()["cached"] == 1
