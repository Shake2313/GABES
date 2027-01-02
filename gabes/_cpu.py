"""How many threads GABES may use, and one shared pool for independent rows."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from functools import cache
import os
from pathlib import Path


def cgroup_cpu_quota():
    """Return floor(quota / period) from Linux cgroup v2 cpu.max, or None if unavailable."""
    try:
        text = Path("/sys/fs/cgroup/cpu.max").read_text(encoding="ascii").strip()
    except OSError:
        return None
    parts = text.split()
    if len(parts) != 2 or parts[0] == "max":
        return None
    try:
        quota, period = int(parts[0]), int(parts[1])
    except ValueError:
        return None
    if quota <= 0 or period <= 0:
        return None
    return max(1, quota // period)


def _override(name):
    try:
        value = int(os.environ.get(name, "").strip())
    except ValueError:
        return None
    return value if value >= 1 else None


def worker_count(*, quota=cgroup_cpu_quota, variable="NUMBA_NUM_THREADS"):
    """Processors of this process, within its container and the limit set in ``variable``."""
    limits = [max(1, int(os.cpu_count() or 1))]
    if hasattr(os, "sched_getaffinity"):
        try:
            limits.append(max(1, len(os.sched_getaffinity(0))))
        except OSError:
            pass
    return min(limits + [limit for limit in (quota(), _override(variable)) if limit is not None])


threads = cache(worker_count)


@cache
def _pool():
    return ThreadPoolExecutor(max_workers=threads(), thread_name_prefix="gabes-rows")


def map_rows(row, items):
    """``[row(x) for x in items]`` on the shared pool, in order; the first error is raised.

    For rows that spend their time in NumPy. Each row sees the caller's context, so
    cancellation and ``numpy_only`` still work. A row must not call this function.
    """
    items = list(items)
    if threads() == 1 or len(items) < 2:
        return [row(x) for x in items]
    futures = [_pool().submit(copy_context().run, row, x) for x in items]
    try:
        return [future.result() for future in futures]
    finally:
        for future in futures:
            future.cancel()
