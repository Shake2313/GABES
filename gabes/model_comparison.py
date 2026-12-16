"""Shared contract for small on-demand sweeps of ordinary scheme conditions."""

import numpy as np
from contextlib import contextmanager
from contextvars import ContextVar


SCHEMA = "gabes-model-comparison-v2"
SPECTRAL_SCHEMA = "gabes-spectral-comparison-v1"

_condition_values = ContextVar("comparison_condition_values", default=None)
_refined_maps = ContextVar("comparison_refined_maps", default=False)


@contextmanager
def comparison_values(key, values):
    """Request explicit conditions from the ordinary comparison adapters.

    Context-local so an incremental sweep cannot change another browser's or
    the main thread's comparison. Atomic solves and readouts stay in schemes.
    """
    token = _condition_values.set((key, tuple(values)))
    try:
        yield
    finally:
        _condition_values.reset(token)


@contextmanager
def refined_maps():
    """Let ordinary adapters append supplementary map rows (``map_series``).

    Only the app's cached default comparison enters this context. Explicit
    ``comparison_values`` (a manual sweep or a single resolved row) always
    wins: no map rows are added while explicit samples are requested.
    """
    token = _refined_maps.set(True)
    try:
        yield
    finally:
        _refined_maps.reset(token)


def maps_refined():
    """True inside ``refined_maps()`` unless explicit conditions apply."""
    return _refined_maps.get() and _condition_values.get() is None


def _real(value):
    return (isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_))
            and np.isfinite(value))


def map_axis(values, name):
    """Validate physical coordinates at the direct map adapter boundary."""
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size < 2 or not np.isfinite(array).all() or not np.all(np.diff(array) > 0):
        raise ValueError(f"Map {name} must be a finite ascending 1-D array with at least two values.")
    return array


def _interval_contrast(left, right, window, positions):
    """Mean |ΔT| between neighbouring rows on the overlap of their own grids.

    Each row is read at its nearest native sample; nothing is interpolated or
    stored. Returns None when the rows share no finite overlap.
    """
    (xa, ya), (xb, yb) = left, right
    low, high = max(xa[0], xb[0]), min(xa[-1], xb[-1])
    if window is not None:
        low, high = max(low, window[0]), min(high, window[1])
    if not high > low:
        return None
    grid = np.linspace(low, high, positions)
    def nearest(x, y):
        index = np.clip(np.searchsorted(x, grid), 1, len(x)-1)
        index -= (grid - x[index-1]) < (x[index] - grid)
        return y[index]
    delta = np.abs(nearest(xb, yb) - nearest(xa, ya))
    finite = np.isfinite(delta)
    return float(np.mean(delta[finite])) if finite.any() else None


def refinement_values(rows, count, *, window=None, positions=499):
    """Choose ``count`` supplementary conditions between existing rows.

    rows: iterable of (value, x, y) with y None for an unavailable row. Each
    interval between neighbouring available rows is scored by its width times
    the mean |ΔT| on the overlap of both native grids; an interval already
    split n ways scores /n(n+1), and the best one is split once more. Gaps
    (no overlap or no finite samples), unavailable rows and non-numeric
    (discrete) values are skipped. Existing values are never returned.
    """
    usable = {}
    for value, x, y in rows:
        if not _real(value):
            continue
        # Retain an unavailable coordinate as a boundary. Dropping it would
        # let its two neighbours propose the same coordinate as a new solve.
        usable[float(value)] = None
        if y is None:
            continue
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if (x.ndim != 1 or x.shape != y.shape or len(x) < 2
                or not np.isfinite(x).all() or not np.all(np.diff(x) > 0)):
            continue
        usable[float(value)] = (x, y)
    values = sorted(usable)
    intervals, weights = [], []
    for a, b in zip(values, values[1:]):
        if usable[a] is None or usable[b] is None:
            continue
        score = _interval_contrast(usable[a], usable[b], window, positions)
        if score is not None and score > 0:
            intervals.append((a, b))
            weights.append((b - a) * score)
    if not intervals or count <= 0:
        return []
    weights, splits = np.asarray(weights), np.ones(len(weights), dtype=int)
    for _ in range(int(count)):
        splits[np.argmax(weights / splits / (splits + 1))] += 1
    existing = set(values)
    return sorted({float(v) for (a, b), n in zip(intervals, splits) if n > 1
                   for v in np.linspace(a, b, n + 1)[1:-1]} - existing)


def supplementary_values(series, count, *, observable="transmission", window=None):
    """Sampler input from finished comparison rows (native x and observable)."""
    def row(r):
        y = r.get("observables", {}).get(observable)
        x = r.get("observable_x", {}).get(observable, r.get("x"))
        if r.get("unavailable_observables", {}).get(observable):
            y = None
        return r.get("parameter", {}).get("value"), x, y
    return refinement_values([row(r) for r in series], count, window=window)


def condition_samples(key, default):
    """Return explicit samples for this axis when the caller supplies them."""
    requested = _condition_values.get()
    return requested[1] if requested is not None and requested[0] == key else default


def condition_views(scheme, params, key, values, *, resolve_raw,
                    current_raw=None, current_view=None, required_values=()):
    """Yield each distinct condition in order, reusing the committed solution.

    resolve_raw accepts full parameters; the caller's existing compute cache
    selects recompute keys. A view is only reused at the exact current value.
    Required values such as a difference baseline precede the requested
    samples. No Matplotlib figures are constructed for the other conditions.
    """
    for value in dict.fromkeys((*required_values, *condition_samples(key, values))):
        condition = {**params, key: value}
        if value == params[key] and current_raw is not None:
            raw, view = current_raw, current_view
        else:
            raw, view = resolve_raw(condition), None
        if view is None:
            view = scheme.headless_observables(raw, condition)
        yield condition, raw, view


def numeric_series_id(prefix, value):
    """Round-trip a numeric condition independently of its display precision."""
    return f"{prefix}-{repr(float(value)).removesuffix('.0')}"


def index_series(series):
    """A repeated key would select different curves on screen and in exports."""
    by_id = {row["id"]: row for row in series}
    if len(by_id) != len(series):
        raise ValueError("Comparison series IDs must be unique within each plot group.")
    return by_id


def sample_values(values):
    """Null denotes an unavailable observation, including a gap in a difference."""
    array = np.asarray(values, dtype=float)
    if np.isfinite(array).all():
        return array.tolist()
    return [float(v) if np.isfinite(v) else None for v in array]


def same_grid(expected, sample_x):
    """Do not silently interpolate a baseline onto a different numerical grid."""
    if not np.array_equal(expected, sample_x):
        raise ValueError("Model comparison requires the same sampled axis for every condition.")
