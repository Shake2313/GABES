"""Shared contract for small on-demand sweeps of ordinary scheme conditions."""

import numpy as np
from contextlib import contextmanager
from contextvars import ContextVar


SCHEMA = "gabes-model-comparison-v2"
SPECTRAL_SCHEMA = "gabes-spectral-comparison-v1"

_condition_values = ContextVar("comparison_condition_values", default=None)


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
