"""Recognize a missing v2 registry only in Streamlit's test runner."""
import json
import sys

from .export import to_json_primitive
from .paths import asset_text


def encode_component_payload(payload):
    """Normalize arbitrary Python/NumPy data to strict UTF-8 JSON bytes.

    Passing UTF-8 bytes to ``st.components.v2.component`` hits Streamlit's
    ``bidi_component_proto.bytes`` fast-path and avoids ``serialize_mixed_data``
    (which otherwise probes dataframe types and imports pandas/pyarrow).
    """
    return json.dumps(
        to_json_primitive(payload),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


def spectrum_component_js(asset_name):
    """Bundle common pointer handling with a Streamlit v2 inline ES module."""
    names = ["spectrum_gestures.js"]
    if asset_name in {"liveplot.js", "spectral_compare.js"}:
        names.append("component_payload.js")
    if asset_name in {"model_compare.js", "spectral_compare.js", "od_measurement_plot.js"}:
        names.append("spectrum_plot.js")
    if asset_name in {"model_compare.js", "od_measurement_plot.js"}:
        names.extend(("od_point_readout.js", "measurement_curve.js"))
    if asset_name == "spectral_compare.js":
        names.append("spectrum_map.js")
    names.append(asset_name)
    return "\n".join(asset_text(f"ui/{name}") for name in names)


def missing_apptest_component(error, component_name):
    frame = error.__traceback__
    while frame is not None and frame.tb_next is not None:
        frame = frame.tb_next
    if frame is None or not isinstance(error, ValueError):
        return False
    local = frame.tb_frame.f_locals
    ctx = local.get("ctx")
    runner = getattr(getattr(ctx, "_enqueue", None), "__self__", None)
    testing = sys.modules.get("streamlit.testing.v1.local_script_runner")
    runner_type = getattr(testing, "LocalScriptRunner", None)
    return (
        frame.tb_frame.f_code.co_name == "_bidi_component"
        and frame.tb_frame.f_globals.get("__name__")
        == "streamlit.components.v2.bidi_component.main"
        and local.get("component_def") is None
        and local.get("component_name") == component_name
        and str(error) == f"Component '{component_name}' is not registered"
        and isinstance(runner_type, type)
        and isinstance(runner, runner_type)
    )


# Per-session component mount failures (DAG R19a). A failed mount in one
# browser session falls back to native widgets in that session only; other
# sessions keep the component. The exception is kept so it can be shown,
# and ``retry_component_mount`` lets the session try again.
_MOUNT_FAILURES_KEY = "_gabes_component_mount_failures"


def _session_state():
    import streamlit as st
    try:
        return st.session_state
    except Exception:                                   # pragma: no cover - no runtime
        return None


def component_mount_failed(component_name, state=None):
    """Whether this session recorded a failed mount of ``component_name``."""
    state = _session_state() if state is None else state
    if state is None:
        return False
    try:
        return component_name in state.get(_MOUNT_FAILURES_KEY, {})
    except Exception:                                   # pragma: no cover - no runtime
        return False


def record_component_mount_failure(component_name, error, *, logger=None, state=None):
    """Record ``error`` for this session only and log it with its traceback."""
    state = _session_state() if state is None else state
    record = dict(error_type=type(error).__name__, error=str(error))
    if state is not None:
        failures = dict(state.get(_MOUNT_FAILURES_KEY, {}))
        record["count"] = failures.get(component_name, {}).get("count", 0) + 1
        failures[component_name] = record
        state[_MOUNT_FAILURES_KEY] = failures
    if logger is not None:
        logger.warning("%s unavailable in this session (%s: %s); using the fallback",
                       component_name, type(error).__name__, error, exc_info=error)
    return record


def component_mount_failure(component_name, state=None):
    """The recorded failure (error type, message, count) or None."""
    state = _session_state() if state is None else state
    if state is None:
        return None
    return state.get(_MOUNT_FAILURES_KEY, {}).get(component_name)


def retry_component_mount(component_name, state=None):
    """Forget this session's failure so the next render mounts again."""
    state = _session_state() if state is None else state
    if state is None:
        return
    failures = dict(state.get(_MOUNT_FAILURES_KEY, {}))
    failures.pop(component_name, None)
    state[_MOUNT_FAILURES_KEY] = failures
