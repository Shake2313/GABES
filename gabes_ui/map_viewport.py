"""Display-only direct maps. The spectral comparison owns the selectable rows."""
from concurrent.futures import ThreadPoolExecutor, wait
import logging
import math
import struct
from threading import Event

import numpy as np

from gabes.core import blas_single_thread
from .spectral_sweep import digest, row_value, selectable_rows

_WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gabes-map")
_LOG = logging.getLogger(__name__)
# Bound work and the per-workspace, single-result cache even for oversized clients.
MAX_WIDTH, MAX_HEIGHT = 1440, 440


def _centers(lo, hi, count, logarithmic=False):
    if logarithmic:
        return np.exp(_centers(math.log(lo), math.log(hi), count))
    return lo + (np.arange(count) + .5) * ((hi - lo) / count)


def _axes(dataset, selection, panel):
    key = selection.get("condition_axis", "parameter")
    axis = next((a for a in dataset.get("condition_axes", ()) if a["key"] == key), {})
    transform = axis.get("transform", {})
    factor, exponent = transform.get("factor", 1.), transform.get("exponent", 1.)
    if not (factor > 0 and exponent > 0):
        return None
    ids = {c["series_id"] for c in panel["curves"]}
    coordinates = []
    ids.update(r["id"] for r in dataset.get("map_series", ())
               if panel["curves"][0]["observable"] in r.get("observables", {}))
    for row in selectable_rows(dataset):
        if row["id"] not in ids:
            continue
        value = row_value(row)
        if type(value) not in (int, float) or not math.isfinite(value) or (transform and value < 0):
            return None
        coordinate = factor * value ** exponent
        supplied = row.get("coordinates", {}).get(key, coordinate)
        if supplied is None or not math.isclose(coordinate, supplied, rel_tol=1e-12, abs_tol=1e-14):
            return None
        coordinates.append(supplied)
    if len(coordinates) < 2 or len(set(coordinates)) != len(coordinates):
        return None
    return min(coordinates), max(coordinates), factor, exponent


def _evaluate(scheme, params, raw, varied, observable, bounds, window, log_x, width, height, stop, all_rows):
    lo, hi, factor, exponent = bounds
    y = _centers(lo, hi, height)
    if factor != 1 or exponent != 1:
        y = (y / factor) ** (1 / exponent)
    options = dict(varied_key=varied, observable=observable, current_raw=raw)
    native = scheme.map_native_x(params, **options)
    if native is None:
        x = _centers(*window, width, log_x)
    else:
        x = np.asarray(native, dtype=float)
        if (x.ndim != 1 or not 2 <= x.size <= MAX_WIDTH or not np.isfinite(x).all()
                or np.any(np.diff(x) <= 0) or (log_x and x[0] <= 0)):
            raise ValueError("Invalid native frequency grid")
    # Stop obsolete solves between batches. Projection of an already solved
    # native frequency grid needs only one pass over its covariance data.
    blocks = np.array_split(y, max(1, height // 12)) if native is None and not all_rows else [y]
    values = np.empty((height, len(x)), dtype="<f8")
    offset = 0
    with blas_single_thread():
        for block in blocks:
            if stop.is_set():
                return None
            rows = np.asarray(scheme.map_plane(params, **options, x=x, y=block))
            if rows.shape != (len(block), len(x)) or rows.dtype.kind != "f":
                raise ValueError("Invalid map plane")
            values[offset:offset+len(block)] = rows
            offset += len(block)
    return dict(nx=len(x), ny=height, nativeX=None if native is None else x.tolist()), values.tobytes()


def cancel_viewport(entry):
    job = entry.pop("viewport", None)
    if job:
        job[2].set()
        job[1].cancel()


def viewport(entry, scheme, params, raw, dataset, selection, size):
    """Measure once in the browser, then poll only until the current plane arrives.

    Queued stale jobs can be cancelled. An already running NumPy call can finish
    but has no access to the session and cannot publish to a newer viewport.
    """
    varied = dataset.get("varied", {}).get("key")
    panel = next((p for p in dataset["panels"] if p["key"] == selection["panel_key"]), None)
    if selection["display_mode"] != "map":
        # Switching to curves is reversible. Retain this workspace's last
        # completed plane but don't keep computing a hidden one.
        job = entry.get("viewport")
        if job and not job[1].done():
            cancel_viewport(entry)
        return None, None
    if (not varied or "sweep" in dataset
            or dataset.get("display", {}).get("inspection_only") or not panel
            or panel.get("sampled_only") or not panel["curves"]):
        cancel_viewport(entry)
        return None, None
    observable = panel["curves"][0]["observable"]
    if observable not in scheme.map_quantities(params, varied):
        cancel_viewport(entry)
        return None, None
    bounds = _axes(dataset, selection, panel)
    if bounds is None:
        cancel_viewport(entry)
        return None, None
    window = tuple(selection["window"])
    axis = selection.get("condition_axis", "parameter")
    spec = dict(panel=panel["key"], axis=axis, window=window, maxWidth=MAX_WIDTH, maxHeight=MAX_HEIGHT)
    if not isinstance(size, dict) or not all(type(size.get(k)) is int and size[k] >= 2 for k in ("width", "height")):
        return dict(spec, state="measure"), None
    width, height = min(size["width"], MAX_WIDTH), min(size["height"], MAX_HEIGHT)
    log_x = dataset["axis"].get("scale") == "log" and window[0] > 0
    token = digest([entry["identity"], varied, observable, bounds, window, log_x, axis, width, height])
    spec.update(token=token, width=width, height=height)
    job = entry.get("viewport")
    if not job or job[0] != token:
        cancel_viewport(entry)
        stop = Event()
        future = _WORKER.submit(_evaluate, scheme, dict(params), raw, varied, observable,
                                bounds, window, log_x, width, height, stop,
                                dataset.get("display", {}).get("map_batch") == "all_rows")
        entry["viewport"] = token, future, stop
    else:
        future = job[1]
    if not future.done() and wait([future], timeout=.015).not_done:
        return dict(spec, state="pending"), None
    try:
        metadata, pixels = future.result()
    except Exception:
        # A display calculation must never take the original comparison down.
        _LOG.exception("Direct map unavailable for %s / %s", varied, observable)
        return dict(spec, state="unavailable"), None
    return dict(spec, state="ready", **metadata), pixels


def frame_payload(payload, pixels):
    """Only completed planes extend the v2 JSON bytes. Preserve float64 and gaps."""
    if pixels is None:
        return payload
    return struct.pack("<4sI", b"GDM1", len(payload)) + payload + pixels
