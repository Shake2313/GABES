"""Opt-in editing mode. A preview can render only a labelled curve."""
from concurrent.futures import CancelledError
from contextlib import contextmanager
from html import escape

import numpy as np
import streamlit as st

from .preview_job import PreviewSession, identity

_SESSION = "_visual_preview_job"


@contextmanager
def precision_request():
    """Cooperate with superseding reruns only when preview mode is engaged."""
    from gabes.preview import cancellable

    session = st.session_state.get(_SESSION)
    if session is None or not session.confirmed:
        yield
        return
    token = session.cancelled
    try:
        with cancellable(token):
            yield
    except CancelledError:
        if not token.is_set():
            raise
        st.stop()


def cancel_preview():
    session = st.session_state.pop(_SESSION, None)
    if session is not None:
        session.cancel()


def curve_svg(curve, height=194):
    """A static scout plot without a point inspector, table or export action."""
    x, y = curve.x, curve.y
    good = np.isfinite(y)
    title = escape(curve.y_label)
    if not good.any():
        return f"<p>{title} · No valid samples</p>"
    xmin, xmax = float(x.min()), float(x.max())
    low, high = float(y[good].min()), float(y[good].max())
    if low == high:
        pad = 0.05 * (abs(low) or 1)
        low, high = low - pad, high + pad
    # Only the path scales horizontally. Keep axis text at a legible size on
    # narrow screens, with space reserved for the labels outside the viewBox.
    width, top, bottom = 600, 30, height - 42
    xx = (x - xmin) * width / (xmax - xmin or 1)
    yy = bottom - (y - low) * (bottom - top) / (high - low)
    parts = []
    for i in np.flatnonzero(good):
        move = not i or not good[i - 1]
        parts.append(f"{'M' if move else 'L'}{xx[i]:.2f},{yy[i]:.2f}")
        if move and (i + 1 == len(good) or not good[i + 1]):
            parts.append("h0.1")
    path = "".join(parts)
    ticks, grid = [], []
    for f, anchor in ((0, "start"), (.5, "middle"), (1, "end")):
        ty = bottom - f * (bottom-top)
        grid.append(f"M0 {ty}H{width}")
        ticks.append(f'<text x="-8" y="{ty+4}" text-anchor="end">{low+f*(high-low):.4g}</text>'
                     f'<text x="{100*f}%" y="{bottom+17}" text-anchor="{anchor}">{xmin+f*(xmax-xmin):.4g}</text>')
    return (f'<div style="padding:0 14px 0 78px"><svg role="img" aria-label="Preview of {title}" '
            f'width="100%" height="{height}" style="display:block;overflow:visible;'
            'font:12px var(--g-font-sans);fill:var(--g-muted)">'
            f'<text x="0" y="16" style="font-size:14px;font-weight:600;fill:var(--g-ink)">{title}</text>'
            f'<svg width="100%" height="{height}" viewBox="0 0 {width} {height}" preserveAspectRatio="none">'
            f'<path d="{"".join(grid)}" stroke="var(--g-muted)" opacity=".25" vector-effect="non-scaling-stroke"/>'
            f'<path d="{path}" fill="none" stroke="var(--g-accent-ink)" stroke-width="2" '
            'stroke-linecap="round" vector-effect="non-scaling-stroke"/></svg>'
            f'{"".join(ticks)}<text x="50%" y="{height-4}" text-anchor="middle">'
            f'{escape(curve.x_label)}</text></svg></div>')


@st.fragment(run_every=0.25)
def _poll(key, generation):
    session = st.session_state.get(_SESSION)
    if session is None or session.key != key or session.confirmed is not None:
        return
    snap = session.runner.snapshot()
    if not snap or snap["generation"] != generation:
        return
    if snap["status"] != "running":
        st.rerun(scope="app")
    st.caption("Preparing preview…")


def render_preview(scheme, params, readout_version, *, available, enabled, extra_controls=None):
    """Return True to stop before all numeric, fit and export consumers."""
    if not enabled or not available or scheme.preview_profile(params) is None:
        cancel_preview()
        if enabled:
            st.caption("Preview unavailable for these settings · running precision.")
        return False

    # Preview replaces comparison and field-history views. Release their
    # workers before queueing a single-condition solve.
    entry = st.session_state.get("spectral-workspace-" + scheme.name)
    if entry:
        entry["runner"].cancel()
    if "sas_od_field_history_job" in st.session_state:
        from .od_field_job import cancel_field_job
        cancel_field_job()
    key = identity(scheme, params, readout_version)
    if _SESSION not in st.session_state:
        st.session_state[_SESSION] = PreviewSession()
    session = st.session_state[_SESSION]
    token = session.select(key)
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        if session.confirmed == key:
            st.button("Back to preview", key="gabes_preview_again", on_click=session.edit, args=(token,))
            st.caption("Precision · changing a setting returns to preview.")
            return False
        st.button("Run precision", key="gabes_preview_confirm", type="primary", on_click=session.confirm, args=(token,))
        st.caption("Preview · Graph only. Run precision for readings, comparisons and export.")
    if extra_controls is not None:
        extra_controls()
    snap = session.start(scheme, params, readout_version, token)
    if not snap or token.is_set():
        return True
    if snap["status"] == "running":
        _poll(key, snap["generation"])
    elif snap["status"] == "failed":
        st.warning(f'Preview unavailable · {snap["error"]}')
        if st.button("Retry preview", key="gabes_retry_preview"):
            cancel_preview()
            st.rerun()
    elif snap["status"] == "complete" and snap["request"] == key:
        preview = snap["rows"][0][1]["preview"]
        if not preview.converged:
            st.warning("Refinement limit reached. Run precision to resolve this curve.")
        else:
            if preview.tolerance is not None:
                st.caption(f"{preview.method} · {preview.tolerance:.1%} refinement target · "
                           "Unverified estimate. Narrow features may be missed.")
            plots = "".join(curve_svg(c, 276 if len(preview.curves) == 1 else 178)
                            for c in preview.curves)
            st.markdown(f'<div class="gabes-preview">{plots}</div>', unsafe_allow_html=True)
    return True
