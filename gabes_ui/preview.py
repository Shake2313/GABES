"""Opt-in editing mode. A preview can render only a labelled curve."""
from concurrent.futures import CancelledError
from contextlib import contextmanager
from html import escape
from math import ulp

import numpy as np
import streamlit as st

from .format import display_number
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
        x_tick = xmin + f * (xmax - xmin)
        # Symmetric scan endpoints can differ by one float. Round only the
        # constructed centre tick, never a measured value or a sampled point.
        if f == .5 and xmin < 0 < xmax and abs(x_tick) <= max(ulp(xmin), ulp(xmax)):
            x_tick = 0.
        y_tick = low + f * (high - low)
        ticks.append(f'<text x="-8" y="{ty+4}" text-anchor="end">{display_number(y_tick)}</text>'
                     f'<text x="{100*f}%" y="{bottom+17}" text-anchor="{anchor}">{display_number(x_tick)}</text>')
    return (f'<div style="padding:0 14px 0 78px"><svg role="img" aria-label="Preview of {title}" '
            f'width="100%" height="{height}" style="display:block;overflow:visible;'
            'font:12px var(--g-font-sans);fill:var(--g-muted)">'
            f'<text x="0" y="16" style="font-size:14px;font-weight:600;fill:var(--g-ink)">{title}</text>'
            f'<svg width="100%" height="{height}" viewBox="0 0 {width} {height}" preserveAspectRatio="none">'
            f'<path d="{"".join(grid)}" stroke="var(--g-muted)" opacity=".25" vector-effect="non-scaling-stroke"/>'
            f'<path d="{path}" fill="none" stroke="var(--g-teal)" stroke-width="2" '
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
    st.caption("Preparing preview…", width="content")


def render_preview(scheme, params, readout_version, *, available, enabled, extra_controls=None):
    """Return True to stop before all numeric, fit and export consumers."""
    if enabled or _SESSION in st.session_state:
        # Keep the active view's zoom through widget cleanup, then rehydrate
        # its toggle on remount. plotcard revalidates the window itself.
        from .controls import skey
        prefix = skey(scheme.name, "_resonance_zoom_")
        for name in st.session_state:
            if name.startswith(prefix) and st.session_state[name] is True:
                st.session_state[name] = True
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
    actions = st.container(horizontal=True, vertical_alignment="center", gap="small",
                           key="gabes_preview_mode")
    with actions:
        if session.confirmed == key:
            st.button("Back to preview", key="gabes_preview_again", width=148,
                      help="Changing a setting also returns to the graph preview.",
                      on_click=session.edit, args=(token,))
            # A rerun can begin either tier. Keep the pending label neutral
            # until the current result and its controls arrive together.
            st.caption('<span role="status"><span class="g-tier-idle">Precision mode</span>'
                       '<span class="g-tier-running">Updating…</span></span>',
                       unsafe_allow_html=True, width="content")
            return False
        st.button("Run precision", key="gabes_preview_confirm", type="primary", width=148,
                  help="Calculate readings and enable comparisons and export for these settings.",
                  on_click=session.confirm, args=(token,))
    if extra_controls is not None:
        extra_controls()
    snap = session.start(scheme, params, readout_version, token)
    if not snap or token.is_set():
        return True
    if snap["status"] == "running":
        with actions:
            _poll(key, snap["generation"])
        return True
    actions.caption("Preview · graph only", width="content")
    if snap["status"] == "failed":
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
            with st.container(border=True, key="gabes_plotcard"):
                st.markdown(f'<div class="gabes-preview">{plots}</div>', unsafe_allow_html=True)
    return True
