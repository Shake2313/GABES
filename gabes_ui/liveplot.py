"""Static Matplotlib background plus browser-local SVG curves/cursors.

Only gesture completion is sent to Streamlit. Drawing a display copy keeps
exported arrays and figures in their committed state.
"""
from __future__ import annotations

import base64
import hashlib
from io import BytesIO
import json
import logging

import numpy as np
import streamlit as st
import matplotlib as mpl
from matplotlib.colors import to_hex

from .component_runtime import (
    component_mount_failed, encode_component_payload, missing_apptest_component,
    record_component_mount_failure, spectrum_component_js,
)
from .plot_theme import screen_figure

_COMPONENT = st.components.v2.component(
    "gabes_live_plot",
    html='<div class="lp"><output class="lp-status" aria-live="polite"></output>'
         '<div class="lp-key"></div><div class="lp-stage"><img alt="Spectrum" />'
         '<div class="lp-scales" aria-hidden="true"></div>'
         '<svg aria-hidden="true"></svg></div>'
         '<div class="lp-controls"></div></div>',
    css="""
    .lp{width:100%;font:13px var(--g-font-sans,sans-serif);color:var(--g-ink-2)}
    .lp-stage{position:relative;line-height:0;margin-inline:auto}.lp-stage img{width:100%;display:block}
    .lp-stage svg{position:absolute;inset:0;width:100%;height:100%;touch-action:none;cursor:ew-resize;
      user-select:none;-webkit-user-select:none}
    .lp-responsive{position:relative;--lp-end:18px;font-size:12px}
    .lp-responsive .lp-stage{height:clamp(215px,calc(var(--g-plot-height,450px) - 58px),530px);
      margin:0 var(--lp-end) 42px var(--lp-gutter)}
    .lp-responsive .lp-stage img{height:100%}
    .lp-responsive .lp-status:empty,.lp-controls:empty,.lp-key:empty{display:none}
    .lp-responsive .lp-status:not(:empty){position:absolute;z-index:2;bottom:0;background:var(--g-surface);
      line-height:1.35;font-size:12px;margin:0;pointer-events:none}
    .lp-key{display:flex;gap:3px 14px;flex-wrap:wrap;align-items:center;margin:0 var(--lp-end) 8px var(--lp-gutter);
      font-weight:500;line-height:1.35}
    .lp-key>span:first-child{margin-right:auto}
    .lp-key>span{display:flex;align-items:center;gap:5px}
    .lp-key i{flex:none;width:20px;border-top:2px solid}
    .lp-scales{line-height:1.25;user-select:none;pointer-events:none;color:var(--g-ink-3)}
    .lp-scales span{position:absolute;white-space:nowrap;transform:translate(-50%,0)}
    .lp-scales .lp-tick{font:11.5px var(--g-font-mono,monospace)}
    .lp-scales .lp-y{right:calc(100% + 6px);transform:translateY(-50%)}
    .lp-scales .lp-title{left:0;transform:translateY(-50%);font-weight:500;color:var(--g-ink-2)}
    .lp-scales .lp-reference{right:2px;background:var(--g-surface);padding:0 2px;
      transform:translateY(calc(-100% - 2px));font-size:11px}
    .lp-scales .lp-reference.below{transform:translateY(2px)}
    @media(max-width:600px){
      .lp-responsive .lp-stage{height:clamp(250px,33dvh,330px)}
      .lp-responsive{--lp-end:15px}
      .lp-scales .lp-tick{font-size:11px}
    }
    .lp-controls{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px 20px;margin-top:8px}
    .lp-controls label{display:grid;grid-template-columns:1fr 90px;gap:4px 8px;align-items:center}
    .lp-controls input[type=range]{grid-column:1/-1;width:100%;accent-color:var(--g-accent);margin:0}
    .lp-controls input[type=number]{min-width:0;width:100%;box-sizing:border-box;color:inherit;
      border:1px solid var(--g-line-strong);border-radius:4px;background:transparent;padding:3px;font:inherit}
    .lp-status{display:block;min-height:2.6em;margin:0 0 6px;line-height:1.3;
      font-variant-numeric:tabular-nums;color:var(--g-ink-2)}
    .lp[aria-busy=true] .lp-status{color:var(--g-accent-ink)}
    @media(max-width:600px){.lp-controls{grid-template-columns:1fr}}
    """,
    js=spectrum_component_js("liveplot.js"),
)
_MOUNTABLE = True              # process-wide switch; mount failures are per session (R19a)
COMPONENT_NAME = "gabes_live_plot"


def _numbers(values):
    """JSON-safe arrays keep unavailable intervals as gaps, never as zero."""
    return [float(v) if np.isfinite(v) else None for v in values]


def _axis_data(axis, width, height):
    box = axis.get_position()
    return dict(left=box.x0 * width, top=(1 - box.y1) * height,
                width=box.width * width, height=box.height * height,
                xlim=list(map(float, axis.get_xlim())),
                ylim=list(map(float, axis.get_ylim())),
                log=axis.get_yscale() == "log")


def preview_data(fig, scheme_name, comparison=None, *, canonical_noise=False):
    """Extract only the mutable artists; no physics is solved here."""
    moving = []
    if scheme_name == "sas" and comparison:
        alignment = comparison["alignment"]
        axis = fig.axes[comparison["descriptor"]["axis_index"]]
        traces = []
        for line in axis.lines:
            if line.get_label().startswith(("Experimental CSV", "CSV ·")):
                moving.append(line)
                traces.append(dict(x=_numbers(line.get_xdata()), y=_numbers(line.get_ydata()),
                                   color=to_hex(line.get_color()), alpha=line.get_alpha() or 1,
                                   dashed=line.get_linestyle() == ":"))
        if not traces:
            return None, []
        xlim = axis.get_xlim()
        span = abs(xlim[1] - xlim[0])
        shift = alignment["shift"]
        controls = [
            dict(name="shift", label=f"X shift [{comparison['descriptor']['axis_x_unit']}]",
                 value=shift, min=min(xlim[0] - 2 * span, shift),
                 max=max(xlim[1] + 2 * span, shift), step=span / 1000),
            dict(name="multiplier", label="X fine scale ×", value=alignment["manual_multiplier"],
                 min=0.1, max=3.0, step=0.005),
        ]
        if comparison["calibration_mode"] == "relative_extrema":
            controls += [
                dict(name="signal_scale", label="Y scale ×", value=alignment["signal_scale"],
                     min=min(0.01, alignment["signal_scale"] / 10),
                     max=max(3., alignment["signal_scale"] * 2),
                     step=min(0.01, alignment["signal_scale"] / 100)),
                dict(name="signal_offset", label="Y offset", value=alignment["signal_offset"],
                     min=min(-1., alignment["signal_offset"] - 1),
                     max=max(1., alignment["signal_offset"] + 1), step=0.005),
            ]
        data = dict(kind="alignment", traces=traces, controls=controls,
                    original=dict(shift=shift, multiplier=alignment["manual_multiplier"],
                                  signal_scale=alignment["signal_scale"],
                                  signal_offset=alignment["signal_offset"]),
                    pivot=(min(v for v in traces[-1]["x"] if v is not None)
                           + max(v for v in traces[-1]["x"] if v is not None)) / 2 - shift,
                    axis_indices=[fig.axes.index(axis)])
    elif scheme_name == "fwm" and len(fig.axes) == 2:
        # Seeded FWM's two fixed curves each carry one selected-point marker.
        if not all(len(ax.lines) >= 3 and ax.collections for ax in fig.axes):
            return None, []
        curves = []
        for axis in fig.axes:
            line = axis.lines[0]
            curves.append(dict(x=_numbers(line.get_xdata()), y=_numbers(line.get_ydata())))
            moving.extend([axis.lines[1], axis.collections[0]])
        value = float(fig.axes[0].lines[1].get_xdata()[0])
        data = dict(kind="cursor", curves=curves, linear_noise=canonical_noise,
                    noise_label=fig.axes[1].get_ylabel().removesuffix(" [dB]"),
                    original=dict(tpd=value), controls=[], axis_indices=[0, 1],
                    event_key="fwm__tpd")
    else:
        return None, []
    return data, moving


def _commit(component_key, scheme_name, context):
    state = st.session_state.get(component_key, {})
    payload = state.get("gesture") if hasattr(state, "get") else getattr(state, "gesture", None)
    try:
        payload = json.loads(payload)
        if payload["context"] != context:
            return
        sequence = payload.get("n", 0)
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
            return
        previous = st.session_state.get(component_key + "-ack", {})
        if previous.get("context") == context and sequence <= previous.get("n", -1):
            return
        values = {k: float(v) for k, v in payload["values"].items()}
        if not all(np.isfinite(v) for v in values.values()):
            return
    except (ValueError, TypeError, KeyError, AttributeError):
        return
    if scheme_name == "sas" and any(st.session_state.get(f"sas__{name}", False)
                                    for name in ("_csv_apply", "_csv_frame", "_csv_reset", "_csv_fit")):
        # Native explicit alignment actions win if Streamlit receives their
        # widget states in the same rerun as an older live gesture.
        st.session_state[component_key + "-ack"] = {"context": context, "n": sequence}
        return
    if scheme_name == "fwm":
        if st.session_state.get("fwm__squeezing_view") == "Quadrature phase scan":
            # A detuning gesture may arrive while its plot is being unmounted.
            # The phase view retains its selected operating point.
            st.session_state[component_key + "-ack"] = {"context": context, "n": sequence}
            return
        if "tpd" not in values:
            return
        intent = payload.get("intent", 0)
        if isinstance(intent, bool) or not isinstance(intent, int) or intent < 0:
            return
        intent_key = "fwm__tpd-input-intent"
        if intent < st.session_state.get(intent_key, 0):
            # A newer explicit knob edit wins, regardless of callback order.
            # Acknowledge the discarded request so the browser can drain it.
            st.session_state[component_key + "-ack"] = {"context": context, "n": sequence}
            return
        st.session_state[intent_key] = intent
    if scheme_name == "sas":
        names = dict(shift="_csv_x_shift", multiplier="_csv_x_multiplier",
                     signal_scale="_csv_y_scale", signal_offset="_csv_y_offset")
        if not 0.1 <= values.get("multiplier", 1) <= 3 or values.get("signal_scale", 1) <= 0:
            return
        for name, value in values.items():
            if name in names:
                st.session_state[f"sas__{names[name]}"] = value
        st.session_state.pop("sas___csv_alignment_fit", None)
    elif scheme_name == "fwm" and "tpd" in values:
        from gabes.schemes.fwm import FWMScheme, TPD_LIMIT_MHZ
        _, from_display = FWMScheme.control_coordinates["tpd"]
        displayed = float(np.clip(values["tpd"], -TPD_LIMIT_MHZ, TPD_LIMIT_MHZ))
        st.session_state["fwm__tpd"] = from_display(displayed)
    else:
        return
    st.session_state[component_key + "-ack"] = {"context": context, "n": sequence}


def _preview_context(data, comparison, interaction_context=None):
    """Identity of the data being edited, independent of cursor and viewport.

    An acknowledgement for one spectrum/file must not replay queued gestures
    onto a different spectrum or a differently calibrated import.
    """
    if comparison:
        alignment = comparison.get("alignment", {})
        identity = dict(source=comparison["source_fingerprint_sha256"],
                        revision=comparison.get("alignment_revision", 0),
                        calibration=comparison.get("calibration_mode"),
                        inputs=comparison.get("calibration_inputs"),
                        descriptor=comparison.get("descriptor"),
                        fixed_alignment={k: alignment.get(k) for k in
                                         ("base_scale", "reverse", "invert")})
    elif interaction_context is not None:
        # FWM figures insert the exact selected point into their sampled
        # curves. Identify the physical settings, not that display-only knot.
        identity = dict(settings=interaction_context, linear_noise=data.get("linear_noise"))
    else:
        identity = dict(curves=data.get("curves"), linear_noise=data.get("linear_noise"))
    return hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _cursor_scales(figure):
    """Keep only curves and grid in the raster. HTML labels keep their CSS size."""
    from matplotlib.lines import Line2D
    from matplotlib.ticker import LogLocator, MaxNLocator

    figure.subplots_adjust(left=0, right=1, bottom=0, top=1, hspace=.27)
    scales = []
    for axis in figure.axes:
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
        if axis.get_yscale() == "log":
            axis.yaxis.set_major_locator(LogLocator(numticks=5))
        low, high = axis.get_ylim()
        # A focused log window may contain no powers of ten. Pick labels
        # inside the window without changing the logarithmic mapping.
        if axis.get_yscale() == "linear" or sum(low <= y <= high for y in axis.get_yticks()) < 2:
            axis.yaxis.set_major_locator(MaxNLocator(nbins=4))
        axis.tick_params(which="both", labelleft=False, labelbottom=False, length=0)
        legend = axis.get_legend()
        keys = []
        if legend is not None:
            for handle, text in zip(legend.legend_handles, legend.get_texts()):
                line = isinstance(handle, Line2D)
                keys.append(dict(text=text.get_text(), sample="band" if not line else
                                 "solid" if handle.get_linestyle() == "-" else "dashed",
                                 color=to_hex(handle.get_color() if line else handle.get_edgecolor())))
            legend.set_visible(False)
        references = []
        for label in axis.texts:
            if getattr(label, "xycoords", None) is axis.get_yaxis_transform():
                references.append(dict(value=float(label.xy[1]), text=label.get_text()))
                label.set_visible(False)
        scales.append(dict(x=axis.get_xlabel(), y=axis.get_ylabel(), legend=keys,
                           xticks=_numbers(axis.get_xticks()), yticks=_numbers(axis.get_yticks()),
                           references=references))
        for dimension in (axis.xaxis, axis.yaxis):
            dimension.label.set_visible(False)
            dimension.offsetText.set_visible(False)
    return scales


def render_live_plot(fig, scheme_name, comparison=None, *, canonical_noise=False, gain_digits=6,
                     interaction_context=None, description="Spectrum"):
    if scheme_name == "sas" and comparison and comparison.get("measurement_workspace"):
        from .od_measurement_plot import render_measurement_plot
        return render_measurement_plot(comparison)
    if not _MOUNTABLE or component_mount_failed(COMPONENT_NAME):
        return False
    data, moving = preview_data(fig, scheme_name, comparison, canonical_noise=canonical_noise)
    if data is None:
        return False
    with screen_figure(fig, moving) as (display, overlay):
        # SVG and the raster legend must agree even after a theme switch.
        for trace, line in zip(data.get("traces", ()), overlay):
            trace["color"] = to_hex(line.get_color())
        for artist in overlay:
            artist.set_visible(False)
        if data["kind"] == "cursor":
            data["scales"] = _cursor_scales(display)
        stream = BytesIO()
        # Fixed canvas bounds are essential: bbox_inches='tight' changes the
        # origin and breaks alignment between the raster and SVG coordinates.
        with mpl.rc_context({"savefig.bbox": None}):
            display.savefig(stream, format="png", dpi=120)
        width, height = display.get_size_inches() * 120
        data.update(image="data:image/png;base64," + base64.b64encode(stream.getvalue()).decode(),
                    width=float(width), height=float(height),
                    axes=[_axis_data(display.axes[i], width, height) for i in data.pop("axis_indices")])
    context = _preview_context(data, comparison, interaction_context)
    data["context"] = context
    data["gain_digits"] = gain_digits
    data["description"] = description
    component_key = f"live-plot-{scheme_name}"
    acknowledgement = st.session_state.get(component_key + "-ack", {})
    data["ack"] = (acknowledgement.get("n", 0)
                   if acknowledgement.get("context") == context else 0)
    data["scheme"] = scheme_name
    payload = encode_component_payload(data)
    try:
        _COMPONENT(key=component_key, data=payload, default={"gesture": None}, width="stretch",
                   on_gesture_change=lambda: _commit(component_key, scheme_name, context))
    except TypeError as error:
        # AppTest stubs the v2 component registry for its session; keep the
        # native-widget path there and leave other sessions untouched.
        record_component_mount_failure(COMPONENT_NAME, error, logger=logging.getLogger(__name__))
        return False
    except ValueError as error:
        if not missing_apptest_component(error, "gabes_live_plot"):
            raise
        # AppTest owns a fresh registry while this module's callable survives.
        return False
    return True
