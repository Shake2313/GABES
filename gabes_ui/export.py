"""Result export: arrays, parameters and provenance behind one render.

Moved out of streamlit_app.py (UI redesign stage P2). The bundle is
built only when a download is clicked (deferred `download_button` data), so
an ordinary rerun no longer serialises every raw array.
"""
import csv
from collections import Counter
import json
import re
import subprocess
import zipfile
from datetime import datetime
from io import BytesIO, StringIO
from pathlib import Path

import numpy as np
import streamlit as st

REPO_DIR = Path(__file__).resolve().parents[1]


def _safe_token(value, fallback="item"):
    token = str(value).strip() if value is not None else fallback
    token = re.sub(r"[^A-Za-z0-9._-]+", "-", token).strip(".-_")
    return token or fallback


def to_json_primitive(value):
    if value is None:
        return None
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return to_json_primitive(value.item())
    if isinstance(value, (bytes, bytearray)):
        return value.hex()
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, complex):
        return {
            "__complex__": True,
            "real": to_json_primitive(float(np.real(value))),
            "imag": to_json_primitive(float(np.imag(value))),
        }
    if isinstance(value, np.ndarray):
        if np.iscomplexobj(value):
            return {
                "__complex_array__": True,
                "real": to_json_primitive(np.real(value).tolist()),
                "imag": to_json_primitive(np.imag(value).tolist()),
            }
        return to_json_primitive(value.tolist())
    if isinstance(value, (list, tuple, set)):
        return [to_json_primitive(item) for item in value]
    if isinstance(value, dict):
        return {str(k): to_json_primitive(v) for k, v in value.items()}
    return str(value)


def _split_label_unit(label):
    text = str(label or "")
    text = text.strip()
    if text.endswith("]") and "[" in text:
        base, unit = text.rsplit("[", 1)
        return base.strip(), unit[:-1].strip()
    return text, ""


def _effective_axis_label(axis, which):
    """Resolve an axis label, inheriting from shared-axis siblings when empty."""
    getter = "get_xlabel" if which == "x" else "get_ylabel"
    label = str(getattr(axis, getter)() or "").strip()
    if label:
        return label
    shared_getter = "get_shared_x_axes" if which == "x" else "get_shared_y_axes"
    shared = getattr(axis, shared_getter, None)
    if callable(shared):
        try:
            siblings = list(shared().get_siblings(axis))
        except Exception:
            siblings = []
        for sibling in siblings:
            if sibling is axis:
                continue
            cand = str(getattr(sibling, getter)() or "").strip()
            if cand:
                return cand
    return ""


def _collect_figure_curve_payloads(fig):
    payload = {"traces": []}
    if not hasattr(fig, "axes"):
        return payload
    fig_title = getattr(fig, "_suptitle", None)
    payload["figure_title"] = (
        str(fig_title.get_text() if fig_title is not None else "").strip()
        or "Figure"
    )
    for axis_index, axis in enumerate(fig.axes):
        x_axis_label = _effective_axis_label(axis, "x") or f"Axis {axis_index} X"
        y_axis_label = _effective_axis_label(axis, "y") or f"Axis {axis_index} Y"
        x_name, x_unit = _split_label_unit(x_axis_label)
        y_name, y_unit = _split_label_unit(y_axis_label)
        for curve_index, curve in enumerate(axis.get_lines()):
            label = str(curve.get_label() or f"curve {curve_index + 1}")
            if label.startswith("_"):
                label = f"line {curve_index + 1}"
            x_data = np.asarray(curve.get_xdata())
            y_data = np.asarray(curve.get_ydata())
            if x_data.size == 0 or y_data.size == 0:
                continue
            n = min(len(x_data), len(y_data))
            quantity_metadata = getattr(curve, "_gabes_export_metadata", None)
            quantity_metadata = (quantity_metadata
                                 if isinstance(quantity_metadata, dict) else {})
            trace = {
                "axis_index": int(axis_index),
                "curve_index": int(curve_index),
                "figure_curve_label": label,
                "x_label": x_name or "x",
                "y_label": quantity_metadata.get("y_label", y_name or "y"),
                "x_unit": x_unit,
                "y_unit": quantity_metadata.get("y_unit", y_unit),
                "x_data": to_json_primitive(np.asarray(x_data[:n]).tolist()),
                "y_data": to_json_primitive(np.asarray(y_data[:n]).tolist()),
                "color": str(curve.get_color()),
            }
            if quantity_metadata:
                trace["quantity_metadata"] = to_json_primitive(quantity_metadata)
            payload["traces"].append(trace)
    return payload


def collect_view_plot_payloads(view, main_figure):
    payloads = []
    seen = set()

    def add_payload(label, figure_obj, source):
        if not hasattr(figure_obj, "axes"):
            return
        fid = id(figure_obj)
        if fid in seen:
            return
        seen.add(fid)
        payload = _collect_figure_curve_payloads(figure_obj)
        payload["label"] = str(label)
        payload["source"] = source
        payloads.append(payload)

    add_payload("primary", main_figure, "figure")
    for item in view.get("figure_views", ()):
        if isinstance(item, dict):
            add_payload(item.get("label", "view"), item.get("figure"), "figure_view")
    for figure_title, extra_figure in view.get("figures", ()):
        add_payload(figure_title, extra_figure, "diagnostic")
    return payloads


def named_plot_arrays(plot_payloads):
    """Return the native plotted samples by name for scripts and result exports.

    Pass the plots from a result bundle, or collect them from the scheme's
    figure view with :func:`collect_view_plot_payloads`. Names use the visible
    plot/trace labels, with axis and curve indices for ambiguous labels.
    """
    entries = []
    for plot_index, plot in enumerate(plot_payloads):
        if not isinstance(plot, dict):
            continue
        plot_label = _safe_token(plot.get("label", f"figure_{plot_index}"), f"figure{plot_index}")
        for trace_index, trace in enumerate(plot.get("traces", ())):
            if not isinstance(trace, dict):
                continue
            trace_label = _safe_token(trace.get("figure_curve_label"), f"trace{trace_index}")
            key = f"{plot_label}/{trace_label}"
            entries.append((key, plot_index, trace_index, trace))
    counts = Counter(key for key, *_ in entries)
    occupied = set(counts)
    result = {}
    for key, plot_index, trace_index, trace in entries:
        if counts[key] > 1:
            axis = trace.get("axis_index", 0)
            key = f"{key}--plot{plot_index}-axis{axis}-curve{trace_index}"
            while key in occupied or key in result:
                key += "-duplicate"
        result[key] = trace
    return result


def _curve_csv_bytes(trace):
    x_data = trace.get("x_data", [])
    y_data = trace.get("y_data", [])
    n = min(len(x_data), len(y_data))
    x_unit = trace.get("x_unit", "")
    y_unit = trace.get("y_unit", "")
    x_name = trace.get("x_label", "x")
    y_name = trace.get("y_label", "y")
    x_hdr = f"{x_name}"
    y_hdr = f"{y_name}"
    if x_unit:
        x_hdr = f"{x_hdr} [{x_unit}]"
    if y_unit:
        y_hdr = f"{y_hdr} [{y_unit}]"
    buf = StringIO()
    writer = csv.writer(buf)
    writer.writerow([x_hdr, y_hdr])
    for idx in range(n):
        writer.writerow([x_data[idx], y_data[idx]])
    return buf.getvalue().encode("utf-8")


def _build_plot_zip_bytes(plot_payloads):
    if not plot_payloads:
        return None
    has_traces = any(
        bool(payload.get("traces")) for payload in plot_payloads if isinstance(payload, dict)
    )
    if not has_traces:
        return None
    zip_buffer = BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, trace in named_plot_arrays(plot_payloads).items():
            zf.writestr(f"{name}.csv", _curve_csv_bytes(trace))
    return zip_buffer.getvalue()


@st.cache_data(show_spinner=False, max_entries=1)
def app_revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_DIR),
            stderr=subprocess.STDOUT,
            text=True,
        ).strip()
    except Exception:
        return "unavailable"


_BACKEND_AUDIT_ONLY_FWM_RAW_KEYS = frozenset((
    "NF", "NF_dB", "NF_formal", "NF_source", "NF_definition", "NF_model", "seed_fano_input",
))


def _export_raw(scheme_name, raw):
    """Strip backend-audit-only Passive L1 aliases from user FWM exports (DAG XL)."""
    if scheme_name != "fwm" or not isinstance(raw, dict):
        return raw
    return {
        key: value for key, value in raw.items()
        if key not in _BACKEND_AUDIT_ONLY_FWM_RAW_KEYS
        and not str(key).startswith(("passive_l1_", "passive_completion_"))
    }


def build_export_payload(*, scheme, raw, params, view, plot_payloads,
                         comparison_payload, cache_version, readout_cache_version,
                         model_comparison=None, extra_view=None, include_quantitative=False):
    materialize = getattr(scheme, "materialize_raw", None)
    if callable(materialize):
        raw = materialize(raw, params)
    raw = _export_raw(scheme.name, raw)
    optical = view.get("optical_readout")
    quantitative = getattr(scheme, "quantitative_export", None)
    if include_quantitative and quantitative is not None and optical is not None:
        optical = {**optical, "quantitative_subdoppler": quantitative(params, optical)}
    lambda_readout = view.get("lambda_readout")
    include_lambda_reference = lambda_readout is not None
    return {
        "generated_at_utc": datetime.utcnow().isoformat() + "Z",
        "app_revision": app_revision(),
        "scheme": {
            "name": scheme.name,
            "title": scheme.title,
            "cluster": scheme.cluster,
            "cache_version": cache_version,
            "defaults_version": scheme.defaults_version,
            "readout_cache_version": readout_cache_version,
        },
        "defaults": to_json_primitive(scheme.defaults()),
        "params": to_json_primitive(view.get("export_params", params)),
        **({"saved_control_state": to_json_primitive(params)} if "export_params" in view else {}),
        "raw": to_json_primitive(raw),
        "view": {
            "metrics": to_json_primitive(view.get("metrics", [])),
            "sidebar_readouts": to_json_primitive(view.get("sidebar_readouts", {})),
            "optical_readout": to_json_primitive(optical),
            **({"optical_collisions": to_json_primitive(view["optical_collisions"])}
               if "optical_collisions" in view else {}),
            **({"lambda_readout": to_json_primitive(lambda_readout)}
               if include_lambda_reference else {}),
            "magneto_readout": to_json_primitive(view.get("magneto_readout")),
            "rydberg_readout": to_json_primitive(view.get("rydberg_readout")),
            "biphoton_evidence": to_json_primitive(view.get("biphoton_evidence")),
            "biphoton_readout": to_json_primitive(view.get("biphoton_readout")),
            "jasperse_readout": to_json_primitive(view.get("jasperse_readout")),
            "experimental_jasperse_readout": to_json_primitive(view.get("experimental_jasperse_readout")),
            "squeezing_view": view.get("squeezing_view"),
            "quadrature_phase_scan": to_json_primitive(view.get("quadrature_phase_scan")),
            "gain_operating_point": to_json_primitive(view.get("gain_operating_point")),
            "psr_readout": to_json_primitive(view.get("psr_readout")),
            "experimental_gain_calibration": to_json_primitive(view.get("experimental_gain_calibration")),
            **{key: to_json_primitive(view[key]) for key in (
                "readout_coordinate_status", "readout_certification_scope",
                "gain_reference_model", "gain_peak", "seeded_frequency") if key in view},
            "noise_operating_point": to_json_primitive(view.get("noise_operating_point")),
            # One record of the NF source (model, planes, assumptions, status).
            "noise_source": to_json_primitive(
                (view.get("noise_operating_point") or {}).get("noise_source")),
            "noise_model": view.get("noise_model"),
            **{key: to_json_primitive(view[key]) for key in (
                "noise_channel_selection", "matched_noise_channel",
                "effective_noise_operating_point", "microscopic_beta") if key in view},
            "measured_gain_reference": to_json_primitive(view.get("measured_gain_reference")),
            "dressed_cell_absorption": to_json_primitive(view.get("dressed_cell_absorption")),
            **({"seeded_normalization_audit": to_json_primitive(view["seeded_normalization_audit"])}
               if "seeded_normalization_audit" in view else {}),
            "hero_count": view.get("hero_count", None),
            "tables": to_json_primitive(view.get("tables", [])),
            "figure_views": [
                {"label": item.get("label"), "source": item.get("source")}
                for item in plot_payloads
                if isinstance(item, dict)
            ],
            "comparison": to_json_primitive(comparison_payload),
            **({"model_comparison": to_json_primitive(model_comparison)}
               if model_comparison is not None else {}),
        },
        "plots": to_json_primitive(plot_payloads),
        **({"extra_view": to_json_primitive(extra_view)} if extra_view is not None else {}),
    }


def render_export(container, *, scheme, raw, params, view, plot_payloads,
                  comparison_payload, cache_version, readout_cache_version,
                  model_comparison=None, extra_view=None, key_suffix=""):
    """Download buttons for the bundle, all curves, and each curve."""
    def bundle_bytes():
        payload = build_export_payload(
            scheme=scheme, raw=raw, params=params, view=view,
            plot_payloads=plot_payloads, comparison_payload=comparison_payload,
            cache_version=cache_version, readout_cache_version=readout_cache_version,
            model_comparison=model_comparison, extra_view=extra_view, include_quantitative=True,
        )
        return json.dumps(payload, indent=2, ensure_ascii=False,
                          allow_nan=False).encode("utf-8")

    timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    scheme_token = _safe_token(scheme.name or "gabes", "gabes")
    if key_suffix:
        scheme_token = f"{scheme_token}_{_safe_token(key_suffix)}"
    with container:
        st.caption("The JSON includes the model comparison and selected point. "
                   "The CSV curves use the current model conditions."
                   if model_comparison is not None else
                   "Arrays, parameters and provenance behind this render.")
        st.download_button(
            "Result bundle (JSON)",
            data=bundle_bytes,
            file_name=f"{scheme_token}_result_{timestamp}.json",
            mime="application/json",
            key=f"download_bundle_{scheme_token}",
            on_click="ignore",
            icon=":material/data_object:",
            width="stretch",
        )
        has_traces = any(p.get("traces") for p in plot_payloads if isinstance(p, dict))
        if has_traces:
            st.download_button(
                "All plotted curves (CSV zip)",
                data=lambda: _build_plot_zip_bytes(plot_payloads),
                file_name=f"{scheme_token}_plots_{timestamp}.zip",
                mime="application/zip",
                key=f"download_zip_{scheme_token}",
                on_click="ignore",
                icon=":material/folder_zip:",
                width="stretch",
            )
        export_curves = [
            (plot_index, trace_index, trace)
            for plot_index, plot_payload in enumerate(plot_payloads)
            for trace_index, trace in enumerate(plot_payload.get("traces", ()))
        ]
        if export_curves:
            st.caption("Single curves (CSV)")
            for plot_index, trace_index, curve in export_curves:
                plot_label = plot_payloads[plot_index].get("label", f"Figure {plot_index + 1}")
                trace_label = curve.get("figure_curve_label", f"trace{trace_index}")
                key = _safe_token(f"{scheme_token}_{plot_index}_{trace_index}")
                st.download_button(
                    f"{plot_label}: {trace_label}",
                    data=_curve_csv_bytes(curve),
                    file_name=f"{_safe_token(plot_label)}__{_safe_token(trace_label)}.csv",
                    mime="text/csv",
                    key=f"download_curve_{key}",
                    on_click="ignore",
                    type="tertiary",
                )
