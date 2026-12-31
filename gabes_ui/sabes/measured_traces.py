"""A measured set of spectrum-analyser traces in the Bench view.

One set at a time: Pump, Elec., SQL and FWM, from one file per trace or from one
file that holds them all. A trace that is missing is simply not drawn. The loaded
bytes sit in session state and nothing is written to disk, to the session export
or to a cache. The analyser settings belong to the set; a set whose RBW, VBW or
attenuation is missing is drawn but compared with nothing.
"""
import numpy as np
import streamlit as st

from gabes import decibel
from sabes.instruments.trace_import import (
    ELEC, FWM, POWER_COLUMN, PUMP, SQL, TRACE_NAMES, AnalyserSettings,
    TraceImportError, comparison_refusal, guess_role, load_sa_csv)

MAX_TRACE_BYTES = 8 * 1024 * 1024
#: Measured bins below this stay on the plot but do not set its scale: the
#: zero-frequency line of the analyser would otherwise flatten every trace.
SCALE_FROM_MHZ = 0.1
SETTING_KEYS = ("sa_trace_rbw_khz", "sa_trace_vbw_khz", "sa_trace_atten_db")


def _set_key(key):
    return key("sa_trace_set")


def _role_key(key, index):
    return key(f"sa_trace_file{index}_role")


def settings(key):
    def value(name, scale):
        raw = st.session_state.get(key(name))
        return None if raw is None else float(raw) * scale
    return AnalyserSettings(rbw_hz=value("sa_trace_rbw_khz", 1e3),
                            vbw_hz=value("sa_trace_vbw_khz", 1e3),
                            attenuation_db=value("sa_trace_atten_db", 1.0))


def _single(entry):
    return entry["kind"] == "single"


def loaded(key):
    """({trace name: MeasuredTrace}, [problems]) of the set in this session.

    When FWM and SQL are comparable, FWM records the SQL capture ID and its own
    background (Pump, else Elec.), and SQL records Elec.
    """
    current = st.session_state.get(_set_key(key))
    if not current:
        return {}, []
    stated = settings(key)
    traces, problems = {}, []
    for index, entry in enumerate(current["files"]):
        role = st.session_state.get(_role_key(key, index)) if _single(entry) else None
        found = load_sa_csv(entry["data"], name=entry["name"], settings=stated, role=role)
        for name, trace in found.items():
            if name in traces:
                problems.append(f"{entry['name']}: a second {name} trace is not drawn")
                continue
            traces[name] = trace
    fwm, sql = traces.get(FWM), traces.get(SQL)
    pump, elec = traces.get(PUMP), traces.get(ELEC)
    if fwm is not None and sql is not None and not comparison_refusal(fwm, sql, elec, pump=pump):
        fwm_bg = pump or elec
        traces[FWM] = fwm.with_references(
            reference_id=sql.capture_id, dark_id=fwm_bg.capture_id if fwm_bg else "")
        traces[SQL] = sql.with_references(dark_id=elec.capture_id if elec else "")
    return {name: traces[name] for name in TRACE_NAMES if name in traces}, problems


def overlays(traces, unit):
    """(name, x in MHz, level) for each trace drawable in ``unit``, every bin."""
    out = []
    for name, trace in traces.items():
        x = trace.raw_frequency_hz / 1e6
        level = np.asarray(trace.raw_power_dbm, dtype=float)
        if unit == "dBm/Hz":
            if trace.settings.rbw_hz is None:
                continue
            level = level - decibel.power_db(trace.settings.rbw_hz)
        elif unit != "dBm":
            continue
        out.append((name, x, level))
    return out


def status_text(traces, unit):
    if not traces:
        return ""
    stated = next(iter(traces.values())).settings
    if unit == "dBm/Hz" and stated.rbw_hz is None:
        return "Not drawn in dBm/Hz without RBW"
    if not stated.complete:
        return "Overlay only: " + ", ".join(stated.missing) + " not stated"
    fwm, sql = traces.get(FWM), traces.get(SQL)
    if fwm is None or sql is None:
        return "Settings stated"
    if not fwm.record.reference_id:
        return "Not paired: " + comparison_refusal(fwm, sql, traces.get(ELEC),
                                                   pump=traces.get(PUMP))
    fwm_less = " − Pump" if PUMP in traces else (" − Elec." if ELEC in traces else "")
    sql_less = " − Elec." if ELEC in traces else ""
    text = f"FWM{fwm_less} paired with SQL{sql_less}"
    if PUMP not in traces and ELEC in traces:
        text += "; pump scatter still in FWM"
    return text


def _is_single(data):
    first = bytes(data[:4096]).decode("utf-8", "ignore").lstrip("\ufeff").split("\n", 1)[0]
    return POWER_COLUMN in first.lower()


def replace_set(key, files):
    """Read every file first; the set changes only if all of them can be read."""
    entries = []
    for name, data in files:
        if len(data) > MAX_TRACE_BYTES:
            raise TraceImportError(f"{name}: larger than 8 MB")
        try:
            load_sa_csv(data, name=name)
        except TraceImportError as exc:
            raise TraceImportError(f"{name}: {exc}") from exc
        entries.append(dict(name=name, data=bytes(data),
                            kind="single" if _is_single(data) else "set"))
    clear(key)
    st.session_state[_set_key(key)] = dict(
        name=entries[0]["name"] if len(entries) == 1 else f"{len(entries)} files",
        files=entries)
    for index, entry in enumerate(entries):
        if _single(entry):
            st.session_state[_role_key(key, index)] = guess_role(entry["name"])


def clear(key):
    current = st.session_state.pop(_set_key(key), None)
    for index in range(len(current["files"]) if current else 0):
        st.session_state.pop(_role_key(key, index), None)
    for name in SETTING_KEYS:
        st.session_state[key(name)] = None


def render_controls(key, unit):
    """Load a measured set, state its settings, or remove it."""
    with st.expander("Measured traces"):
        counter_key = key("sa_trace_upload_round")
        round_ = int(st.session_state.get(counter_key, 0))
        uploaded = st.file_uploader(
            "Pump, Elec., SQL and FWM: one CSV per trace or one CSV with all four",
            type=("csv",), accept_multiple_files=True,
            key=key(f"sa_trace_upload_{round_}"))
        if uploaded:
            try:
                replace_set(key, [(item.name, item.getvalue()) for item in uploaded])
            except TraceImportError as exc:
                st.error(str(exc))
            else:
                st.session_state[counter_key] = round_ + 1
                st.rerun()
        current = st.session_state.get(_set_key(key))
        if not current:
            return
        for name in SETTING_KEYS:
            st.session_state.setdefault(key(name), None)
        traces, problems = loaded(key)
        points = sorted({t.raw_frequency_hz.size for t in traces.values()})
        st.markdown(f"**{current['name']}** · {', '.join(traces) or 'no trace'} · "
                    f"{'/'.join(str(n) for n in points)} points · {status_text(traces, unit)}")
        for problem in problems:
            st.caption(problem)
        singles = [(i, e) for i, e in enumerate(current["files"]) if _single(e)]
        if singles:
            cols = st.columns(min(len(singles), 4))
            for n, (index, entry) in enumerate(singles):
                cols[n % len(cols)].selectbox(entry["name"], TRACE_NAMES,
                                              key=_role_key(key, index))
        cols = st.columns((1, 1, 1, 0.7))
        cols[0].number_input("RBW [kHz]", min_value=0.001, step=1.0, format="%g",
                             key=key("sa_trace_rbw_khz"))
        cols[1].number_input("VBW [kHz]", min_value=0.000001, step=0.1, format="%g",
                             key=key("sa_trace_vbw_khz"))
        cols[2].number_input("Attenuation [dB]", min_value=0.0, step=1.0, format="%g",
                             key=key("sa_trace_atten_db"))
        cols[3].button("Remove", key=key("sa_trace_remove"), on_click=clear, args=(key,))


__all__ = ["loaded", "overlays", "status_text", "render_controls", "replace_set",
           "clear", "settings", "TRACE_NAMES", "PUMP", "ELEC", "SQL", "FWM"]
