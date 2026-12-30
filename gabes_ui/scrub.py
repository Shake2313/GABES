"""ScrubField — the precise numeric knob (the gabes-ui-design skill, decision D3).

One row per knob: the label expands its help on demand, the value is a
spinbutton you can drag, type into or step with the keyboard, and a 3 px track
underneath gives the coarse sweep a slider used to give.

Division of labour: the browser owns the gesture and the Python side owns the
number. A typed entry travels as raw text and `gabes_ui.units` parses it, so
unit handling has one implementation and one test suite. Anything the runtime
cannot mount (an older Streamlit, or `AppTest`, which stubs the component
manager) falls back to `st.slider` with the same session-state key.
"""
import contextlib
import json
import logging
from html import escape

import streamlit as st

from gabes_ui.component_runtime import (
    component_mount_failed, record_component_mount_failure)
from gabes_ui.units import clamp, decimals_for, display_text, parse_entry

NOTE_SUFFIX = "__scrub_note"

_LOG = logging.getLogger(__name__)


def state_key(key):
    """Widget key for the component instance behind the knob ``key``.

    Streamlit reserves ``__`` inside a bidirectional component's id, and every
    knob key already contains one (``scheme__param``), so it is folded out.
    """
    return "scrub-" + key.replace("__", "-")


_HTML = """<div class="sf">
  <div class="sf-head">
    <span class="sf-plain-label sf-label-text" hidden></span>
    <button type="button" class="sf-label sf-label-text" aria-controls="sf-help"></button>
    <button class="sf-reset" type="button" hidden></button>
    <span class="sf-value" role="spinbutton" tabindex="0"><span
      class="sf-num"></span><span class="sf-unit"></span></span>
    <input class="sf-input" type="text" inputmode="decimal" autocomplete="off"
           spellcheck="false" hidden>
  </div>
  <div class="sf-rail">
    <span class="sf-end sf-end-l"></span>
    <span class="sf-track"><span class="sf-fill"></span><span class="sf-knob"></span></span>
    <span class="sf-end sf-end-r"></span>
  </div>
  <div class="sf-note" role="status" hidden></div>
  <span class="sf-help" id="sf-help" hidden></span>
</div>"""

_CSS = """
.sf{font:400 .8rem/1.3 var(--g-font-sans,sans-serif);color:var(--g-ink-2);
  padding:.18rem 0 .1rem;}
.sf-head{display:flex;align-items:baseline;gap:.35rem;}
.sf-label-text{flex:1 1 auto;min-width:0;color:var(--g-ink-3);font:inherit;
  text-align:left;border:0;background:none;padding:0;opacity:1;
  overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}
.sf-label{cursor:pointer;}
.sf-label::before{content:"▸";margin-right:.25em;}
.sf-label[aria-expanded="true"]::before{content:"▾";}
.sf-label:focus-visible{outline:2px solid var(--g-accent-ink);outline-offset:1px;}
.sf-value{flex:0 0 auto;display:inline-flex;align-items:baseline;gap:.15rem;
  font:500 .82rem/1.3 var(--g-font-mono,monospace);color:var(--g-ink);
  padding:0 .2rem;border-radius:4px;cursor:ew-resize;touch-action:none;
  user-select:none;-webkit-user-select:none;white-space:nowrap;}
.sf-value:hover{background:var(--g-fill-soft);}
.sf [hidden]{display:none!important;}
.sf-value:focus-visible{outline:2px solid var(--g-accent);outline-offset:1px;}
.sf-unit{font-size:.72rem;color:var(--g-muted);}
.sf-input{flex:0 0 7.5rem;width:7.5rem;box-sizing:border-box;
  font:500 .82rem/1.3 var(--g-font-mono,monospace);color:var(--g-ink);
  text-align:right;padding:.1rem .3rem;border:1px solid var(--g-accent);
  border-radius:4px;background:var(--g-surface);}
.sf-input:focus{outline:none;}
.sf-reset{flex:0 0 auto;width:24px;height:24px;padding:0;margin:0;border:0;
  border-radius:50%;background:transparent;cursor:pointer;position:relative;
  align-self:center;}
.sf-reset::before{content:"";position:absolute;inset:8px;border-radius:50%;
  background:var(--g-accent);}
.sf-reset:hover,.sf-reset:focus-visible{background:var(--g-fill-soft);}
.sf-reset:focus-visible{outline:2px solid var(--g-accent);outline-offset:1px;}
.sf-rail{display:flex;align-items:center;gap:.35rem;height:12px;}
.sf-end{flex:0 0 auto;font-size:.65rem;line-height:1;color:var(--g-muted);
  white-space:nowrap;}
.sf-end:empty{display:none;}
.sf-track{position:relative;flex:1 1 auto;height:3px;border-radius:2px;
  background:var(--g-line);cursor:pointer;touch-action:none;}
.sf-fill{position:absolute;left:0;top:0;height:100%;border-radius:2px;
  background:var(--g-line-strong);}
.sf-knob{position:absolute;top:50%;width:9px;height:9px;border-radius:50%;
  background:var(--g-accent);transform:translate(-50%,-50%);}
.sf.is-dragging .sf-knob{box-shadow:0 0 0 4px var(--g-accent-soft);}
.sf.no-range .sf-rail{display:none;}
.sf-note{font-size:.7rem;line-height:1.3;color:var(--g-warn-ink);
  padding-top:.1rem;}
.sf-help{display:block;padding-top:.25rem;color:var(--g-muted);overflow-wrap:anywhere;}
@media (pointer:coarse){
  .sf-label{min-height:24px;}
  .sf-value{padding:.25rem .35rem;}
  .sf-rail{height:22px;}
  .sf-knob{width:14px;height:14px;}
}
"""

_JS = r"""
// Streamlit can replace a component's HTML while a response is arriving.
// Keep unfinished input on its component key, independently of that HTML.
const interactions = new Map();

export function scrubStateForComponent(key, data) {
  const state = interactions.get(key) || { seq: 0, editing: false };
  state.seq = Math.max(state.seq, data.ack || 0);
  if (state.pending && (data.ack || 0) >= state.pending) state.pending = 0;
  interactions.set(key, state);
  return state;
}

export default function (component) {
  const { parentElement, data, setStateValue } = component;
  const root = parentElement.querySelector(".sf");
  if (!root) return;
  const q = (c) => root.querySelector(c);
  const el = {
    label: q(".sf-label"), plainLabel: q(".sf-plain-label"), value: q(".sf-value"), num: q(".sf-num"),
    unit: q(".sf-unit"), input: q(".sf-input"), reset: q(".sf-reset"),
    track: q(".sf-track"), fill: q(".sf-fill"), knob: q(".sf-knob"),
    endL: q(".sf-end-l"), endR: q(".sf-end-r"), note: q(".sf-note"),
    help: q(".sf-help"),
  };
  const S = scrubStateForComponent(component.key, data);
  S.cleanup?.();
  clearTimeout(S.retireTimer);
  S.root = root;
  root._sf = S;
  const min = data.min, max = data.max, step = data.step || 0;
  const span = (min != null && max != null) ? max - min : 0;
  const hasRange = span > 0;
  root.classList.toggle("no-range", !hasRange);

  const tidy = (v) => Number(v.toFixed(12));
  const snap = (v) => {
    if (!step) return tidy(v);
    const base = min != null ? min : 0;
    return tidy(base + Math.round((v - base) / step) * step);
  };
  const bound = (v) => {
    if (min != null && v < min) v = min;
    if (max != null && v > max) v = max;
    return tidy(v);
  };
  const show = (v) => {
    const formatted = data.decimals > 0 ? v.toFixed(data.decimals) : String(tidy(v));
    return Number(formatted) === v ? formatted : String(v);
  };

  // `text` comes from Python, which spells out a typed value finer than the
  // format (1.234567 under "%.2f"); a value the browser just moved is on the
  // step grid, so the format is exact for it.
  function paint(v, text) {
    S.shown = v;
    const shown = text ?? show(v);
    if (!S.editing) el.num.textContent = shown;
    el.value.setAttribute("aria-valuenow", String(v));
    el.value.setAttribute("aria-valuetext", shown + (data.unit ? " " + data.unit : ""));
    if (hasRange) {
      const pct = Math.max(0, Math.min(1, (v - min) / span)) * 100;
      el.fill.style.width = pct + "%";
      el.knob.style.left = pct + "%";
    }
    el.reset.hidden = data.default == null || v === data.default;
  }

  function send(payload) {
    clearTimeout(S.keyTimer);
    S.keyDeadline = 0;
    if (data.previewKey) {
      const detail = {key: data.previewKey, value: payload.v, commit: true, handled: false};
      if (typeof payload.v === 'number') {
        window.dispatchEvent(new CustomEvent('gabes-preview', {detail}));
        if (detail.handled) return;
      } else {
        window.dispatchEvent(new CustomEvent('gabes-preview', {
          detail: {key: data.previewKey, discard: true}
        }));
      }
    }
    window.dispatchEvent(new CustomEvent('gabes-input-commit'));
    const intent = window.__gabesInputIntent = Math.max(
      (window.__gabesInputIntent || 0) + 1, Date.now());
    // A JSON string, not an object: the sequence number makes two identical
    // gestures two distinct values, so neither is swallowed as "no change".
    S.seq += 1;
    S.pending = S.seq;
    setStateValue("value", JSON.stringify(Object.assign({ n: S.seq, intent }, payload)));
  }
  function stream(v) {           // navigate-only knobs follow the drag
    if (data.previewKey) {
      window.dispatchEvent(new CustomEvent("gabes-preview", {
        detail: { key: data.previewKey, value: v }
      }));
      return; // Browser-local preview; pointer-up sends the only Python update.
    }
    // Keep all other controls local during a gesture. Even navigate-only
    // values can rebuild expensive observables/figures; release commits once.
  }

  el.label.textContent = data.label || "";
  el.label.hidden = !data.help;
  el.plainLabel.hidden = !!data.help;
  el.plainLabel.textContent = data.label || "";
  el.help.textContent = data.help || "";
  el.help.hidden = !data.help || !S.helpOpen;
  if (data.help) {
    el.label.title = data.help;
    el.label.setAttribute("aria-label", "Help for " + data.label);
    el.label.setAttribute("aria-expanded", String(!el.help.hidden));
    el.label.onclick = () => {
      S.helpOpen = el.help.hidden;
      el.help.hidden = !S.helpOpen;
      el.label.setAttribute("aria-expanded", String(S.helpOpen));
    };
    el.value.setAttribute("aria-describedby", "sf-help");
    el.input.setAttribute("aria-describedby", "sf-help");
  } else {
    el.label.removeAttribute("aria-label");
    el.label.removeAttribute("aria-expanded");
    el.label.onclick = null;
    S.helpOpen = false;
    // A label too long for the rail is clipped; hovering must still reveal it.
    const clipped = el.plainLabel.scrollWidth > el.plainLabel.clientWidth + 1;
    if (clipped) el.plainLabel.title = data.label || "";
    else el.plainLabel.removeAttribute("title");
    el.value.removeAttribute("aria-describedby");
    el.input.removeAttribute("aria-describedby");
  }
  el.unit.textContent = data.unit || "";
  el.endL.textContent = (data.ends && data.ends[0]) || "";
  el.endR.textContent = (data.ends && data.ends[1]) || "";
  const controlName = data.label + (data.unit ? ", " + data.unit : "");
  el.value.setAttribute("aria-label", controlName);
  el.input.setAttribute("aria-label", controlName);
  if (min != null) el.value.setAttribute("aria-valuemin", String(min));
  if (max != null) el.value.setAttribute("aria-valuemax", String(max));
  el.reset.title = "Reset " + data.label + " to " + (data.defaultText || "default")
    + (data.unit ? " " + data.unit : "");
  el.reset.setAttribute("aria-label", el.reset.title);
  el.note.textContent = data.note || "";
  el.note.hidden = !data.note;
  if (!(S.drag || S.track || S.editing || S.pending || S.previewPending || S.keyDeadline)) {
    paint(data.value, data.text);
  } else {
    paint(S.shown ?? data.value);
  }
  root.classList.toggle("is-dragging", !!(S.drag || S.track));

  // ---- typing ---------------------------------------------------------
  function beginEdit() {
    if (S.keyDeadline) send({ v: S.shown });
    S.editing = true;
    S.editStartText = el.num.textContent;
    S.draft = S.editStartText;
    el.input.value = S.draft;
    el.value.hidden = true;
    el.input.hidden = false;
    el.input.focus();
    el.input.select();
  }
  function endEdit(commit, returnFocus = false) {
    if (!S.editing) return;
    S.editing = false;
    el.input.hidden = true;
    el.value.hidden = false;
    S.draft = el.input.value;
    if (returnFocus) el.value.focus({ preventScroll: true });
    if (commit && S.draft !== S.editStartText) {
      send({ t: S.draft });
    } else {
      const current = commit ? S.shown : data.value;
      paint(current, current === data.value ? data.text : undefined);
    }
  }
  const saveDraft = () => {
    S.draft = el.input.value;
    S.selection = [el.input.selectionStart, el.input.selectionEnd];
  };
  el.input.oninput = saveDraft;
  el.input.onselect = saveDraft;
  el.input.onkeydown = (e) => {
    if (e.key === "Enter") { e.preventDefault(); endEdit(true, true); }
    else if (e.key === "Escape") { e.preventDefault(); endEdit(false, true); }
  };
  el.input.onblur = () => {
    // Removing HTML is not the user's request to commit an unfinished draft.
    if (!root.isConnected) { saveDraft(); return; }
    endEdit(true);
  };
  el.value.hidden = S.editing;
  el.input.hidden = !S.editing;
  if (S.editing) {
    el.input.value = S.draft ?? "";
    queueMicrotask(() => {
      if (S.root !== root || !root.isConnected || !S.editing) return;
      el.input.focus({ preventScroll: true });
      if (S.selection) el.input.setSelectionRange(...S.selection);
    });
  }

  // ---- dragging -------------------------------------------------------
  function fromTrack(clientX) {
    const r = S.track || el.track.getBoundingClientRect();
    if (!r.width || !hasRange) return S.shown;
    return bound(snap(min + ((clientX - r.left) / r.width) * span));
  }
  el.value.onpointerdown = (e) => {
    if (S.editing || e.button !== 0) return;
    e.preventDefault();
    el.value.setPointerCapture(e.pointerId);
    S.drag = { x: e.clientX, v: S.shown, moved: false, pointerId: e.pointerId };
    root.classList.add("is-dragging");
  };
  function moveValue(e) {
    const d = S.drag;
    if (!d) return;
    const dx = e.clientX - d.x;
    if (!d.moved && Math.abs(dx) < 3) return;
    d.moved = true;
    let per = hasRange ? Math.max(step || 0, span / 400) : (step || 1);
    if (e.shiftKey) per = Math.max(per * 0.1, step ? step : per * 0.1);
    const v = bound(snap(d.v + dx * per));
    paint(v);
    stream(v);
  }
  function releaseValue(e) {
    moveValue(e);
    const d = S.drag;
    S.drag = null;
    root.classList.remove("is-dragging");
    if (el.value.hasPointerCapture(e.pointerId)) el.value.releasePointerCapture(e.pointerId);
    if (!d) return;
    if (!d.moved) beginEdit();
    else if (S.shown !== d.v) send({ v: S.shown });
  }
  function cancelPreview() {
    paint(data.value, data.text);
    if (data.previewKey) {
      window.dispatchEvent(new CustomEvent("gabes-preview", {
        detail: { key: data.previewKey, value: data.value, cancel: true }
      }));
    }
  }
  el.track.onpointerdown = (e) => {
    if (!hasRange || e.button !== 0) return;
    e.preventDefault();
    el.track.setPointerCapture(e.pointerId);
    const r = el.track.getBoundingClientRect();
    S.track = { v: S.shown, pointerId: e.pointerId, left: r.left, width: r.width };
    root.classList.add("is-dragging");
    const v = fromTrack(e.clientX);
    paint(v);
    stream(v);
  };
  function moveTrack(e) {
    if (!S.track) return;
    const v = fromTrack(e.clientX);
    paint(v);
    stream(v);
  }
  function releaseTrack(e) {
    moveTrack(e);
    const t = S.track;
    S.track = null;
    root.classList.remove("is-dragging");
    if (el.track.hasPointerCapture(e.pointerId)) el.track.releasePointerCapture(e.pointerId);
    if (t && S.shown !== t.v) send({ v: S.shown });
  }
  // Pointer capture belongs to the old HTML after a remount. Window handlers
  // continue the same gesture and deliver its release to the current render.
  const onMove = e => {
    if (S.drag?.pointerId === e.pointerId) moveValue(e);
    if (S.track?.pointerId === e.pointerId) moveTrack(e);
  };
  const onUp = e => {
    if (S.drag?.pointerId === e.pointerId) releaseValue(e);
    if (S.track?.pointerId === e.pointerId) releaseTrack(e);
  };
  const onCancel = e => {
    if ((S.drag || S.track)?.pointerId !== e.pointerId) return;
    S.drag = null; S.track = null;
    root.classList.remove("is-dragging"); cancelPreview();
  };
  window.addEventListener("pointermove", onMove);
  window.addEventListener("pointerup", onUp);
  window.addEventListener("pointercancel", onCancel);

  // ---- keyboard -------------------------------------------------------
  el.value.onkeydown = (e) => {
    if (S.editing) return;
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); beginEdit(); return; }
    const unit = (step || (hasRange ? span / 100 : 1)) * (e.shiftKey ? 0.1 : 1);
    let v = null;
    if (e.key === "ArrowUp" || e.key === "ArrowRight") v = S.shown + unit;
    else if (e.key === "ArrowDown" || e.key === "ArrowLeft") v = S.shown - unit;
    else if (e.key === "PageUp") v = S.shown + unit * 10;
    else if (e.key === "PageDown") v = S.shown - unit * 10;
    else if (e.key === "Home" && min != null) v = min;
    else if (e.key === "End" && max != null) v = max;
    else return;
    e.preventDefault();
    paint(bound(tidy(v)));
    if (data.previewKey) stream(S.shown);
    clearTimeout(S.keyTimer);            // a key repeat is one gesture
    S.keyDeadline = Date.now() + 160;
    S.keyTimer = setTimeout(() => send({ v: S.shown }), 160);
  };

  el.reset.onclick = (e) => {
    e.preventDefault();
    el.value.focus({ preventScroll: true });
    send({ r: true });
  };
  const onPlot = e => {
    if (!data.previewKey || e.detail?.eventKey !== data.previewKey) return;
    S.previewOwner = e.detail.owner;
    S.previewPending = e.detail.phase !== "ready";
    const value = e.detail.values?.tpd;
    if (Number.isFinite(value) && !(S.editing || S.drag || S.track || S.pending || S.keyDeadline))
      paint(value, value === data.value ? data.text : undefined);
  };
  window.addEventListener("gabes-plot-status", onPlot);
  const app = data.previewKey ? document.querySelector('[data-testid="stApp"]') : null;
  const observer = app ? new MutationObserver(() => {
    if (app.getAttribute("data-test-script-state") === "running") return;
    if (S.previewOwner && !S.previewOwner.isConnected) {
      S.previewPending = false;
      if (!(S.editing || S.drag || S.track || S.pending || S.keyDeadline)) paint(data.value, data.text);
    }
  }) : null;
  observer?.observe(app, {attributes:true, attributeFilter:["data-test-script-state"]});
  if (S.keyDeadline) {
    S.keyTimer = setTimeout(() => send({ v: S.shown }), Math.max(0, S.keyDeadline - Date.now()));
  }
  let attached = true;
  const cleanup = () => {
    if (!attached) return;
    attached = false;
    if (S.editing) saveDraft();
    clearTimeout(S.keyTimer);
    observer?.disconnect();
    window.removeEventListener("gabes-plot-status", onPlot);
    window.removeEventListener("pointermove", onMove);
    window.removeEventListener("pointerup", onUp);
    window.removeEventListener("pointercancel", onCancel);
    for (const element of [el.input, el.value, el.track, el.reset]) {
      for (const name of ["oninput", "onselect", "onkeydown", "onblur", "onpointerdown", "onclick"])
        element[name] = null;
    }
  };
  S.cleanup = cleanup;
  return () => {
    cleanup();
    // A replacement render reclaims this state immediately. True removals
    // retire drafts and gestures, so returning to a hidden control is fresh.
    S.retireTimer = setTimeout(() => {
      if (S.root === root && !root.isConnected && interactions.get(component.key) === S)
        interactions.delete(component.key);
    }, 100);
  };
}
"""

try:
    _COMPONENT = st.components.v2.component(
        "gabes_scrub", html=_HTML, css=_CSS, js=_JS)
except Exception:                                       # pragma: no cover
    _COMPONENT = None

# Process-wide only when the component cannot be built at all (old runtime);
# a mount failure is recorded per session (DAG R19a).
_MOUNTABLE = _COMPONENT is not None
COMPONENT_NAME = "gabes_scrub"


def available():
    """False when the component is missing, or its mount failed in this session."""
    return _MOUNTABLE and not component_mount_failed(COMPONENT_NAME)


def _within(container):
    """`with` context for a container that may be the `st` module itself."""
    if container is None or container is st:
        return contextlib.nullcontext()
    return container


def decode_gesture(raw):
    """One gesture as the component sends it, or None if there is nothing to do.

    ``{"n": seq}`` plus either ``v`` (a number the browser already snapped),
    ``t`` (text the person typed) or ``r`` (reset to the default).
    """
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:                              # pragma: no cover
            return None
    return raw if isinstance(raw, dict) else None


def resolve_gesture(payload, *, unit, vmin, vmax, integer, default, named_inputs=None):
    """What one gesture means for the knob: ``(value, note)``.

    ``value`` is None when the entry could not be trusted — the knob keeps
    what it had and ``note`` says why. A note without a refusal (a clamp)
    still moves the knob.
    """
    if not isinstance(payload, dict):
        return None, None
    if payload.get("r"):
        value = default
    elif "t" in payload:
        text = payload.get("t") or ""
        convert = None
        if named_inputs and "=" in text:
            name, text = text.split("=", 1)
            convert = named_inputs.get(name.strip().casefold())
            if convert is None:
                return None, "unknown input name"
        value, error = parse_entry(text, unit)
        if error:
            return None, error
        if convert:
            try:
                value = convert(value)
            except ValueError as exc:
                return None, str(exc)
            if not vmin <= value <= vmax:
                return None, f"outside {vmin:g} to {vmax:g} {unit}"
    else:
        try:
            value = float(payload.get("v"))
        except (TypeError, ValueError):                 # pragma: no cover
            return None, None
    if value is None:                                   # pragma: no cover
        return None, None
    value, note = clamp(value, vmin, vmax)
    if integer:
        value = int(round(value))
    return value, note


def _commit(key, comp_key, unit, vmin, vmax, integer, default, on_change,
            from_display=None, named_inputs=None):
    """Turn one gesture into the knob's value. Runs before the script rerun."""
    state = st.session_state.get(comp_key)
    raw = None
    if state is not None:
        try:
            raw = state["value"]
        except (KeyError, TypeError):                   # pragma: no cover
            raw = None
    payload = decode_gesture(raw)
    if payload is None:
        return
    sequence = payload.get("n")
    ack_key = comp_key + "-ack"
    if isinstance(sequence, int):
        if sequence <= st.session_state.get(ack_key, 0):
            return
        st.session_state[ack_key] = sequence
    intent = payload.get("intent")
    if isinstance(intent, int) and not isinstance(intent, bool):
        intent_key = key + "-input-intent"
        if intent < st.session_state.get(intent_key, 0):
            return
        st.session_state[intent_key] = intent
    value, note = resolve_gesture(payload, unit=unit, vmin=vmin, vmax=vmax,
                                  integer=integer, default=default, named_inputs=named_inputs)
    if value is None:
        if note:
            st.session_state[key + NOTE_SUFFIX] = note
        return
    st.session_state[key] = from_display(value) if from_display else value
    st.session_state[key + NOTE_SUFFIX] = note or ""
    if on_change is not None:
        on_change()


def _fallback(container, key, label, unit, vmin, vmax, step, fmt, help_, endpoints,
              on_change):
    """The plain slider, for runtimes that cannot mount the component."""
    shown = label + (f"  [{unit}]" if unit else "")
    kwargs = {"format": fmt} if fmt else {}
    value = container.slider(shown, vmin, vmax, step=step, key=key, help=help_,
                             on_change=on_change, **kwargs)
    if endpoints:
        left, right = endpoints
        container.markdown(
            "<div class='gabes-endpoints'>"
            f"<span>{escape(str(left))}</span><span>{escape(str(right))}</span></div>",
            unsafe_allow_html=True)
    return value


def scrub_field(container, *, key, label, value, vmin, vmax, step, unit="",
                default=None, fmt=None, help=None, endpoints=None, live=False,
                integer=False, on_change=None, preview_key=None, coordinate=None, named_inputs=None):
    """Render one precise numeric knob and return its value.

    `st.session_state[key]` is the value — a plain entry, not widget state, so
    presets and default sets write to it and a knob that stops being rendered
    keeps what it had.
    """
    if key not in st.session_state:
        st.session_state[key] = value
    current = st.session_state[key]
    # The scheme owns the coordinate and the display range. Only committed
    # values go back into the session coordinate used by saved presets.
    from_display = None
    if coordinate:
        to_display, from_display = coordinate
        current, default = to_display(current), to_display(default)

    def fallback():
        if not from_display:
            return _fallback(container, key, label, unit, vmin, vmax, step, fmt, help,
                             endpoints, on_change)
        widget_key = key + "-display"
        st.session_state[widget_key] = current

        def changed():
            st.session_state[key] = from_display(st.session_state[widget_key])
            if on_change:
                on_change()

        _fallback(container, widget_key, label, unit, vmin, vmax, step, fmt, help,
                  endpoints, changed)
        return st.session_state[key]

    if not available():
        return fallback()
    # Read and clear: a notice explains the gesture that just happened, and
    # would be stale by the next one.
    note = st.session_state.pop(key + NOTE_SUFFIX, "") or ""
    data = {
        "label": label,
        "unit": unit or "",
        "value": current,
        "text": display_text(current, fmt),
        "min": vmin,
        "max": vmax,
        "step": step,
        "decimals": decimals_for(fmt),
        "default": default,
        "defaultText": display_text(default, fmt),
        "help": help or "",
        "ends": list(endpoints) if endpoints else None,
        "live": bool(live),
        "previewKey": preview_key,
        "note": note,
        "ack": st.session_state.get(state_key(key) + "-ack", 0),
    }
    comp_key = state_key(key)
    try:
        with _within(container):
            _COMPONENT(
                key=comp_key,
                data=data,
                default={"value": None},
                width="stretch",
                on_value_change=lambda: _commit(
                    key, comp_key, unit, vmin, vmax, integer, default,
                    on_change, from_display, named_inputs),
            )
    except Exception as error:
        # The failure settles it for this session only (AppTest stubs the
        # component manager for its own session); other sessions keep the
        # component. The exception is recorded and logged, not swallowed.
        record_component_mount_failure(COMPONENT_NAME, error, logger=_LOG)
        return fallback()
    return st.session_state[key]
