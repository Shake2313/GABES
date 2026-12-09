"""Readout strip, status chips and plot captions (the gabes-ui-design skill, decisions D4, D8).

Pure string builders: Streamlit only receives the finished HTML, so the rules
here are unit-tested without a running app.
"""
import re
import math
from html import escape

from gabes.ui_metrics import partition_metrics, split_metric_value
from gabes_ui.format import display_number, looks_numeric, power_gain_text

MAX_SECONDARY = 4


def scheme_label(title):
    """Compact display name; scheme identity and saved choices stay unchanged."""
    return re.sub(r"\s+\([^()]*\)$", "", str(title))


def present_metrics(metrics, *, scheme_name, raw=None):
    """Display-only qualifications; never rewrite model/export descriptors."""
    items = [dict(m) for m in metrics]
    if scheme_name == "sas" and any(
            m.get("label") == "Sub-Doppler FWHM" and m.get("status") for m in items):
        # The width now carries both checks in its own cell.
        return [m for m in items if m.get("label") not in {"Samples / FWHM", "SAS resolution"}]
    if scheme_name != "fwm":
        return items
    gain_supported = bool((raw or {}).get("claim_gate", {}).get("quantitative_gain_supported"))
    for metric in items:
        if metric.get("label") in {"Squeezing [dB]", "Squeezing Degree [dB]"} and metric.get("delta"):
            note = str(metric.pop("delta"))
            if "physical squeezing unavailable" in note:
                scope = ("Conditional NF" if "conditional passive completion" in note else
                         "NF unavailable" if "passive completion unavailable" in note else
                         "Legacy diagnostic")
                metric["status"] = dict(label="Noise interpretation",
                                        value=f"{scope} · physical squeezing unavailable", help=note, tone="warn")
            else:
                metric["delta"] = note
        atomic_gain = metric.get("label") in {
            "Seed gain G_s", "Conjugate gain G_c", "Atomic probe gain G_s", "Atomic conjugate gain G_c"}
        if not gain_supported and atomic_gain:
            metric["approximate"] = True
            metric["help"] = "Qualitative model estimate; quantitative gain claim unsupported. " + str(metric.get("help") or "")
        if metric.get("quantity") == "power_gain":
            metric["value"] = power_gain_text(metric["numeric_value"], 3 if metric.get("approximate") else 4)
            if metric["value"] == "unavailable":
                metric.pop("approximate", None)
        elif metric.get("quantity") == "intensity_difference_noise_db":
            _present_noise(metric)
        elif not gain_supported and atomic_gain:
            # Older metric descriptors only carry their original rounded text.
            try:
                number = float(metric["value"])
                if math.isfinite(number):
                    metric["value"] = display_number(number, 3)
            except (ValueError, TypeError):
                pass
    return items


def _present_noise(metric):
    label = "Intensity-difference noise [dB]"
    reference = "shot noise"
    if metric.get("status", {}).get("value", "").startswith("Legacy diagnostic"):
        label = "Gain-referred noise diagnostic [dB]"
        reference = "diagnostic 0 dB reference"
    metric["label"] = label
    noise = metric["numeric_value"]
    if noise is None or not math.isfinite(noise):
        metric["value"] = "unavailable"
        return
    if noise == 0:
        level, reading = "0.00", "at"
    else:
        level = f"{noise:+.2g}" if abs(noise) < .005 else f"{noise:+.2f}"
        reading = "above" if noise > 0 else "below"
    metric["value"] = level + " dB"
    scope = metric.get("delta")
    reading = f"{reading} {reference}"
    metric["delta"] = f"{reading} · {scope}" if scope else reading

# Older scheme records carry only text. New records may declare a semantic tone.
_STATUS_TONES = ("neutral", "ok", "warn", "danger")
_CAVEAT = re.compile(r"limited|required|unavailable|unresolved|invalid|fail|warn|not ", re.I)
_LEADING_SYMBOLS = re.compile(r"^[^\w(]+", re.U)


def partition_readout(metrics, hero_count=2, max_secondary=MAX_SECONDARY):
    """Split scheme metrics into (heroes, secondary, statuses, overflow).

    Implements the P4 readout contract (D5):
    - Status metrics (`kind="status"`) never occupy a value cell; if a status
      declares `attach_to="<target label>"` matching a value metric, it attaches
      to that value cell instead of the standalone status cell.
    - Value metrics tagged `tier="detail"` go directly to `overflow` ("All
      metrics" popover, reachable in one click) rather than crowding the strip.
    - Remaining values split into `heroes` (via `partition_metrics`), up to
      `max_secondary` secondary cells, and `overflow`.
    """
    items = list(metrics)
    raw_statuses = [m for m in items if str(m.get("kind")).lower() == "status"]
    values = [dict(m) for m in items if str(m.get("kind")).lower() != "status"]

    by_label = {str(m.get("label", "")): m for m in values}
    statuses = []
    for st in raw_statuses:
        target_label = st.get("attach_to")
        target = by_label.get(str(target_label)) if target_label else None
        if target is not None:
            existing = target.get("status")
            if existing is None or existing.get("label") != st.get("label") or existing.get("value") != st.get("value"):
                attached = list(target.get("attached_statuses") or ())
                attached.append(st)
                target["attached_statuses"] = attached
        else:
            statuses.append(st)

    strip_values = [m for m in values if str(m.get("tier") or "").lower() != "detail"]
    detail_values = [m for m in values if str(m.get("tier") or "").lower() == "detail"]
    heroes, rest = partition_metrics(strip_values, hero_count=hero_count)
    return heroes, rest[:max_secondary], statuses, rest[max_secondary:] + detail_values


def _value_html(metric):
    value = str(metric.get("value", ""))
    number, unit = split_metric_value(value, kind=metric.get("kind"))
    num_class = " g-num" if looks_numeric(value) else ""
    unit_html = f"<span class='g-unit'>{escape(unit)}</span>" if unit else ""
    approx = "<span class='g-estimate' aria-label='approximate'>≈ </span>" if metric.get("approximate") else ""
    return f"<div class='g-cell-value{num_class}'>{approx}{escape(number)}{unit_html}</div>"


def _cell_html(metric, role, *, preserve_text=False):
    label = str(metric.get("label", ""))
    if preserve_text:
        label = escape(label)
        value = str(metric.get("value", ""))
        number_class = " g-num" if looks_numeric(value) else ""
        value_html = f"<div class='g-cell-value{number_class}'>{escape(value)}</div>"
    else:
        _, unit = split_metric_value(metric.get("value", ""), kind=metric.get("kind"))
        if unit:
            label = re.sub(r"\s*\[" + re.escape(unit) + r"\]$", "", label)
        label = caption_html(label)
        value_html = _value_html(metric)
    title = escape(str(metric.get("help") or ""), quote=True)
    delta = metric.get("delta")
    sub = f"<div class='g-cell-sub'>{escape(str(delta))}</div>" if delta is not None else ""
    if metric.get("status"):
        sub += f"<div class='g-cell-status'>{_chip_html(metric['status'])}</div>"
    for extra_status in metric.get("attached_statuses") or ():
        sub += f"<div class='g-cell-status'>{_chip_html(extra_status)}</div>"
    return (f"<div class='g-cell g-cell--{role}' title='{title}'>"
            f"<div class='g-cell-label'>{label}</div>{value_html}{sub}</div>")


def status_tone(value, tone=None):
    if tone in _STATUS_TONES:
        return tone
    return "warn" if _CAVEAT.search(str(value)) else "neutral"


def _chip_html(metric):
    label = str(metric.get("label", ""))
    value = str(metric.get("value", ""))
    tip = f"{label} — {metric.get('help')}" if metric.get("help") else label
    return (f"<span class='g-chip g-chip--{status_tone(value, metric.get('tone'))}' title='{escape(tip, quote=True)}' "
            f"aria-label='{escape(f'{label}: {value}', quote=True)}'>{escape(value)}</span>")


def magneto_status_summary(statuses):
    """One quiet model qualifier; actionable numerical/input problems stand out."""
    # Explicit problems take priority even if their wording is new or localized.
    for tone in ("danger", "warn"):
        for metric in statuses:
            if metric.get("tone") == tone:
                return str(metric.get("value") or metric["label"]), tone
    by_label = {str(m.get("label", "")): str(m.get("value", "")) for m in statuses
                if m.get("tone") not in _STATUS_TONES}
    if "invalid" in by_label.get("Status", "").lower():
        return "Check transition", "warn"
    if "failed" in by_label.get("Atomic solver", "").lower():
        return "Check atomic solve", "warn"
    optimum = by_label.get("Optimum status", "")
    if "no valid sensitivity" in optimum:
        return "Check sensitivity", "warn"
    if "scan edge" in optimum:
        return "Expand optical scan", "warn"
    if "exceeds tested" in by_label.get("Signal linearity", ""):
        return "Reduce field signal", "warn"
    rotation = by_label.get("Rotation readout status", "")
    if "unsupported" in rotation or "undefined" in rotation:
        return "Check polarization", "warn"
    grid_states = [by_label.get(label, "") for label in ("Width status", "Slope status")]
    if "physical zero outside scan" in grid_states:
        return "Check field range", "warn"
    if any(state and state != "sample-grid consistent" for state in grid_states):
        return "Check resolution", "warn"
    if any(by_label.get(label) == "unavailable" for label in ("Peak shot-noise SNR", "Shot noise RMS")):
        return "Check detection", "warn"
    if "OD >" in by_label.get("Propagation scope", ""):
        return "Check propagation", "warn"
    if "requires full-OBE validation" in by_label.get("Optical excitation", ""):
        return "Check model range", "warn"
    return "Model estimate", "neutral"


def _compact_magneto_status_html(statuses):
    label, tone = magneto_status_summary(statuses)
    rows = []
    for metric in statuses:
        heading = escape(str(metric.get("label", "")))
        value = escape(str(metric.get("value", "")))
        help_text = str(metric.get("help") or "")
        note = f"<p>{escape(help_text)}</p>" if help_text else ""
        rows.append(f"<div><dt>{heading}</dt><dd>{value}{note}</dd></div>")
    symbol = "!" if tone in ("warn", "danger") else "i"
    return (
        f"<div class='g-cell g-cell--model'><details class='g-model-status g-model-status--{tone}'>"
        f"<summary title='Open numerical checks, experimental validation and model assumptions'>"
        f"<span class='g-model-status-icon' aria-hidden='true'>{symbol}</span>"
        f"{escape(label)}<span class='g-model-status-chevron' aria-hidden='true'>⌄</span></summary>"
        "<div class='g-model-status-body'><p class='g-model-status-intro'>"
        "Conditional model; absolute signal levels are not experimentally validated.</p>"
        f"<dl>{''.join(rows)}</dl></div></details></div>"
    )


def strip_html(heroes, secondary, statuses, *, compact_statuses=False,
               preserve_text=False):
    """Readout cells with optional verbatim labels and preformatted values."""
    cells = [_cell_html(m, "hero", preserve_text=preserve_text) for m in heroes]
    cells += [_cell_html(m, "secondary", preserve_text=preserve_text) for m in secondary]
    if statuses:
        if compact_statuses:
            cells.append(_compact_magneto_status_html(statuses))
        else:
            chips = "".join(_chip_html(m) for m in statuses)
            cells.append(f"<div class='g-cell g-cell--status'>{chips}</div>")
    return f"<section class='g-strip' aria-label='Key results'>{''.join(cells)}</section>"


def metrics_table_markdown(metrics):
    """Every metric with its help text, for the "all metrics" popover."""
    rows = ["| Metric | Value | Note |", "|---|---|---|"]
    for m in metrics:
        status = m.get("status") or {}
        note = " ".join(str(x) for x in (
            m.get("delta"),
            status.get("value"),
            (f"[{m['evidence']}]" if m.get("evidence") else None),
            m.get("help"),
        ) if x)
        cells = (str(m.get("label", "")), str(m.get("value", "")), note)
        rows.append("| " + " | ".join(c.replace("|", "\\|").replace("\n", " ") for c in cells) + " |")
    return "\n".join(rows)


def clean_choice_label(label):
    """Drop leading emoji/symbols a scheme put in a choice label ("🕳️ EIT dip" → "EIT dip")."""
    text = _LEADING_SYMBOLS.sub("", str(label)).strip()
    return text or str(label)


# Matplotlib titles stay ASCII (mathtext layout lock); the HTML caption can
# show the physics symbols they spell out.
_CAPTION_RULES = [
    (re.compile(r"\bOmega_(\w+)"), r"Ω<sub>\1</sub>"),
    (re.compile(r"\bOmega\b"), "Ω"),
    (re.compile(r"\bDelta\b"), "Δ"),
    (re.compile(r"\bdelta\b"), "δ"),
    (re.compile(r"\bGamma\b"), "Γ"),
    (re.compile(r"\bgamma\b"), "γ"),
    (re.compile(r"\b(?:eta|η)_(\w+)"), r"η<sub>\1</sub>"),
    (re.compile(r"\bG_(\w+)"), r"G<sub>\1</sub>"),
    (re.compile(r"\beta\b"), "η"),
    (re.compile(r"(\d)\s?uW\b"), r"\1 µW"),
    (re.compile(r"(\d)\s?uT\b"), r"\1 µT"),
    (re.compile(r"(\d)\s?deg\b"), r"\1°"),
    (re.compile(r"(\d) C\b"), r"\1 °C"),
    (re.compile(r"\^2\b"), "²"),
    (re.compile(r"-&gt;"), "→"),
    (re.compile(r"\s{2,}"), " "),
]


def caption_html(title):
    """Escaped, symbol-restored caption text for a figure title ("" if none)."""
    text = escape(" ".join(str(title or "").split()))
    for pattern, repl in _CAPTION_RULES:
        text = pattern.sub(repl, text)
    return text
