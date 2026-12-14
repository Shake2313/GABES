"""Number-display rules for controls and readouts (the gabes-ui-design skill, decisions D4, D7, D22)."""
import math
import re

_MAX_DECIMALS = 6
_DEFAULT_EXTRA = 2
_DISPLAY_SIG_FIGS = 4
_NUMERIC_TEXT = re.compile(r"^\s*[+\-−]?(?:\d|\.\d)")
_SUPERSCRIPTS = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def atom_label(atom, isotope):
    """Join a mass number to its symbol. Keep mixture names as qualifiers."""
    mass = str(isotope) if isotope and isotope != atom else ""
    if mass.isdecimal() and atom:
        return mass.translate(_SUPERSCRIPTS) + atom
    return " ".join(str(word) for word in (mass, atom) if word)


def normalize_zero(value):
    """Normalize negative zero (-0.0) to +0.0 without altering small nonzero numbers (D22 R4)."""
    if value is None or not math.isfinite(value):
        return value
    return 0.0 if value == 0.0 else float(value)


def display_number(value, digits=_DISPLAY_SIG_FIGS):
    """Format a displayed numeric value to ``digits`` significant figures with -0 -> 0 (D22 R4).

    Display-only helper; JSON/CSV export and copy paths must keep full precision.
    """
    if value is None or not math.isfinite(value):
        return "unavailable"
    clean = normalize_zero(value)
    if clean == 0.0:
        return "0"
    if abs(clean) < 1e-3 or abs(clean) >= 1e5:
        text = f"{clean:.{digits - 1}e}"
    else:
        text = f"{clean:.{digits}g}"
    if "e" not in text:
        return text.replace("-", "−")
    mantissa, exponent = text.split("e")
    return f"{mantissa.replace('-', '−')} × 10{str(int(exponent)).translate(_SUPERSCRIPTS)}"


def power_gain_text(value, digits=_DISPLAY_SIG_FIGS):
    """Significant figures for a dimensionless gain, including weak outputs."""
    if value is None or not math.isfinite(value):
        return "unavailable"
    clean = normalize_zero(value)
    if clean == 0.0:
        return "0"
    if abs(clean) < 0.001:
        text = f"{clean:.{digits - 1}e}"
    else:
        text = f"{clean:.{digits}g}"
    if "e" not in text:
        return text
    mantissa, exponent = text.split("e")
    return f"{mantissa} × 10{str(int(exponent)).translate(_SUPERSCRIPTS)}"


def decimals(value):
    """Digits after the decimal point needed to show `value` exactly (capped)."""
    text = f"{abs(float(value)):.{_MAX_DECIMALS}f}".rstrip("0")
    return len(text.split(".", 1)[1]) if "." in text else 0


def slider_format(spec):
    """printf format for a numeric slider.

    An explicit `ParamSpec.format` wins. Integer sliders keep Streamlit's own
    format (None). Float sliders show as many decimals as the step needs,
    widened by up to `_DEFAULT_EXTRA` digits so a hand-set off-grid default
    (86.94 with step 0.1) is not displayed rounded, while a computed default
    (1326.2572434514343 with step 1) does not flood the label with digits.
    """
    explicit = getattr(spec, "format", None)
    if explicit:
        return explicit
    if spec.default is None:
        return None  # Optional replay inputs have no slider default to format.
    numbers = [v for v in (spec.default, spec.vmin, spec.vmax, spec.step) if v is not None]
    if not any(isinstance(v, float) for v in numbers):
        return None
    step_places = decimals(spec.step) if spec.step is not None else 0
    places = max(step_places, min(decimals(spec.default), step_places + _DEFAULT_EXTRA))
    return f"%.{places}f"


def looks_numeric(text):
    """True when a presentation string starts with a number (for mono display)."""
    return bool(_NUMERIC_TEXT.match(str(text)))
