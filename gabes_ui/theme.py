"""GABES screen colours and fonts (gabes-ui-design D32).

The URL carries the theme across reruns, reloads and the GABES/SABES switch.
Only the initial light widget colours are repeated in .streamlit/config.toml.
"""
from .paths import asset_text

_COOL = "#F5F7FB"
_SLATE = "#152138"


def _mix(base, tint, amount):
    """Subtle UI tints between two sRGB colours, including opaque SVG fills."""
    def channel(i):
        a, b = int(base[i:i+2], 16), int(tint[i:i+2], 16)
        return round(a + amount * (b - a))
    return "#" + "".join(f"{channel(i):02X}" for i in (1, 3, 5))


def _palette(ground, ink, burgundy, teal, cobalt):
    dark = ground == _SLATE
    surface = _mix(ground, ink if dark else "#FFFFFF", .045 if dark else .50)
    return {
        "ground": ground, "surface": surface, "ink": ink,
        "rail": _mix(ground, surface, .60),
        "ink-2": _mix(ground, ink, .91),
        "ink-3": _mix(ground, ink, .81),
        "muted": _mix(ground, ink, .69),
        "line": _mix(ground, ink, .16 if dark else .12),
        "line-soft": _mix(ground, ink, .10 if dark else .07),
        "line-strong": _mix(ground, ink, .31 if dark else .23),
        "fill-soft": _mix(ground, ink, .11 if dark else .055),
        "burgundy": burgundy, "teal": teal, "cobalt": cobalt,
        "accent": cobalt, "accent-ink": cobalt,
        "accent-soft": _mix(surface, cobalt, .17 if dark else .105),
        "warn-ink": burgundy, "warn-bg": _mix(surface, burgundy, .09),
        "warn-line": _mix(surface, burgundy, .39),
        "ok-ink": teal, "danger-ink": burgundy,
    }


# Artistic anchors for 780 / 480 / 420 nm (#9C0035, #00F0CA, #1941ED).
# Hue after mixing in 18% _SLATE in OKLab. OKLCH L = .50 / .75 and C = .11
# (.09 for teal to stay inside sRGB at both lightness levels).
LIGHT = _palette(_COOL, _SLATE, "#974554", "#057464", "#4460A2")
DARK = _palette(_SLATE, _COOL, "#EA909E", "#68C1AF", "#8CACF4")
SEQUENTIAL = (DARK["ground"], LIGHT["cobalt"], DARK["teal"], LIGHT["ground"])

FONT_SANS = '"IBM Plex Sans", -apple-system, "Segoe UI", system-ui, sans-serif'
FONT_MONO = '"IBM Plex Mono", ui-monospace, Consolas, monospace'


def current_base():
    """Resolve per browser session. Standalone renderers use the light palette."""
    from streamlit.runtime.scriptrunner import get_script_run_ctx
    if get_script_run_ctx(suppress_warning=True) is None:
        return "light"
    import streamlit as st
    return "dark" if st.query_params.get("theme") == "dark" else "light"


def _set_theme():
    import streamlit as st
    if st.session_state["gabes_dark_theme"]:
        st.query_params["theme"] = "dark"
    else:
        st.query_params.pop("theme", None)


def render_theme_switch():
    """Shared preference for GABES About and the SABES sidebar."""
    import streamlit as st
    st.toggle("Dark theme", key="gabes_dark_theme",
              value=current_base() == "dark", on_change=_set_theme)


def tokens(theme_base=None):
    base = current_base() if theme_base is None else theme_base
    return DARK if str(base).lower() == "dark" else LIGHT


def diverging(theme_base=None):
    t = tokens(theme_base)
    return t["cobalt"], t["ground"], t["burgundy"]


def vega_style(t):
    """Shared Vega-Lite chart surface, axes and small-multiple labels."""
    return {
        "background": t["surface"],
        "config": {
            "axis": {"labelColor": t["ink-3"], "titleColor": t["ink-2"],
                     "gridColor": t["line"], "tickColor": t["muted"],
                     "domainColor": t["muted"]},
            "legend": {"labelColor": t["ink-2"]},
            "header": {"labelColor": t["ink-2"], "titleColor": t["ink"]},
            "view": {"stroke": t["line"]},
        },
    }


def css_variables(theme_base=None):
    palette = tokens(theme_base)
    base = "dark" if palette is DARK else "light"
    values = "".join(f"--g-{name}:{value};" for name, value in palette.items())
    grid = "invert(1) hue-rotate(180deg) contrast(.78)" if base == "dark" else "none"
    return (f":root{{color-scheme:{base};{values}--g-grid-filter:{grid};"
            f"--g-font-sans:{FONT_SANS};--g-font-mono:{FONT_MONO};}}")


def app_css(theme_base=None):
    """Shared custom properties, layout and Streamlit widget colour overrides."""
    return "\n".join((css_variables(theme_base), asset_text("ui/gabes.css"),
                      asset_text("ui/widgets.css")))
