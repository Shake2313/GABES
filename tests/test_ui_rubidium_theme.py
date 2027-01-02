"""Screen theme constraints. Physics and export palettes are independent."""
from math import atan2, degrees, hypot
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from gabes_ui import theme


def _linear(hex_color):
    for i in (1, 3, 5):
        v = int(hex_color[i:i+2], 16) / 255
        yield v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4


def _oklab(hex_color):
    r, g, b = _linear(hex_color)
    l_ = (.41222147*r + .53633254*g + .05144599*b) ** (1/3)
    m_ = (.21190350*r + .68069955*g + .10739696*b) ** (1/3)
    s_ = (.08830246*r + .28171884*g + .62997870*b) ** (1/3)
    return (.21045426*l_ + .79361779*m_ - .00407205*s_,
            1.97799850*l_ - 2.42859221*m_ + .45059371*s_,
            .02590404*l_ + .78277177*m_ - .80867577*s_)


@pytest.mark.parametrize("name,anchor,chroma", [
    ("burgundy", "#9C0035", .11), ("teal", "#00F0CA", .09), ("cobalt", "#1941ED", .11),
])
def test_screen_colours_share_undertone_and_only_lightness_changes(name, anchor, chroma):
    _, a, b = _oklab(anchor)
    _, u, v = _oklab(theme.DARK["ground"])
    hue = degrees(atan2(.82*b + .18*v, .82*a + .18*u))
    for palette, expected in ((theme.LIGHT, .50), (theme.DARK, .75)):
        lightness, a, b = _oklab(palette[name])
        # 8-bit sRGB rounding.
        assert lightness == pytest.approx(expected, abs=.002)
        assert hypot(a, b) == pytest.approx(chroma, abs=.002)
        assert degrees(atan2(b, a)) == pytest.approx(hue, abs=1)


@pytest.mark.parametrize("base", ["light", "dark"])
def test_contrast_and_widget_tokens(base):
    def luminance(value):
        r, g, b = _linear(value)
        return .2126*r + .7152*g + .0722*b

    palette = theme.tokens(base)
    css = theme.app_css(base)
    assert f"color-scheme:{base}" in css
    for name, value in palette.items():
        assert f"--g-{name}:{value};" in css
    for fg in ("ink", "ink-3", "muted", "teal", "burgundy", "cobalt"):
        for bg in ("ground", "surface", "rail"):
            low, high = sorted(luminance(palette[key]) for key in (fg, bg))
            assert (high + .05) / (low + .05) >= 4.5, (base, fg, bg)


def test_widget_colours_cover_base_web_and_react_aria():
    """Streamlit 1.54 draws widgets with Base Web, 1.69 with React Aria. A widget styled for
    one of them only stays white in the dark theme of the other."""
    css = theme.app_css("dark")
    assert css.count("{") == css.count("}")
    for base_web, react_aria in (
            ('[data-baseweb="select"] > div', '[data-testid="stSelectbox"] [role="group"]'),
            ('[data-baseweb="input"]', '[data-testid="stTextInputRootElement"]'),
            ('[data-baseweb="radio"]', '[data-testid="stRadioOption"]'),
            ('[data-baseweb="checkbox"]', '[data-testid="stCheckbox"] label'),
            ('[data-baseweb="tab-list"]', '[data-testid="stTabs"] [role="tab"]'),
            ('[data-testid="stBaseButton-segmented_control"]', "button[data-variant]"),
            ('[data-testid="stSlider"] [role="slider"]',
             '> [data-testid="stSliderThumbValue"]')):
        assert base_web in css and react_aria in css, (base_web, react_aria)
    # A Base Web switch is a label as well, and without data-selected it would be drawn off.
    assert '[data-testid="stCheckbox"] label[data-rac]:not(' in css
    assert '[data-testid="stCheckbox"] label:not(' not in css
    assert '[data-testid="stFileUploaderDropzoneInstructions"] span' in css


def test_streamlit_startup_colours_match_light_palette():
    config = (Path(__file__).parents[1] / ".streamlit/config.toml").read_text(encoding="utf-8")
    main, sidebar = config.split("[theme.sidebar]")
    for name, key in (("primaryColor", "accent"), ("linkColor", "accent-ink"),
                      ("textColor", "ink"), ("borderColor", "line"),
                      ("backgroundColor", "ground"), ("secondaryBackgroundColor", "surface")):
        assert f'{name} = "{theme.LIGHT[key]}"' in main
    assert f'backgroundColor = "{theme.LIGHT["rail"]}"' in sidebar


def test_theme_switch_is_session_local_and_preserves_query():
    script = """
import streamlit as st
from gabes_ui import theme
theme.render_theme_switch()
st.text(theme.tokens()['ground'])
"""
    light = AppTest.from_string(script)
    light.query_params.update(scheme=["sas"], preview=["1"])
    light.run()
    assert not light.exception and light.text[0].value == theme.LIGHT["ground"]
    light.toggle(key="gabes_dark_theme").set_value(True).run()
    assert light.text[0].value == theme.DARK["ground"]
    assert light.query_params == {"theme": ["dark"], "scheme": ["sas"], "preview": ["1"]}
    other = AppTest.from_string(script).run()
    assert not other.toggle[0].value and other.text[0].value == theme.LIGHT["ground"]
    reload = AppTest.from_string(script)
    reload.query_params.update(light.query_params)
    reload.run()
    assert reload.toggle[0].value and reload.text[0].value == theme.DARK["ground"]
    reload.toggle[0].set_value(False).run()
    assert reload.query_params == {"scheme": ["sas"], "preview": ["1"]}
    assert reload.text[0].value == theme.LIGHT["ground"]


def test_the_sabes_mark_belongs_to_the_gabes_mark_and_its_beams_meet():
    """Same ink and palette as the GABES mark (D41). The pump, probe and conjugate lines
    point at the centre of the middle stroke, at equal angles about the pump."""
    import re
    from gabes_ui.paths import asset_text

    number = r"(-?[\d.]+)"
    line = re.compile(rf'd="M{number} {number}L{number} {number}" stroke="(#\w+)"')
    for suffix, palette in (("", theme.LIGHT), ("-dark", theme.DARK)):
        svg = asset_text(f"sabes-mark-v1{suffix}.svg")
        assert f'stroke="{palette["ink"]}" stroke-width="20"' in asset_text(
            f"gabes-mark-v3{suffix}.svg")
        angle = {}
        for *ends, colour in line.findall(svg):
            x0, y0, x1, y1 = (float(v) for v in ends)
            reach = hypot(x1 - x0, y1 - y0)
            off = ((x1 - x0)*(127 - y0) - (y1 - y0)*(128 - x0)) / reach
            assert off == pytest.approx(0, abs=.2)
            angle[colour] = degrees(atan2(127 - y1, x1 - 128))
        pump = angle[palette["ink"]] + 180
        assert angle[palette["burgundy"]] - pump == pytest.approx(19, abs=.3)
        assert pump - angle[palette["cobalt"]] == pytest.approx(19, abs=.3)


@pytest.mark.parametrize("dark", [False, True])
def test_sabes_shows_its_mark_in_the_bar_and_the_browser_tab(dark, monkeypatch):
    import base64
    import streamlit as st
    from gabes_ui.paths import asset_text

    page = {}
    monkeypatch.setattr(st, "set_page_config", page.update)
    app = AppTest.from_file(str(Path(__file__).parents[1] / "streamlit_app.py"),
                            default_timeout=300)
    app.query_params["app"] = "sabes"
    if dark:
        app.query_params["theme"] = "dark"
    app.run()
    assert not app.exception
    svg = asset_text("sabes-mark-v1-dark.svg" if dark else "sabes-mark-v1.svg")
    brand = next(m.value for m in app.markdown if "<div class='gabes-brand" in m.value)
    assert base64.b64encode(svg.encode("utf-8")).decode("ascii") in brand
    assert "<b>SABES</b>" in brand and "Validation level: " in brand
    assert page["page_icon"] == svg
    assert page["page_title"].startswith("SABES")


def test_the_model_status_keeps_its_place_during_the_solve():
    """The chip comes after the solve. It must not push About and the gain model."""
    from gabes_ui.sabes import page

    class Slot:
        def markdown(self, text, **_kwargs):
            self.text = text

    before, after = Slot(), Slot()
    page._render_brand(before)
    page._render_brand(after, {"level": "MEAN_FIELD_DIAGNOSTIC"})
    chips = [slot.text[slot.text.index("<span class='g-chip"):] for slot in (before, after)]
    assert all("sabes-status" in chip and ">Mean Field Diagnostic</span>" in chip for chip in chips)
    assert "visibility:hidden" in chips[0] and "Validation level" not in chips[0]
    assert "visibility:hidden" not in chips[1] and "Validation level: " in chips[1]
