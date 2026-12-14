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
