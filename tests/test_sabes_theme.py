"""SABES optical geometry and laboratory path colours survive theme changes."""

import json

import pytest

from gabes_ui import theme
from gabes_ui.sabes import page, render
from gabes_ui.sabes.components import canvas
from sabes.beamline import build_source_chain


def test_back_to_gabes_preserves_appearance_and_scheme(monkeypatch):
    query = {"app": "sabes", "theme": "dark", "scheme": "fwm"}
    monkeypatch.setattr(page.st, "query_params", query)
    page._back_to_gabes()
    assert query == {"theme": "dark", "scheme": "fwm"}


@pytest.mark.parametrize("part", page._table_parts(), ids=lambda part: part.key)
def test_iframe_switches_tokens_without_recolouring_optical_paths(part, monkeypatch):
    spec = render.build_spec(part, build_source_chain(), selected="cell")
    paths = [s for s in spec["shapes"] if s["kind"] == "path"]
    assert paths
    assert all((s["stroke"], s["dash"]) in {
        ("#E8873A", None), ("#D9534F", None), ("#D9534F", "7 5"),
        ("#3B82F6", None), ("#F0A868", "3 4"),
        (render.FIBRE_COLOR, None),         # a cable, not light: follows the theme
    } for s in paths)
    optics = [s for s in spec["shapes"] if s["kind"] != "path"]
    paints = [spec["background"], spec["grid_color"]]
    for optic in optics:
        for shape in [optic, *optic["parts"]]:
            paints.extend(shape[key] for key in ("fill", "stroke") if key in shape)

    monkeypatch.setattr(canvas, "_component", lambda **kwargs: kwargs)
    encoded = json.dumps(spec)
    for base in ("dark", "light"):
        palette = theme.tokens(base)
        monkeypatch.setattr(theme, "current_base", lambda: base)
        args = canvas.svg_canvas(spec)
        assert args["theme"] == palette
        assert json.dumps(args["spec"]) == encoded
        assert set(paints) <= {f"var(--g-{name})" for name in args["theme"]}


@pytest.mark.parametrize("base", ("light", "dark"))
def test_analyser_series_and_stem_colours_on_screen(monkeypatch, base):
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_hex
    import numpy as np

    from gabes_ui.plot_theme import screen_figure
    from sabes.instruments.base import Trace

    def inspect(figure):
        try:
            with screen_figure(figure) as (screen, _):
                axis = screen.axes[0]
                if axis.collections:
                    stem = axis.collections[0].get_edgecolors()[0]
                    assert to_hex(stem) == to_hex(axis.lines[0].get_color())
                else:
                    keys = [(line.get_color(), line.get_linestyle()) for line in axis.lines]
                    assert len(set(keys)) == 6
                    assert {to_hex(colour) for colour, _ in keys} == {
                        to_hex(theme.tokens()[name]) for name in ("teal", "burgundy", "cobalt")
                    }
        finally:
            plt.close(figure)

    monkeypatch.setattr(theme, "current_base", lambda: base)
    monkeypatch.setattr(page, "render_fig", inspect)
    x = np.arange(3)
    page._render_trace(Trace(x, {str(i): x + i for i in range(6)}))
    page._render_trace(Trace(x, {"power": x}, kind="stem"))
