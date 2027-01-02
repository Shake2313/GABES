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


@pytest.mark.parametrize("base", ("light", "dark"))
def test_beams_keep_their_table_colour_in_the_figures(monkeypatch, base):
    """D42. Probe, conjugate and pump light look the same on the table, in the gain
    figure and in the analyser. The noise levels SQL, Elec. and FWM are no beams."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_hex
    import numpy as np

    from gabes_ui.plot_theme import screen_figure
    from sabes.instruments.base import Trace

    beam = {name: render.BEAM_STYLE[name]["stroke"].lower()
            for name in ("pump", "probe", "conjugate")}
    monkeypatch.setattr(theme, "current_base", lambda: base)
    figure, axis = plt.subplots()
    axis.plot([0, 1], color="#1f77b4", label="Probe")
    axis.plot([0, 1], color="#ff7f0e", label="Conjugate")
    axis.legend()
    axis.scatter([0], [0], color="#1f77b4")     # the whole-beam gain of the probe
    try:
        with screen_figure(figure, recolor=page.SPECTRUM_BEAMS) as (screen, _):
            assert to_hex(screen.axes[0].collections[0].get_facecolors()[0]) == beam["probe"]
            shown = [to_hex(line.get_color()) for line in screen.axes[0].lines]
            keys = [to_hex(line.get_color())
                    for line in screen.axes[0].get_legend().legend_handles]
        assert shown == keys == [beam["probe"], beam["conjugate"]]
        with screen_figure(figure) as (screen, _):      # GABES keeps the palette
            assert to_hex(screen.axes[0].lines[0].get_color()) == theme.tokens()["teal"].lower()
    finally:
        plt.close(figure)

    drawn = []
    monkeypatch.setattr(page, "_render_origin_figure",
                        lambda figure: (drawn.append(figure.axes[0]), plt.close(figure)))
    x = np.linspace(0, 10, 50)
    trace = Trace(x, {"SQL": x - 72, "pump": x - 84, "probe": x - 69, "conjugate": x - 70})
    page._render_bench_trace(trace, None)
    page._render_bench_trace(trace, None, measured=[("Pump", x, x - 83), ("FWM", x, x - 79)])
    calculated, measured = drawn
    # The traces come first, then the pieces beside the names.
    assert [to_hex(line.get_color()) for line in calculated.lines[:4]] == [
        theme.tokens()["cobalt"].lower(), beam["pump"], beam["probe"], beam["conjugate"]]
    pump, fwm = measured.lines[4:6]
    assert to_hex(pump.get_color()) == beam["pump"]
    assert to_hex(fwm.get_color()) == theme.tokens()["burgundy"].lower()
    assert pump.get_linestyle() != fwm.get_linestyle()  # apart in grey too
