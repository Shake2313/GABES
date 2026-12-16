"""The fine biphoton acceptance figure and JSON must share physical samples."""
import json

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from gabes.schemes import fwm
from gabes_ui.export import build_export_payload, collect_view_plot_payloads
from gabes_ui.plot_theme import screen_figure


@pytest.mark.parametrize("signal_angle", [0., .02, 1.5])
def test_biphoton_map_matches_figure_and_round_trips(signal_angle):
    scheme = fwm.FWMScheme()
    params = {**scheme.defaults(), **scheme.recommended_defaults({})[fwm.MODE_BIPHOTON],
              "signal_angle_deg": signal_angle, "phase_detail": "Balanced"}
    raw = scheme.compute(params)
    fine = dict(params, phase_detail="Fine")
    assert "phase_matching_map" not in scheme.headless_observables(raw, fine)["biphoton_readout"]
    balanced = scheme.observables(raw, params)
    view = scheme.observables(raw, fine)
    try:
        assert "phase_matching_map" not in balanced["biphoton_readout"]
        assert "phase_matching_map" not in raw
        assert raw["phase_detail"] == "Balanced"
        plots = collect_view_plot_payloads(view, view["figure"])
        base_plots = collect_view_plot_payloads(balanced, balanced["figure"])
        assert [p for p in plots if p["traces"]] == base_plots
        record = build_export_payload(
            scheme=scheme, raw=raw, params=fine, view=view, plot_payloads=plots,
            comparison_payload=None, cache_version=scheme.cache_version,
            readout_cache_version="map-export-test")
        record = json.loads(json.dumps(record, allow_nan=False))
        data = record["view"]["biphoton_readout"]["phase_matching_map"]
        assert record["params"]["phase_detail"] == "Fine"
        assert (data["x"], data["y"], data["array_order"]) == (
            "signal_angle_deg", "idler_angle_deg", "yx")
        assert (data["dtype"], data["unit"]) == ("float64", "1")
        selected = data["selected"]
        assert selected["weight"] == raw["phase_match_weight"]
        assert selected["signal_angle_deg"] == signal_angle
        fig = dict(view["figures"])["2D phase matching"]
        with screen_figure(fig) as (display, _):
            FigureCanvasAgg(display).draw()
            renderer = display.canvas.get_renderer()
            for axis, name, size in zip(display.axes[:2], ("global", "inset"), (121, 241)):
                plane = data[name]
                grid = np.asarray(plane["weight"])
                assert grid.shape == (size, size)
                np.testing.assert_array_equal(plane["valid"], np.isfinite(grid))
                mesh, marker = axis.collections
                np.testing.assert_array_equal(mesh.get_array(), grid)
                assert not marker.get_clip_on()
                xy = mesh.get_coordinates()
                for key, edges in (("signal", xy[0, :, 0]), ("idler", xy[:, 0, 1])):
                    np.testing.assert_array_equal(plane[key + "_edges_deg"], edges)
                    centers = np.asarray(plane[key + "_angle_deg"])
                    assert np.all(np.diff(centers) > 0)
                    assert np.all((edges[:-1] <= centers) & (centers <= edges[1:]))
                    if name == "inset":
                        assert selected[key + "_angle_deg"] in centers
                assert axis.get_tightbbox(renderer).y1 <= display.bbox.y1
            left, right, bar = display.axes
            assert left.get_tightbbox(renderer).x1 < right.get_tightbbox(renderer).x0
            assert bar.get_tightbbox(renderer).x1 <= display.bbox.x1
            inset = data["inset"]
            row = inset["idler_angle_deg"].index(selected["idler_angle_deg"])
            col = inset["signal_angle_deg"].index(signal_angle)
            assert inset["weight"][row][col] == pytest.approx(selected["weight"], abs=1e-12)
    finally:
        for result in (balanced, view):
            for figure in [result["figure"], *(fig for _, fig in result["figures"])]:
                figure.clear()
