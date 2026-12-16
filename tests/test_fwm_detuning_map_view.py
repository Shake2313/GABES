"""The optional map is a separate Zeeman24 exploration with exact selections."""
import json

import numpy as np
import pytest

from gabes import fwm_zeeman_scan as scan
from gabes.schemes import fwm
from gabes.schemes.fwm.detuning_map import MAP_KEY
from gabes_ui.spectral_compare import workspace_selection
from test_spectrum_map import _map_node
from test_spectrum_presentation import module_url


def _map_view():
    return next(v for v in fwm.FWMScheme().extra_views() if v.key == MAP_KEY)


def _sample_grid():
    grid = np.array([[1., 2., np.nan], [11., 12., 13.]])
    return dict(opd_ghz=np.array([.9, 1.7]), delta_mhz=np.array([-10., 0., 10.]),
                G_s=grid, G_c=2.*grid, NF_dB=-grid)


def test_all_map_quantities_share_one_coordinate_and_native_grid(module_url):
    dataset = _map_view().render(_sample_grid(), fwm.FWMScheme().defaults())
    assert dataset["display"]["all_map_panels"]
    assert [p["key"] for p in dataset["panels"]] == ["NF_dB", "G_s", "G_c"]
    _map_node(module_url, "const dataset=" + json.dumps(dataset, allow_nan=False) + ";" + r"""
const {drawConditionMaps}=await import('MODULE');
const host=new Node('div'), chosen=[];
const selection={series_id:dataset.series[0].id,x:-8};
const options={dataset,palette,selection,panel:dataset.panels[0],window:[-10,10],
  onKeyboardSelect:(...args)=>chosen.push(args)};
const maps=drawConditionMaps(host,options);
assert.equal(maps.length,3);
assert.equal(host.querySelectorAll('.sc-map-figure').length,3);
assert.deepEqual(maps.map(svg=>svg._navigation.rows[0].curve.y[1]),[-2,2,4]);
for(const [index,svg] of maps.entries()){
  finiteSvg(svg);
  assert.equal(svg.style.touchAction,'pan-y');
  svg.events.keydown({key:'ArrowUp',preventDefault(){}});
  assert.deepEqual(chosen.at(-1),[dataset.series[1].id,-10,index]);
}
for(const svg of maps)svg._navigation.mark({series_id:dataset.series[1].id,x:5});
for(const name of ['.sc-map-cursor','.sc-map-selection']){
  const marks=maps.map(svg=>svg.querySelector(name).attrs);
  assert.deepEqual(marks[0],marks[1]);
  assert.deepEqual(marks[1],marks[2]);
}
delete dataset.display.all_map_panels;
assert.equal(drawConditionMaps(new Node('div'),options).length,1);
""".replace('MODULE', module_url))


def test_display_sign_missing_samples_and_off_grid_cursor(monkeypatch):
    obj = _map_view()
    params = fwm.FWMScheme().defaults()
    dataset = obj.render(_sample_grid(), params)
    json.dumps(dataset, allow_nan=False)
    first = dataset["series"][0]
    assert dataset["axis"]["label"] == "Lab TPD"
    assert first["x"] == [-10., 0., 10.]
    assert first["observables"]["G_s"] == [None, 2., 1.]
    assert first["observables"]["NF_dB"] == [None, -2., -1.]
    selected = workspace_selection(dataset, None, "new")
    assert selected["x"] == -8. and selected["condition"]["value"] == .9
    assert selected["display_mode"] == "map"

    def exact(params, *, opd_ghz, delta_mhz, exact):
        assert exact and opd_ghz == [.9] and delta_mhz == [8.]
        return dict(G_s=np.array([[17.]]), G_c=np.array([[16.]]), NF_dB=np.array([[-8.2]]))

    monkeypatch.setattr(scan, "map_scan", exact)
    point = obj.inspect_point(params, selected["x"], selected["condition"]["value"])
    assert point == {"G_s": 17., "G_c": 16., "NF_dB": -8.2}


@pytest.mark.parametrize("edits", [
    dict(measured_gain_calibration=True), dict(experimental_gain_calibration=True),
    dict(mode=fwm.MODE_BIPHOTON), dict(branch=1),
])
def test_unavailable_modes_do_not_silently_change_model(edits):
    scheme = fwm.FWMScheme()
    params = dict(scheme.defaults(), **edits)
    assert scheme.extra_view_unavailable(MAP_KEY, params)
    with pytest.raises(ValueError):
        _map_view().compute(params)
    assert scheme.extra_view_unavailable(scheme.extra_views()[0].key, params) is None


def test_seeded_keys_remove_only_inactive_biphoton_controls():
    scheme = fwm.FWMScheme()
    full = set(scheme.recompute_keys())
    active = set(scheme.solve_param_keys(scheme.defaults()))
    assert set(scheme.solve_param_keys(dict(mode=fwm.MODE_BIPHOTON))) == full
    assert active < full and {"cell_mm", "probe_uw", "seeded_angle_deg", "opd"} <= active
    assert full - active == {s.name for s in scheme.param_schema()
                             if s.name in full and (s.visible_if or {}).get("mode") == fwm.MODE_BIPHOTON}


def test_run_is_manual_and_physical_keys_do_not_follow_cursor(monkeypatch):
    from streamlit.testing.v1 import AppTest
    from gabes_ui.plotcard import _cached_extra
    from gabes_ui.spectral_compare import _cached_inspect_point

    _cached_extra.clear()
    _cached_inspect_point.clear()
    calls = []
    def evaluate(params, *, exact=False, **axes):
        calls.append((params, exact, axes))
        return _sample_grid()

    monkeypatch.setattr(scan, "map_scan", evaluate)
    app = AppTest.from_string("""
import streamlit as st
from gabes.schemes.fwm import FWMScheme
from gabes_ui.plotcard import _render_extra_view

scheme = FWMScheme()
params = dict(scheme.defaults(), **st.session_state.edits)
_render_extra_view(scheme.extra_views()[-1], scheme, params, "test-detuning-map", "v1", remember=False)
""", default_timeout=30)
    app.session_state["edits"] = {}
    app.run()
    assert not app.exception and not calls
    app.button[0].click().run()
    assert not app.exception
    assert [exact for _, exact, _ in calls] == [False, True]
    keys = set(calls[0][0])
    assert not {"tpd", "opd"} & keys
    assert {"temp_c", "cell_mm", "probe_uw", "after_cell_eff_pct", "qe_pct",
            "line_strength", "seed_classical_rin_scaled", "jasperse_loss_pct"} <= keys
    assert calls[1][2] == dict(opd_ghz=[.9], delta_mhz=[8.])
    assert any("Direct solve" in block.value for block in app.markdown)
    card, = (block.value for block in app.markdown if "g-strip" in block.value)
    assert card.count("g-cell--hero") == 3
    assert all(name in card for name in ("Intensity-difference noise", "Seed gain", "Conjugate gain"))
    assert any("Lab TPD −8 MHz" in row.value and "OPD 0.9 GHz" in row.value for row in app.caption)
    assert not app.get("download_button")

    app.session_state["edits"] = dict(opd=1.7, tpd=-7.25)
    app.run()
    assert not app.exception and [exact for _, exact, _ in calls] == [False, True, True]
    assert calls[-1][2] == dict(opd_ghz=[1.7], delta_mhz=[-7.25])
    app.session_state["edits"] = dict(qe_pct=25.)
    app.run()
    assert not app.exception and len(calls) == 3
    def notices():
        return sum(text.count("Conditions changed") for text in (
            *(caption.value for caption in app.caption),
            *(block.proto.body for block in app.get("html")),
        ))

    assert notices() == 1
    assert any("select Run to update" in block.proto.body for block in app.get("html"))
    assert not any("Direct solve" in block.value for block in app.markdown)
    app.session_state["edits"] = dict(experimental_gain_calibration=True)
    app.run()
    assert not app.exception and app.button[0].disabled and len(calls) == 3
    assert notices() == 0
    assert not any("select Run" in block.proto.body for block in app.get("html"))
    app.session_state["edits"] = dict(qe_pct=25.)
    app.run()
    app.button[0].click().run()
    assert not app.exception and notices() == 0
    assert any("Direct solve" in block.value for block in app.markdown)


def test_cached_inspect_point_hits_invalidates_and_skips_failures(monkeypatch):
    from gabes_ui.spectral_compare import _cached_inspect_point, _render_inspection_map_body
    from streamlit.testing.v1 import AppTest

    _cached_inspect_point.clear()
    calls = []
    mode = {"kind": "ok"}

    def fake_map_scan(params, *, exact=False, **axes):
        if exact:
            opd = axes["opd_ghz"][0]
            tpd = axes["delta_mhz"][0]
            calls.append((params["temp_c"], tpd, opd, mode["kind"]))
            if mode["kind"] == "value_error":
                raise ValueError("outside domain")
            return dict(
                opd_ghz=np.array([opd]),
                delta_mhz=np.array([tpd]),
                G_s=np.array([[2.0]]),
                G_c=np.array([[1.0]]),
                NF_dB=np.array([[3.5]]),
            )
        return _sample_grid()

    monkeypatch.setattr(scan, "map_scan", fake_map_scan)
    scheme = fwm.FWMScheme()
    extra_107 = (("temp_c", 107.0),)
    extra_120 = (("temp_c", 120.0),)

    first = _cached_inspect_point(scheme.name, MAP_KEY, extra_107, "v1", -8.0, 0.9)
    second = _cached_inspect_point(scheme.name, MAP_KEY, extra_107, "v1", -8.0, 0.9)
    assert first == second and len(calls) == 1

    # Condition and cache_version changes invalidate the point entry.
    _cached_inspect_point(scheme.name, MAP_KEY, extra_120, "v1", -8.0, 0.9)
    _cached_inspect_point(scheme.name, MAP_KEY, extra_107, "v2", -8.0, 0.9)
    assert len(calls) == 3

    # Failures (ValueError and non-dict TypeError) are not cached.
    mode["kind"] = "value_error"
    with pytest.raises(ValueError, match="outside domain"):
        _cached_inspect_point(scheme.name, MAP_KEY, extra_107, "v1", -5.0, 1.1)
    with pytest.raises(ValueError, match="outside domain"):
        _cached_inspect_point(scheme.name, MAP_KEY, extra_107, "v1", -5.0, 1.1)
    assert len(calls) == 5

    mode["kind"] = "ok"
    ok_pt = _cached_inspect_point(scheme.name, MAP_KEY, extra_107, "v1", -5.0, 1.1)
    assert ok_pt["G_s"] == 2.0 and len(calls) == 6

    view = _map_view()
    monkeypatch.setattr(view, "inspect_point", lambda p, x, y: "not-a-dict")
    monkeypatch.setattr(fwm.FWMScheme, "extra_views", lambda self: [view])
    with pytest.raises(TypeError, match="must return a dict"):
        _cached_inspect_point(scheme.name, MAP_KEY, extra_107, "v1", -4.0, 1.2)
    with pytest.raises(TypeError, match="must return a dict"):
        _cached_inspect_point(scheme.name, MAP_KEY, extra_107, "v1", -4.0, 1.2)

    # Signed zero normalization (-0.0 -> 0.0) hits the same cache key in _render_inspection_map_body,
    # and standalone fallback (scheme_name=None) surfaces invalidation warnings without crashing.
    from gabes_ui import spectral_compare

    selected = {"x": -0.0, "condition": {"value": 0.9}}
    monkeypatch.setattr(spectral_compare, "_render_plot", lambda dataset, context: selected)
    direct_calls = []

    class _MockView:
        key = MAP_KEY

        def render(self, data, params):
            return view.render(data, params)

        def inspect_point(self, params, x, y):
            direct_calls.append((x, y))
            if x < 0:
                return "bad-type"
            raise ValueError("standalone failed")

    hits = []
    monkeypatch.setattr(
        view,
        "inspect_point",
        lambda p, x, y: (hits.append((x, y)), {"G_s": 4.0, "G_c": 3.0, "NF_dB": 2.0})[1],
    )
    app = AppTest.from_string("""
import streamlit as st
from gabes.schemes.fwm import FWMScheme
from gabes_ui.spectral_compare import _render_inspection_map_body

scheme = FWMScheme()
params = dict(scheme.defaults())
data = st.session_state["data"]
if st.session_state["mode"] == "cached":
    _render_inspection_map_body(
        scheme.extra_views()[0], data, params, "id-1",
        scheme_name=scheme.name, extra_items=(("temp_c", 107.0),), cache_version="v1",
    )
else:
    _render_inspection_map_body(st.session_state["standalone"], data, params, "id-2")
""", default_timeout=30)
    app.session_state["data"] = _sample_grid()
    app.session_state["standalone"] = _MockView()
    app.session_state["mode"] = "cached"
    app.run()
    assert not app.exception
    selected["x"] = 0.0
    app.run()
    assert not app.exception
    assert _cached_inspect_point(scheme.name, MAP_KEY, extra_107, "v1", 0.0, 0.9)["G_s"] == 4.0
    assert hits == [(0.0, 0.9)]

    app.session_state["mode"] = "standalone"
    app.run()
    assert not app.exception
    assert any("Selected point unavailable." in w.value for w in app.warning)
    assert direct_calls == [(0.0, 0.9)]

    selected["x"] = -1.0
    app.run()
    assert not app.exception
    assert any("must return a dict" in w.value for w in app.warning)
    assert direct_calls == [(0.0, 0.9), (-1.0, 0.9)]
    _cached_inspect_point.clear()


def test_display_grid_preserves_solver_rows_masks_zero_pump_and_point(monkeypatch):
    from gabes.schemes.fwm import detuning_map as dmap
    from gabes_ui.component_runtime import encode_component_payload

    defaults = fwm.FWMScheme().defaults()
    baseline = scan.map_scan(defaults)
    assert baseline["opd_ghz"].shape == (37,)
    assert baseline["G_s"].shape == (37, 61)

    view = dmap.detuning_map_view()
    assert view.sampling_version == "opd-25mhz-v1"
    refined = view.compute(defaults)
    assert refined["opd_ghz"].shape == (73,)
    assert refined["delta_mhz"].shape == (61,)
    assert refined["G_s"].shape == (73, 61)
    assert refined["opd_ghz"][0] == pytest.approx(0.2) and refined["opd_ghz"][-1] == pytest.approx(2.0)
    assert np.allclose(np.diff(refined["opd_ghz"]), 0.025, rtol=0.0, atol=1e-15)
    np.testing.assert_array_equal(refined["opd_ghz"][::2], baseline["opd_ghz"])
    np.testing.assert_array_equal(refined["delta_mhz"], baseline["delta_mhz"])
    np.testing.assert_array_equal(refined["available"][::2], baseline["available"])
    for key in ("G_s", "G_c", "NF_dB"):
        np.testing.assert_array_equal(np.isfinite(refined[key][::2]), np.isfinite(baseline[key]))
        np.testing.assert_array_equal(refined[key][::2], baseline[key])

    # Zero-pump multi-OPD parity across all 37 existing coordinates
    zero_pump = dict(defaults, pump_mw=0.0)
    zp_base = scan.map_scan(zero_pump)
    zp_ref = dmap._compute(zero_pump)
    assert zp_ref["G_s"].shape == (73, 61)
    np.testing.assert_array_equal(zp_ref["available"][::2], zp_base["available"])
    for key in ("G_s", "G_c", "NF_dB"):
        np.testing.assert_array_equal(np.isfinite(zp_ref[key][::2]), np.isfinite(zp_base[key]))
        np.testing.assert_array_equal(zp_ref[key][::2], zp_base[key])

    # Dataset encoding preserves Lab TPD=-delta, IDs on even rows, strict JSON, <= 1 MiB payload
    ds_base = dmap._dataset(baseline, defaults)
    ds_ref = dmap._dataset(refined, defaults)
    assert ds_ref["axis"]["label"] == "Lab TPD"
    assert ds_ref["axis"]["reference"] == "Lab TPD = −δ"
    assert len(ds_ref["series"]) == 73
    assert ds_ref["series"][0]["x"] == ds_base["series"][0]["x"]
    assert [row["id"] for row in ds_ref["series"][::2]] == [row["id"] for row in ds_base["series"]]
    assert [row["parameter"]["value"] for row in ds_ref["series"][::2]] == [
        row["parameter"]["value"] for row in ds_base["series"]
    ]
    payload = encode_component_payload(ds_ref)
    assert len(payload) <= 1024 * 1024

    # Check the direct readout on both a pre-existing and a new row.
    for opd in (0.9, 0.925):
        exact = scan.map_scan(defaults, opd_ghz=[opd], delta_mhz=[8.0], exact=True)
        assert view.inspect_point(defaults, -8.0, opd) == {
            key: float(exact[key][0, 0]) for key in ("G_s", "G_c", "NF_dB")
        }

    # Unsupported or calibrated cases reject before any map_scan call.
    monkeypatch.setattr(scan, "map_scan", lambda *a, **k: pytest.fail("map_scan must not run"))
    for flags in (
        dict(measured_gain_calibration=True),
        dict(experimental_gain_calibration=True),
        dict(mode=fwm.MODE_BIPHOTON),
        dict(branch=1),
        dict(squeezing_view="Quadrature phase"),
    ):
        with pytest.raises(ValueError):
            dmap._compute(dict(defaults, **flags))
