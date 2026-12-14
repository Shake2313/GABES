"""The optional map is a separate Zeeman24 exploration with exact selections."""
import json

import numpy as np
import pytest

from gabes import fwm_zeeman_scan as scan
from gabes.schemes import fwm
from gabes.schemes.fwm.detuning_map import MAP_KEY
from gabes_ui.spectral_compare import workspace_selection


def _map_view():
    return next(v for v in fwm.FWMScheme().extra_views() if v.key == MAP_KEY)


def _sample_grid():
    grid = np.array([[1., 2., np.nan], [11., 12., 13.]])
    return dict(opd_ghz=np.array([.9, 1.7]), delta_mhz=np.array([-10., 0., 10.]),
                G_s=grid, G_c=2.*grid, NF_dB=-grid)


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
    assert not app.get("download_button")

    app.session_state["edits"] = dict(opd=1.7, tpd=-7.25)
    app.run()
    assert not app.exception and [exact for _, exact, _ in calls] == [False, True, True]
    assert calls[-1][2] == dict(opd_ghz=[1.7], delta_mhz=[-7.25])
    app.session_state["edits"] = dict(qe_pct=25.)
    app.run()
    assert not app.exception and len(calls) == 3
    assert any("Conditions changed" in caption.value for caption in app.caption)
    app.session_state["edits"] = dict(experimental_gain_calibration=True)
    app.run()
    assert not app.exception and app.button[0].disabled and len(calls) == 3
