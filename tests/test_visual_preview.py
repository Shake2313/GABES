"""Preview is a display-only path with no shared precision result cache."""
from concurrent.futures import CancelledError
from threading import Event
from time import monotonic, sleep

import numpy as np
import pytest

from gabes import schemes
from gabes.preview import Curve, Preview, Profile, checkpoint
from gabes.schemes.base import Scheme
from gabes_ui.preview import curve_svg
from gabes_ui.preview_job import PreviewSession, identity


class Model(Scheme):
    name = "preview-test"
    cache_version = "1"

    def __init__(self):
        self.calls = []

    def param_schema(self):
        return []

    def solve_param_keys(self, p):
        return ("input",)

    def preview_profile(self, params):
        def single(scheme, p, raw):
            return [Curve("X", "Y", [1, 2], [raw["result"], p["display"]])]
        return Profile(single)

    def compute(self, params):
        self.calls.append(params)
        return {"result": params["input"]}

    def observables(self, raw, params, include_figures=True):
        raise AssertionError("Preview never reaches production rendering")


def finish(session):
    deadline = monotonic() + 30
    while monotonic() < deadline:
        snap = session.runner.snapshot()
        if snap["status"] != "running":
            assert snap["status"] == "complete", snap
            return snap
        sleep(.01)
    pytest.fail("No completed preview")


def submit(s, model, value=0, display=1, delay=0.):
    p = dict(input=value, display=display)
    token = s.select(identity(model, p, "1"))
    return s.start(model, p, "1", token, delay=delay)


def test_preview_page_requires_explicit_precision_and_reverts_on_change():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_string("""
import streamlit as st
from gabes import schemes
from gabes_ui.conditions import render_power_inputs
from gabes_ui.controls import skey
from gabes_ui.preview import precision_request, render_preview

scheme = schemes.get("lambda")
p = {**scheme.defaults(), "temp_c": st.number_input("Temp", value=42.)}
if not render_preview(scheme, p, "v1", available=True, enabled=True,
                      extra_controls=lambda: render_power_inputs(scheme, scheme.param_schema())):
    with precision_request():
        st.write("Precision pipeline")
    st.toggle("Resonance zoom", key=skey(scheme.name, "_resonance_zoom_Plot"))
""", default_timeout=45)
    app.run()
    assert not app.exception and app.button[0].label == "Run precision"
    assert "export" in app.button[0].help
    assert any(w.key.startswith("power-input-lambda-") for w in app.text_input)
    finish(app.session_state["_visual_preview_job"])
    app.run()
    assert not app.exception
    assert any('aria-label="Preview of Transmission"' in el.value for el in app.markdown)
    assert all("Precision pipeline" not in el.value for el in app.markdown)
    app.button[0].click().run()
    assert not app.exception and app.button[0].label == "Back to preview"
    assert [m.value for m in app.markdown] == ["Precision pipeline"]
    assert not app.text_input
    app.toggle[0].set_value(True).run()
    app.button[0].click().run()
    assert not app.exception and not app.toggle
    assert all("Precision pipeline" not in el.value for el in app.markdown)
    app.button[0].click().run()
    assert not app.exception and app.toggle[0].value
    app.number_input[0].set_value(43.).run()
    assert not app.exception and app.button[0].label == "Run precision"
    assert not any("Precision pipeline" in el.value for el in app.markdown)
    app.session_state["_visual_preview_job"].cancel()


def test_preview_contract_and_keys():
    s = Model()
    p = dict(input=.1, display=3.)
    preview = s.preview(p)
    assert isinstance(preview, Preview) and preview.tier == "preview"
    assert not hasattr(preview, "raw") and not hasattr(preview, "metrics")
    assert preview.curves[0].y.tolist() == [.1, 3.]
    assert identity(s, p, "1") != identity(s, p, "2")
    assert identity(s, p, "1") != identity(s, dict(p, input=.10000000001), "1")
    with pytest.raises(ValueError):
        s.preview(p, tolerance=0)
    stop = Event()
    stop.set()
    with pytest.raises(CancelledError):
        s.preview(p, cancel=stop)
    checkpoint()


def test_debounce_precision_and_scoped_reuse():
    s, m = PreviewSession(), Model()
    for value in range(5):
        submit(s, m, value=value, delay=.1)
    first = finish(s)
    assert first["rows"][0][1]["preview"].curves[0].y.tolist() == [4., 1.]
    assert m.calls == [{"input": 4}]
    s.confirm(s.cancelled)
    assert s.confirmed == s.key
    submit(s, m, value=4, display=3)
    assert s.confirmed is None
    assert finish(s)["rows"][0][1]["preview"].curves[0].y.tolist() == [4., 3.]
    assert m.calls == [{"input": 4}]
    submit(s, m, value=4)
    assert finish(s)["cached"] == 1
    other = PreviewSession()
    submit(other, m, value=4)
    assert finish(other)["cached"] == 0
    assert len(m.calls) == 2


def test_obsolete_a_b_a_cannot_publish_or_cache_a_partial_result():
    s, m = PreviewSession(), Model()
    entered, release = Event(), Event()
    native = m.compute

    def busy(params):
        if not entered.is_set():
            entered.set()
            assert release.wait(4)
            return dict(result=-999)
        return native(params)

    m.compute = busy
    a = submit(s, m, 1)
    assert entered.wait(4)
    submit(s, m, 2)
    newest = submit(s, m, 1)
    release.set()
    result = finish(s)
    assert a["generation"] < newest["generation"] == result["generation"]
    assert m.calls == [{"input": 1}]
    assert result["rows"][0][1]["preview"].curves[0].y[0] == 1


def test_superseded_rerun_cannot_submit_or_confirm_after_reselection():
    s, m = PreviewSession(), Model()
    inputs = dict(input=1, display=1)
    key = identity(m, inputs, "1")
    old = s.select(key)
    s.select("other")
    new = s.select(key)
    s.confirm(old)
    assert s.confirmed is None
    assert s.start(m, inputs, "1", old) is None
    assert s.start(m, dict(inputs, input=2), "1", new) is None
    assert not m.calls and s.runner.snapshot() is None


def test_preview_ticks_use_the_same_readout_notation_as_precision():
    svg = curve_svg(Curve("X", "Y", [-1, 1], [0, .0005]))
    assert ">−1</text>" in svg
    assert ">5.000 × 10⁻⁴</text>" in svg
    symmetric = curve_svg(Curve("X", "Y", [-550., np.nextafter(550., np.inf)], [1, 2]))
    assert '>0</text>' in symmetric


def test_gaps_are_not_interpolated_or_downloadable():
    svg = curve_svg(Curve("x", "<y>", [0, 1, 2, 3, 4], [1, 2, np.nan, 3, 4]))
    assert "&lt;y&gt;" in svg and "nan" not in svg.lower()
    assert svg.count('M') >= 5
    assert "<a " not in svg and "download" not in svg
    assert "No valid" in curve_svg(Curve("x", "y", [0, 1], [np.nan, np.nan]))


@pytest.mark.parametrize("name", ["sas", "lambda", "rydberg_eit", "psr", "magneto", "fwm"])
def test_profiles_preserve_defaults(name):
    scheme = schemes.get(name)
    params = scheme.defaults()
    assert scheme.preview_profile(params)
    assert params == scheme.defaults()


@pytest.mark.parametrize("flag", ["experimental_gain_calibration", "measured_gain_calibration"])
def test_fwm_never_drops_a_correction(flag):
    scheme = schemes.get("fwm")
    params = dict(scheme.defaults(), seeded_gain_model="zeeman24_b0", **{flag: True})
    assert scheme.preview_profile(params) is None
    with pytest.raises(ValueError, match="unavailable"):
        scheme.preview(params)


@pytest.mark.parametrize("name,source", [("lambda", "lambda_readout"), ("rydberg_eit", "rydberg_spectrum")])
def test_preview_uses_same_sampled_spectrum(name, source):
    scheme = schemes.get(name)
    p = scheme.defaults()
    result = scheme.preview(p)
    curve = result.curves[0]
    raw = scheme.compute(p)
    ref = scheme.headless_observables(raw, p)[source]
    np.testing.assert_array_equal(curve.x, ref.get("x", ref.get("x_mhz")))
    np.testing.assert_allclose(curve.y, ref["transmission"], rtol=1e-10, atol=1e-12)
