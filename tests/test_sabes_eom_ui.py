"""Modulator section of the SABES page (EO07), driven through the real app.

    python -m pytest -q tests/test_sabes_eom_ui.py
"""
from pathlib import Path

import pytest

from gabes_ui.sabes import eom, page
from sabes import bridge
from sabes.presets import PAPER_PROFILE, profile_settings

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def opened():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=300)
    app.query_params["app"] = "sabes"
    app.run()
    assert not app.exception
    return app


def _stored(app):
    return {name: app.session_state[page._key(name)] for name in page._defaults()}


def _table(app):
    return next(item.value for item in app.markdown if "Residual carrier" in item.value)


def _set(app, kind, name, value):
    widget = getattr(app, kind)(key=page._widget_key(name))
    (widget.select if kind == "selectbox" else widget.set_value)(value).run()
    assert not app.exception


def _warnings(app):
    return " ".join(item.value for item in app.warning)


def test_opening_the_page_changes_nothing(opened, monkeypatch):
    assert _stored(opened) == page._defaults(PAPER_PROFILE)
    monkeypatch.setattr(page.st, "session_state", {
        page._key(name): value for name, value in _stored(opened).items()})
    settings, detection = page._current()
    assert settings.eom_model == "effective" and settings.eom_physical is None
    page_key, base_key = (
        bridge.solve_key(bridge.run(s, None, d, solve=False).params)
        for s, d in ((settings, detection), profile_settings(PAPER_PROFILE)))
    assert page_key == base_key


def test_default_view_shows_the_drive_and_no_bench_text(opened):
    text = _table(opened)
    assert "| EOM index β (nominal V_π) | 1.793 |" in text
    assert "| RF to the largest seed line (calculated) | +0.23 dB |" in text
    assert "| RF to a vanishing carrier (calculated) | +2.55 dB |" in text
    group = next(item for item in opened.expander if item.label == "Physical EOM")
    assert group.proto.expanded is False
    assert opened.number_input(key=page._widget_key("em_index")).value is None
    shown = " ".join([item.value for item in (*opened.markdown, *opened.caption)]
                     + [item.help or "" for item in opened.number_input])
    for absent in ("PFA", "11.8 dBm", "hypothesis"):
        assert absent not in shown


def test_physical_route_from_an_empty_field_to_a_result(opened):
    app, columns = opened, len(opened.warning)
    _set(app, "selectbox", "eom_model", "physical")
    assert "waits for Index β" in _warnings(app) and "Shown: nominal route" in _warnings(app)
    assert "(nominal V_π)" in _table(app)

    _set(app, "number_input", "em_index", 1.2)
    text = _table(app)
    assert "| EOM index β (assumed) | 1.2 |" in text and "+3.72 dB" in text
    assert len(app.warning) == columns

    _set(app, "selectbox", "em_drive", "em_ratio")
    assert "waits for Carrier : seed" in _warnings(app)
    _set(app, "number_input", "em_ratio", 5.0)
    text = _table(app)
    assert "| EOM index β (from line ratio) | 0.8" in text
    # Beyond the carrier null the drive is unusual enough to say so.
    _set(app, "selectbox", "em_side", "above")
    assert "above the carrier null" in _warnings(app) and "−" in _table(app)

    next(button for button in app.button if button.label == "Reset").click().run()
    assert not app.exception
    assert _stored(app) == page._defaults(PAPER_PROFILE)
    for name in ("eom_model", "em_drive", "em_side"):
        widget = app.selectbox(key=page._widget_key(name))
        assert widget.value == eom.DEFAULTS[name] and widget.proto.set_value, name
    assert app.number_input(key=page._widget_key("em_index")).value is None


def test_impossible_inputs_keep_the_nominal_route():
    state = dict(eom.DEFAULTS, eom_model="physical", em_index=-1.0)
    model, inputs, message = eom.route(state.get)
    assert (model, inputs) == ("effective", None)
    assert "not negative" in message and message.endswith("Shown: nominal route.")
    state.update(em_drive="em_ratio", em_ratio=5.0)
    model, inputs, message = eom.route(state.get)
    assert (model, message) == ("physical", None) and inputs.index_origin == "line ratio"


def test_controls_without_effect_leave_the_optic_editor():
    assert page._without_effect("effective", "effective") == ()
    assert page._without_effect("effective", "physical") == ("eom_rf_dbm",)
    assert set(page._without_effect("physical", "physical")) == {
        *page.ETALON_KEYS, "eom_rf_dbm"}
