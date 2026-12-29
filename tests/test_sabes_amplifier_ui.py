"""Amplifier section of the SABES page (TA08), driven through the real app.

    python -m pytest -q tests/test_sabes_amplifier_ui.py
"""
from pathlib import Path

import pytest

from gabes.optical_amplifier import DistributedLaw, OnePoleLaw
from gabes_ui.sabes import amplifier, page
from sabes import bridge
from sabes.presets import PAPER_PROFILE, profile_settings

ROOT = Path(__file__).resolve().parents[1]
GAIN = "| TA small-signal gain (calculated, nominal inputs) | 20.2 dB |"
EXAMPLE = dict(ta_op_threshold_a=0.5, ta_op_slope=1.0, ta_op_saturation_mw=8.0)
ALONG_CHIP = dict(ta_di_transparency_a=0.4, ta_di_slope=1.1, ta_di_saturation_mw=150.0)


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


def _table(app, text="Residual carrier"):
    return next((item.value for item in app.markdown if text in item.value), "")


def _set(app, kind, name, value):
    widget = getattr(app, kind)(key=page._widget_key(name))
    (widget.select if kind == "selectbox" else widget.set_value)(value).run()
    assert not app.exception


def _warnings(app):
    return " ".join(item.value for item in app.warning)


def _route(**changes):
    state = amplifier.DEFAULTS | dict(ta_model="physical", ta_current_a=2.0) | changes
    return amplifier.route(state.__getitem__)


def test_opening_the_page_changes_nothing(opened, monkeypatch):
    assert _stored(opened) == page._defaults(PAPER_PROFILE)
    monkeypatch.setattr(page.st, "session_state", {
        page._key(name): value for name, value in _stored(opened).items()})
    settings, detection = page._current()
    assert settings.ta_model == "effective" and settings.ta_physical is None
    page_key, base_key = (
        bridge.solve_key(bridge.run(s, None, d, solve=False).params)
        for s, d in ((settings, detection), profile_settings(PAPER_PROFILE)))
    assert page_key == base_key


def test_default_view_shows_two_calculated_numbers_and_no_bench_text(opened):
    text = _table(opened)
    assert GAIN in text
    assert ("| Relative input change that reaches the TA output (calculated, nominal "
            "inputs) | 0.34 |") in text
    assert not _table(opened, "Broad light / line")
    group = next(item for item in opened.expander if item.label == "Physical TA")
    assert group.proto.expanded is False
    shown = " ".join([item.value for item in (*opened.markdown, *opened.caption)]
                     + [item.help or "" for item in opened.number_input])
    for absent in ("LDC50", "hypothesis", "TA10"):
        assert absent not in shown


def test_physical_route_from_empty_fields_to_a_result(opened):
    app, before = opened, len(opened.warning)
    _set(app, "selectbox", "ta_model", "physical")
    assert ("waits for threshold, slope, saturation input. Shown: nominal route."
            in _warnings(app)) and GAIN in _table(app)
    for name, value in EXAMPLE.items():
        _set(app, "number_input", name, value)
    # 1.0 W/A over 2.0 A above threshold and 8 mW: a gain of 250.
    assert "(calculated, assumed inputs) | 24.0 dB |" in _table(app)
    assert len(app.warning) == before and not _table(app, "Broad light of the TA")

    _set(app, "selectbox", "ta_ase", "noise_figure")
    assert "waits for noise figure" in _warnings(app) and GAIN in _table(app)
    _set(app, "number_input", "ta_ase_nf_db", 6.0)
    broad = _table(app, "Density next to the line")
    # Nothing was said about the coupling, so the number is a lower estimate.
    assert broad.count("lower estimate") >= 6 and "bound" not in broad
    assert "Broad light / line" not in broad
    _set(app, "number_input", "ta_ase_coupling_pct", 50.0)
    broad = _table(app, "Density next to the line")
    assert "lower estimate" not in broad and "| common | amplifier | -165.8" in broad

    _set(app, "selectbox", "ta_ase", "share")
    _set(app, "number_input", "ta_ase_share_pct", 3.0)
    broad = _table(app, "Broad light / line")
    assert "| common | amplifier | 3.09 % | upper bound |" in broad
    assert "Density" not in broad

    next(button for button in app.button if button.label == "Reset").click().run()
    assert not app.exception
    assert _stored(app) == page._defaults(PAPER_PROFILE)
    for name in ("ta_model", "ta_law", "ta_ase"):
        widget = app.selectbox(key=page._widget_key(name))
        assert widget.value == amplifier.DEFAULTS[name] and widget.proto.set_value, name
    assert app.number_input(key=page._widget_key("ta_op_slope")).value is None


def test_fields_become_the_inputs_of_the_model():
    model, inputs, message = _route(**EXAMPLE)
    assert (model, message) == ("physical", None)
    assert inputs.law == OnePoleLaw(0.5, 1.0, 0.008) and inputs.ase is None
    _, inputs, _ = _route(ta_law="distributed", ta_ase="share", ta_ase_share_pct=0.5,
                          ta_ase_plane="behind fibre", **ALONG_CHIP)
    assert inputs.law == DistributedLaw(0.4, 1.1, 0.15)
    assert (inputs.ase.share, inputs.ase.plane) == (0.005, "behind fibre")
    _, inputs, _ = _route(ta_ase="density", ta_ase_density_dbc=-150.0, **EXAMPLE)
    assert inputs.ase.density.per_hz == pytest.approx(1e-15, rel=1e-12)
    assert inputs.ase.density.origin == "assumed"


@pytest.mark.parametrize("changes, text", (
    (dict(ta_op_slope=0.0), "slope"),
    (dict(ta_op_threshold_a=2.5), "no amplification at this TA current"),
    (dict(ta_law="distributed", **ALONG_CHIP, ta_current_a=0.3), "no amplification"),
    (dict(ta_ase="noise_figure", ta_ase_nf_db=2.0), "at least 3 dB"),
    (dict(ta_ase="noise_figure", ta_ase_nf_db=6.0, ta_ase_coupling_pct=0.0), "coupling"),
    (dict(ta_ase="share", ta_ase_share_pct=100.0), "between 0 and 1")))
def test_impossible_inputs_keep_the_nominal_route(changes, text):
    model, inputs, message = _route(**(EXAMPLE | changes))
    assert (model, inputs) == ("effective", None)
    assert text in message and message.endswith("Shown: nominal route.")
