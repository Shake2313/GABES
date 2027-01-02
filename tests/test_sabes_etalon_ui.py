"""Etalon section of the SABES page (ET09), driven through the real app.

    python -m pytest -q tests/test_sabes_etalon_ui.py
"""
import re
from dataclasses import replace
from pathlib import Path

import pytest

from gabes_ui.sabes import etalons, page
from sabes import bridge
from sabes.beamline import SetupSettings, build_source_chain
from sabes.etalon_stage import etalon_record
from sabes.presets import PAPER_PROFILE, PROFILES, profile_settings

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


def _tables(app):
    return "\n".join(item.value for item in app.markdown
                     if "Residual carrier" in item.value or "| Detuning |" in item.value)


def _set(app, kind, name, value):
    widget = getattr(app, kind)(key=page._widget_key(name))
    return (widget.select if kind == "selectbox" else widget.set_value)(value)


def _press(app, label):
    next(button for button in app.button if button.label == label).click().run()
    assert not app.exception


def _assert_sent_to_browser(app, names):
    """The browser keeps what it shows unless the script marks a value as set."""
    for name in names:
        key, stored = page._widget_key(name), app.session_state[page._key(name)]
        kind = ("selectbox" if name in ("etalon_model", "et_cascade", "et_material")
                else "checkbox" if name == "et_fibre_loss" else "number_input")
        widget = getattr(app, kind)(key=key)
        assert app.session_state[key] == widget.value == stored, name
        assert widget.proto.set_value, name


def test_opening_the_page_changes_nothing(opened, monkeypatch):
    assert _stored(opened) == page._defaults(PAPER_PROFILE)
    monkeypatch.setattr(page.st, "session_state", {
        page._key(name): value for name, value in _stored(opened).items()})
    settings, detection = page._current()
    assert settings.etalon_model == "effective" and settings.etalon_physical is None
    base, base_detection = profile_settings(PAPER_PROFILE)
    page_key, base_key = (
        bridge.solve_key(bridge.run(s, None, d, solve=False).params)
        for s, d in ((settings, detection), (base, base_detection)))
    assert page_key == base_key


def test_default_view_adds_read_only_columns_and_labels(opened):
    text = _tables(opened)
    assert "Slope at seed (calculated)" in text
    assert "calibrated · floor fitted" in text and "no light returns" in text
    for absent in ("Reflected", "Absorbed", "median", "ΔT", "silica"):
        assert absent not in text
    group = next(item for item in opened.expander if item.label == "Physical etalons")
    assert group.proto.expanded is False
    # No material, thickness or mirror is suggested.
    for name in ("et_thickness_mm", "et_r1_pct", "et_peak_detuning_ghz_1"):
        assert opened.number_input(key=page._widget_key(name)).value is None
    assert opened.selectbox(key=page._widget_key("et_material")).value is None


def test_only_the_material_can_be_left_empty(opened):
    for name, empty in (("et_material", True), ("etalon_model", False),
                        ("et_cascade", False)):
        proto = opened.selectbox(key=page._widget_key(name)).proto
        # The browser offers its clear button to a choice without a default.
        assert proto.HasField("default") != empty, name


def test_one_gigahertz_is_shown_as_a_temperature():
    chain = bridge.run(replace(SetupSettings(), etalon_detune_ghz=(1.0, -0.4714, 0.0)),
                       solve=False).chain
    header, rows = etalons.stage_table(chain, "fused silica")
    assert header[2] == "≈ ΔT (fused silica, calculated)"
    assert rows[0][1:3] == ["+1 GHz", "−0.418 K"]
    # The slope includes the fitted floor: 1.736 per GHz at this detuning.
    assert rows[1][3] == "−0.174 %/MHz"
    assert rows[2][1:] == ["0 GHz", "0 K", "0 %/MHz"]
    for material in (None, "air gap"):
        header, rows = etalons.stage_table(chain, material)
        assert header == ["Etalon", "Detuning", "Slope at seed (calculated)"]
        assert rows[2] == ["3", "0 GHz", "0 %/MHz"]


def test_physical_route_from_empty_fields_to_a_result(opened, monkeypatch):
    app = opened
    _set(app, "selectbox", "etalon_model", "physical").run()
    waiting = " ".join(item.value for item in app.warning)
    assert "waits for material, thickness" in waiting and "Shown: calibrated route" in waiting
    assert "calibrated · floor fitted" in _tables(app)

    _set(app, "selectbox", "et_material", "fused silica").run()
    assert "≈ ΔT (fused silica, calculated)" in _tables(app)
    _press(app, "Match calibrated etalon")
    mirror = lambda: app.number_input(key=page._widget_key("et_r1_pct"))
    assert mirror().label.endswith("· calculated")
    _assert_sent_to_browser(app, ("et_thickness_mm", "et_r1_pct", "et_r2_pct",
                                  "et_loss1_pct", "et_loss2_pct"))
    for index in etalons.STAGES:
        _set(app, "number_input", f"et_temperature_c_{index}", 40.0)
    app.run()
    _press(app, "Peaks are on the seed now")
    _assert_sent_to_browser(app, [f"et_{field}_{index}" for index in etalons.STAGES
                                  for field in ("peak_detuning_ghz", "peak_temperature_c",
                                                "peak_tilt_deg")])
    text = _tables(app)
    assert "calculated · peaks measured" in text and "≈ ΔT (calculated)" in text
    assert "| 1 | 0 GHz | 0 K | 0 %/MHz | 80 % |" in text
    assert not any("etalon route" in item.value for item in app.warning)

    _set(app, "number_input", "et_temperature_c_1", 40.1).run()
    assert "| 1 | −0.239 GHz | +0.1 K |" in _tables(app)

    _set(app, "selectbox", "et_cascade", "phase_averaged").run()
    assert "median over gap phases" in _tables(app)
    # A rule and the inputs that exclude it are never offered together.
    beam = lambda: app.number_input(key=page._widget_key("et_beam_radius_mm"))
    assert beam().disabled
    _set(app, "selectbox", "et_cascade", "isolated").run()
    _set(app, "number_input", "et_beam_radius_mm", 0.5).run()
    rules = app.selectbox(key=page._widget_key("et_cascade")).options
    assert not beam().disabled and etalons.CASCADES["phase_averaged"] not in rules
    assert "calculated · peaks measured" in _tables(app)
    _set(app, "number_input", "et_r1_pct", 84.0).run()
    assert not mirror().label.endswith("· calculated")

    app.checkbox(key=page._widget_key("et_fibre_loss")).check().run()
    _press(app, "Reset")
    assert _stored(app) == page._defaults(PAPER_PROFILE)
    shown = [name for name in etalons.DEFAULTS
             if name not in ("et_calculated", "et_gap_ppm_per_k")]
    _assert_sent_to_browser(app, shown)

    # The screen offers one profile; switching must still clear these fields.
    monkeypatch.setattr(page, "VISIBLE_PROFILES", PROFILES)
    _set(app, "selectbox", "et_material", "N-BK7").run()
    other = next(name for name in PROFILES if name != PAPER_PROFILE)
    app.selectbox(key=page._key("profile")).select(other).run()
    assert not app.exception
    assert app.selectbox(key=page._widget_key("et_material")).value is None
    _assert_sent_to_browser(app, shown)
    app.selectbox(key=page._key("profile")).select(PAPER_PROFILE).run()  # for the next test


def test_tables_have_as_many_headings_as_columns(opened):
    tables = [item.value for item in opened.markdown if "\n|---" in item.value]
    assert any("Eout/Ein" in table for table in tables)
    for table in tables:
        lines = table[table.index("|"):].splitlines()
        counts = {len(re.findall(r"(?<!\\)\|", line)) for line in lines if line[:1] == "|"}
        assert len(counts) == 1, lines[0]


def test_a_message_does_not_move_the_tabs(opened):
    def place(app):
        return next(index for index, block in app.main.children.items()
                    if block.type == "tab_container")

    app = opened
    before, count = place(app), len(app.warning)
    _set(app, "selectbox", "etalon_model", "physical").run()
    assert len(app.warning) == count + 1 and place(app) == before
    _press(app, "Reset")
    assert len(app.warning) == count and place(app) == before


def test_impossible_inputs_keep_the_calibrated_route():
    state = dict(etalons.DEFAULTS, etalon_model="physical", et_material="fused silica",
                 et_thickness_mm=6.0, et_r1_pct=99.0, et_r2_pct=85.0, et_loss1_pct=2.0)
    for index in etalons.STAGES:
        state[f"et_peak_detuning_ghz_{index}"] = -2.1
        state[f"et_peak_temperature_c_{index}"] = 40.0
    model, inputs, message = etalons.route(state.get)
    assert (model, inputs) == ("effective", None)
    assert "R + loss" in message and message.endswith("Shown: calibrated route.")
    state["et_loss1_pct"] = 0.5
    model, inputs, message = etalons.route(state.get)
    assert (model, message) == ("physical", None)
    assert inputs.stages[2].reference.temperature_c == 40.0


def _complete(**changes):
    state = dict(etalons.DEFAULTS, etalon_model="physical", et_material="fused silica",
                 et_thickness_mm=6.0, et_r1_pct=84.0, et_r2_pct=84.0)
    for index in etalons.STAGES:
        state[f"et_peak_detuning_ghz_{index}"] = -2.1
        state[f"et_peak_temperature_c_{index}"] = 40.0
    return dict(state, **changes)


@pytest.mark.parametrize("changes, words", [
    (dict(et_beam_radius_mm=0.0), "beam radius"),
    (dict(et_beam_radius_mm=-0.5), "beam radius"),
    (dict(et_rate_ghz_per_k=0.0), "rate of zero"),
    (dict(et_tilt_deg_2=89.0), "tilt"),
    (dict(et_peak_tilt_deg_3=-95.0), "tilt"),
    (dict(et_thickness_mm=1e-4), "thickness"),
    (dict(et_loss1_pct=16.0), "let some light through"),
    (dict(et_r1_pct=99.9999, et_r2_pct=99.9999, et_beam_radius_mm=0.5), "too close to one"),
    (dict(et_r1_pct=99.9999, et_r2_pct=99.9999, et_figure_rad=0.03), "too close to one"),
])
def test_entry_without_a_meaning_is_named_and_not_calculated(changes, words):
    model, inputs, message = etalons.route(_complete(**changes).get)
    assert (model, inputs) == ("effective", None)
    assert words in message and message.endswith("Shown: calibrated route.")


@pytest.mark.parametrize("changes", [
    dict(et_r1_pct=99.99, et_r2_pct=99.99),
    dict(et_r1_pct=99.9999, et_r2_pct=99.9999, et_cascade="phase_averaged"),
    dict(et_r1_pct=99.9, et_r2_pct=99.9, et_beam_radius_mm=0.5),
    dict(et_material="air gap", et_gap_ppm_per_k=0.0),
    dict(et_tilt_deg_1=30.0, et_thickness_mm=100.0),
])
def test_unusual_entry_gives_a_complete_result(changes):
    state = _complete(**changes)
    model, inputs, message = etalons.route(state.get)
    assert (model, message) == ("physical", None)
    settings = replace(SetupSettings(), etalon_model=model, etalon_physical=inputs)
    chain = build_source_chain(settings)
    header, rows = etalons.stage_table(chain, state["et_material"])
    etalons.purity_rows(chain)
    etalon_record(settings, chain)
    assert ("≈ ΔT (calculated)" in header) == (state["et_material"] != "air gap")
    assert all(len(row) == len(header) for row in rows) and "nan" not in str(rows)


def test_section_holds_no_optics():
    source = (ROOT / "gabes_ui" / "sabes" / "etalons.py").read_text(encoding="utf-8")
    assert "import math" not in source and "numpy" not in source
    assert "gabes.etalon" not in source.replace("sabes.etalon_stage", "")
