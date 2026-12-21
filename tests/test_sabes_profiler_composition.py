"""B7 P0/P1: the profiler's own composition, its provenance and the cell import."""
import json

import pytest

from gabes import species
from gabes_ui.sabes import beam_profiler as ui

APP = """
import streamlit as st
show = st.checkbox("Show profiler", key="show_profiler", value=True)
from gabes_ui.sabes import beam_profiler
from sabes.beamline import build_source_chain
from sabes.presets import LAB_PROFILE, profile_calibration, profile_settings
settings, _ = profile_settings(LAB_PROFILE)
chain = build_source_chain(settings, profile_calibration(LAB_PROFILE))
if show:
    beam_profiler.render_profiler(chain, temperature_c=settings.cell_temp_c, cell_length_m=.0125)
"""


@pytest.fixture
def app(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(ui, "cache_version", lambda: "composition-fixture-v1")
    app = AppTest.from_string(APP, default_timeout=20).run()
    assert not app.exception
    return app


def _captions(app):
    return " ".join(c.value for c in app.caption)


def test_states_and_records():
    natural = 100*species.RB85.abundance
    assert ui.composition_state(0.) == "pure_rb87"
    assert ui.composition_state(100.) == "pure_rb85"
    assert ui.composition_state(natural) == "natural"
    assert ui.composition_state(42.) == "user_set"
    record = ui.composition_record(0., ui.COMPOSITION_DEFAULT)
    assert record["state"] == "pure_rb87" and record["rb87_percent"] == 100.
    assert "not taken from the cell" in record["provenance"]
    with pytest.raises(ValueError, match="origin"):
        ui.composition_record(0., "somewhere")


def test_default_is_pure_rb87_and_independent_of_the_cell(app):
    assert app.selectbox(key=ui.key("composition")).value == ui.COMPOSITION_CHOICES[0]
    assert app.number_input(key=ui.key("rb85_percent")).value == 0.
    assert "independent profiler default (pure" in _captions(app)


def test_natural_and_user_set_states_are_shown(app):
    app.selectbox(key=ui.key("composition")).set_value("Natural Rb").run()
    assert not app.exception
    assert app.number_input(key=ui.key("rb85_percent")).value == pytest.approx(
        100*species.RB85.abundance)
    assert "natural abundance chosen in the profiler" in _captions(app)
    app.number_input(key=ui.key("rb85_percent")).set_value(42.).run()
    assert app.selectbox(key=ui.key("composition")).value == "User-set"
    assert "set by the user in the profiler" in _captions(app)
    app.selectbox(key=ui.key("composition")).set_value(ui.COMPOSITION_CHOICES[0]).run()
    assert app.number_input(key=ui.key("rb85_percent")).value == 0.


def test_export_metadata_carries_the_composition_record():
    record = ui.composition_record(ui.NATURAL_RB85_PERCENT, ui.COMPOSITION_NATURAL)
    text = json.dumps(record, allow_nan=False)
    assert json.loads(text)["state"] == "natural"
