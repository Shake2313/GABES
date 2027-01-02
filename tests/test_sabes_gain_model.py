"""SABES with 24-level atoms: the selected point is the gain of the whole beams."""
from dataclasses import replace
import json

import numpy as np
import pytest

from gabes.schemes import fwm
from sabes import beam_picture, bridge
from sabes.beamline import SetupSettings

LUMPED = dict(seeded_gain_model=fwm.SEEDED_GAIN_LUMPED)


@pytest.fixture(scope="module")
def whole():
    return bridge.run(SetupSettings())


def test_the_default_is_the_whole_beam_gain(whole):
    assert whole.params["seeded_gain_model"] == fwm.SEEDED_GAIN_ZEEMAN24
    assert whole.gains == pytest.approx((14.04, 13.31), abs=.05)


def test_the_lumped_selection_keeps_its_plane_wave_gain():
    result = bridge.run(SetupSettings(), **LUMPED)
    point = result.observables["gain_operating_point"]
    assert "plane_wave" not in point and "seeded_whole_beam_gain" not in result.raw
    assert result.curve_gains == result.gains


def test_the_point_is_the_whole_beam_and_the_curve_the_plane_wave(whole):
    point = whole.observables["gain_operating_point"]
    checked = beam_picture.through_cell(
        beam_picture.entrance_beams(whole.chain, whole.params), beam_picture.medium(whole.params),
        beam_picture.cell_length_m(whole.params)).value
    seed = 1e-6*whole.params["probe_uw"]
    assert whole.gains == pytest.approx((checked.beams["probe"].power_w/seed,
                                         checked.beams["conjugate"].power_w/seed), rel=1e-12)
    curve = whole.gain_curve
    at = [np.interp(whole.params["tpd"], curve["internal_delta_mhz"], curve[key])
          for key in ("G_s", "G_c")]
    assert whole.curve_gains == pytest.approx(at, rel=.05)
    assert point["gain_basis"] == "whole-beam power gain"
    assert point["whole_beam"]["record"]["status"] == "tolerance met"


def test_noise_and_detector_use_the_same_gain(whole):
    noise = whole.observables["noise_operating_point"]
    assert (noise["input_G_s"], noise["input_G_c"]) == whole.gains
    row = np.ones_like(whole.raw["G_s"])
    direct = fwm.experimental_jasperse_readout(
        whole.raw, whole.params, gains=dict(G_s=whole.gains[0]*row, G_c=whole.gains[1]*row))
    assert np.median(direct["NF"]) == pytest.approx(whole.noise_factor, rel=1e-6)
    plane = bridge.noise_observables(
        {k: v for k, v in whole.raw.items() if k != "seeded_whole_beam_gain"}, whole.params)
    assert plane["gain_operating_point"]["G_s"] == whole.curve_gains[0]
    # The conjugate arm holds nothing but amplified light.
    lumped = bridge.run(SetupSettings(), **LUMPED)
    power = [next(a.power_w for a in r.readout.arms if a.name == "conjugate") for r in (whole, lumped)]
    assert power[0]/power[1] == pytest.approx(whole.gains[1]/lumped.gains[1], rel=1e-9)


def test_a_refusal_keeps_the_plane_wave_and_says_so(whole, monkeypatch):
    def refuse(*_):
        raise ValueError("seed too strong")
    gain = beam_picture.operating_gain(whole.chain, whole.params, refuse)
    raw = dict(whole.raw, seeded_whole_beam_gain=gain)
    result = replace(whole, raw=raw, observables=bridge.noise_observables(raw, whole.params))
    assert result.gains == whole.curve_gains
    assert result.observables["gain_operating_point"]["gain_basis"] == "atomic-medium power gain"
    assert any("seed too strong" in text for text in result.warnings)


def test_a_gain_of_another_detuning_is_not_taken(whole):
    gain = dict(whole.raw["seeded_whole_beam_gain"], internal_delta_mhz=whole.params["tpd"]+1.)
    with pytest.raises(ValueError, match="another two-photon detuning"):
        bridge.noise_observables(dict(whole.raw, seeded_whole_beam_gain=gain), whole.params)


@pytest.mark.parametrize("change", [dict(experimental_gain_calibration=True), dict(pump_mw=0.),
                                    dict(probe_uw=0.), dict(seeded_gain_model=fwm.SEEDED_GAIN_LUMPED)])
def test_no_whole_beam_without_its_atoms_or_light(whole, change):
    assert bridge.uses_whole_beam(whole.params)
    assert not bridge.uses_whole_beam({**whole.params, **change})


def test_the_figure_draws_both_and_the_export_keeps_the_record(whole):
    figure = fwm.FWMScheme().observables(whole.raw, whole.params)["figure"]
    axis = figure.axes[0]
    assert [t.get_text() for t in axis.get_legend().get_texts()].count("Probe, whole beam") == 1
    assert axis.collections[-1].get_offsets()[0][1] == pytest.approx(whole.gains[0])
    probe = axis.lines[0].get_ydata()
    # The marker stands apart; the inserted sample of the curve is the plane wave.
    assert whole.curve_gains[0] in probe and whole.gains[0] not in probe
    assert whole.gain_referred_noise_db not in figure.axes[1].lines[0].get_ydata()
    from sabes.session_export import json_value
    evidence = json.loads(json.dumps(json_value(whole.readout_evidence), allow_nan=False))
    assert evidence["gain"]["operating_point"]["whole_beam"]["record"]["status"] == "tolerance met"


@pytest.fixture
def app():
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(Path(__file__).resolve().parents[1]/"streamlit_app.py"),
                            default_timeout=300)
    app.query_params["app"] = "sabes"
    return app.run()


def _shown(app):
    assert not app.exception
    return next(m.value for m in app.markdown if "Gain G_s / G_c" in m.value)


def _gain_choice(app):
    return next(g for g in app.get("button_group") if g.label == "Gain model")


def _button(app, label):
    return next(b for b in app.button if b.label == label)


def test_the_page_switches_the_gain_and_reset_brings_the_default_back(app):
    from gabes_ui.sabes import page

    assert "14.04 / 13.31" in _shown(app)
    choice = _gain_choice(app)
    assert [option.content for option in choice.proto.options] == ["24-level", "Lumped (legacy)"]
    choice.set_value(fwm.SEEDED_GAIN_LUMPED).run()
    assert "1.06 / 0.12" in _shown(app)
    _button(app, "Reset").click().run()
    assert app.session_state[page._key("seeded_gain_model")] == fwm.SEEDED_GAIN_ZEEMAN24
    assert "14.04 / 13.31" in _shown(app)


def test_the_gain_model_survives_the_rest_of_the_page(app, monkeypatch):
    """It moved into the bar (D43). Neither the part, the theme, another click on the
    chosen model nor a visit to GABES may change it."""
    from gabes_ui.sabes import page

    def kept():
        assert app.session_state[page._key("seeded_gain_model")] == fwm.SEEDED_GAIN_LUMPED
        assert _gain_choice(app).value == fwm.SEEDED_GAIN_LUMPED
        assert "1.06 / 0.12" in _shown(app)

    assert not app.sidebar.children
    _gain_choice(app).set_value(fwm.SEEDED_GAIN_LUMPED).run()
    kept()
    setup = next(r for r in app.radio if r.label == "Setup")
    setup.set_value(setup.options[1]).run()
    kept()
    app.toggle(key="gabes_dark_theme").set_value(True).run()
    assert app.query_params["theme"] == ["dark"]
    kept()
    _gain_choice(app).set_value([]).run()           # a click on the chosen one clears it
    kept()
    import streamlit as st
    monkeypatch.setattr(st, "_bidi_component", lambda *a, **k: {})      # no browser here
    _button(app, "Back to GABES").click().run()
    assert "app" not in app.query_params and app.query_params["theme"] == ["dark"]
    _button(app, "SABES").click().run()
    assert app.query_params["app"] == ["sabes"] and app.query_params["theme"] == ["dark"]
    kept()
