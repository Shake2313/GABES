"""Absorption conditions preserve the physical inputs through display-only changes."""
import pytest
from streamlit.testing.v1 import AppTest

from gabes import schemes
from gabes.od_model import PUMP_GROUP, od_fit_conditions
from gabes.schemes import sas_axial
from gabes.schemes.absorption import LAMBDA_GENERIC, LAMBDA_JOINT_MAXWELL
from gabes.schemes.sas import FIELD_HISTORY_TRANSIT
from gabes_ui.conditions import condition_layout


def _layout(scheme, params, *, measured=False):
    specs = [s for s in scheme.param_schema() if not measured or s.group != PUMP_GROUP]
    main, advanced, _ = condition_layout(
        scheme, specs, params, scheme.atom_conditions(params)["fields"])
    return {group.get("title"): ([sp.name for sp in fields], title)
            for group, fields, title in main + advanced}


def test_od_beams_own_power_and_waist_and_csv_only_exposes_probe():
    scheme = schemes.get("sas")
    params = dict(scheme.defaults(), waist_mm=.12, probe_waist_mm=.66,
                  od_transit_model=FIELD_HISTORY_TRANSIT, probe_power_uw=5.)
    saved = params.copy()
    solve_keys = scheme.solve_param_keys(params)
    groups = _layout(scheme, params)
    assert groups["Pump Beam"] == (["pump_power_mw", "waist_mm"], "Pump Beam | 0.5 mW · w 0.12 mm")
    assert groups["Probe Beam"] == (["probe_power_uw", "probe_waist_mm"], "Probe Beam | 5 µW · w 0.66 mm")
    assert not scheme.inline_condition_names(params)
    assert scheme.model_comparison_parameter == "pump_power_mw"
    assert "Magnetic field" not in groups
    measured = od_fit_conditions(params)
    groups = _layout(scheme, measured, measured=True)
    assert "Pump Beam" not in groups
    assert groups["Probe Beam"][0] == [
        "probe_power_uw", "probe_waist_mm", "od_probe_azimuth_deg", "od_probe_ellipticity_deg"]
    assert groups["Magnetic field"][0] == ["od_field_x_ut", "od_field_y_ut", "od_field_z_ut"]
    assert params == saved and scheme.solve_param_keys(params) == solve_keys


def test_axial_profile_keeps_conflicting_saved_span_repairable():
    scheme = schemes.get("sas")
    params = dict(scheme.defaults(), cell_propagation=sas_axial.SEGMENTED,
                  axial_pump_depletion=True)
    def fields(**changes):
        return _layout(scheme, dict(params, **changes))["Axial profile"][0]
    assert "axial_pump_depletion" in fields()
    assert "axial_pump_depletion" not in fields(pump_power_mw=0.)
    assert "axial_temperature_span_c" not in fields()
    assert "axial_temperature_span_c" in fields(constrain_doppler_temp=False)
    assert "axial_temperature_span_c" in fields(axial_temperature_span_c=4.)
    assert params["axial_pump_depletion"] is True


@pytest.mark.parametrize("choice,axis", [
    ("Coupling power", "coupling_power_mw"), ("Beam angle", "beam_angle_mrad"),
    ("Detuning map", "coupling_detuning_mhz")])
def test_lambda_beam_group_excludes_only_the_active_comparison_editor(choice, axis):
    scheme = schemes.get("lambda")
    params = dict(scheme.defaults(), lambda_compare=choice)
    assert scheme.inline_condition_names(params) == (axis,)
    group, title = _layout(scheme, params)["Coupling Beam"]
    assert set(group) == {"coupling_power_mw", "coupling_diameter_mm",
                          "beam_angle_mrad", "coupling_detuning_mhz"} - {axis}
    assert "Ø 1 mm" in title


def test_lambda_returns_to_saved_line_and_allows_replayed_angle_controls():
    app = AppTest.from_string("""
import streamlit as st
from gabes import schemes
from gabes_ui.conditions import render_conditions, render_comparison_controls, render_power_inputs
scheme = schemes.get('lambda')
for key, value in dict(scheme.defaults(), line='D2', species='Generic',
                       doppler='off', lambda_compare='Beam angle',
                       angled_doppler_model='Joint Maxwell (reference)').items():
    st.session_state.setdefault('lambda__'+key, value)
specs = scheme.param_schema()
render_conditions(scheme, specs)
render_comparison_controls(scheme, specs)
render_power_inputs(scheme, specs)
""").run(timeout=15)
    def box(label):
        return next(widget for widget in app.selectbox if widget.label == label)
    assert not app.exception
    assert box("Atom").value == LAMBDA_GENERIC
    assert any(w.proto.popover.label == "Atom · Generic D1" for w in app.get("popover"))
    assert not any(w.label == "Transition line" for w in app.selectbox)
    assert app.session_state["lambda__line"] == "D2"
    box("Atom").select("Rb").run()
    assert box("Transition line").value == "D2"
    assert box("Compare").value == "Beam angle"
    box("Compare").select("Coupling power").run()
    assert "Beam angle" not in box("Compare").options
    assert not any(w.label.startswith("Beam angle mismatch") for w in app.text_input)
    box("Doppler (vapor motion)").select("on").run()
    assert "Beam angle" in box("Compare").options
    assert box("Angled Doppler model").value == LAMBDA_JOINT_MAXWELL
    box("Compare").select("Beam angle").run()
    box("Angled Doppler model").select("Scalar").run()
    assert not app.exception
    assert app.session_state["lambda__angled_doppler_model"] == "Scalar"
    assert LAMBDA_JOINT_MAXWELL not in box("Angled Doppler model").options
