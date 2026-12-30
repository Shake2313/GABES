"""Conditions preserve the PSR model IDs, FWM control state and optical inputs."""

from pathlib import Path
import subprocess
import sys

import pytest
from streamlit.testing.v1 import AppTest

from gabes import fwm_gain_calibration
from gabes.schemes import fwm, psr, psr_rf
from gabes_ui.conditions import condition_layout


def test_psr_rf_selectors_keep_velocity_and_distinct_atomic_inputs():
    app = AppTest.from_string("""
import streamlit as st
from gabes.schemes.psr import PSRScheme
from gabes_ui.conditions import render_conditions, render_power_inputs
scheme = PSRScheme()
for key, value in dict(scheme.defaults(), obe_velocity_m_s=12., prop_velocity_m_s=-7.).items():
    st.session_state.setdefault('psr__' + key, value)
specs = scheme.param_schema()
st.session_state['params'] = render_conditions(scheme, specs)
render_power_inputs(scheme, specs)
""", default_timeout=15).run()

    def choose(title, value):
        selector, = [box for box in app.selectbox if box.label == title]
        selector.select(value).run()
        assert not app.exception and not app.error and not app.warning
        return app.session_state["params"]

    def velocity_editor():
        return [field.value for field in app.text_input if field.label.startswith("Axial atomic velocity")]

    assert app.session_state["params"]["calculation"] == psr.CONDITIONAL
    assert len([field for field in app.text_input if field.label.startswith("Carrier intensity")]) == 1
    assert choose("Calculation", "Steady state")["calculation"] == psr.FULL_OBE
    assert velocity_editor() == ["12"]
    assert choose("Calculation", "RF")["calculation"] == psr_rf.THERMAL_RF_MODEL
    assert not velocity_editor()
    assert choose("Velocity", "Single")["calculation"] == psr_rf.RF_MODEL
    assert velocity_editor() == ["12"]
    propagated = choose("Propagation", "Propagated")
    assert propagated["calculation"] == psr_rf.PROPAGATED_RF_MODEL
    assert propagated["prop_velocity_model"] == "single"
    assert velocity_editor() == ["-7"]
    assert choose("Velocity", "Thermal")["prop_velocity_model"] == "thermal"
    assert not velocity_editor()
    assert choose("Propagation", "Uniform")["calculation"] == psr_rf.THERMAL_RF_MODEL
    assert choose("Calculation", "Conditional") == dict(
        psr.PSRScheme().defaults(), obe_velocity_m_s=12., prop_velocity_m_s=-7.)


def _groups(scheme, params):
    main, advanced, claimed = condition_layout(
        scheme, scheme.param_schema(), params, scheme.atom_conditions(params)["fields"])
    return ({group["title"]: (tuple(sp.name for sp in fields), title)
             for group, fields, title in main + advanced}, claimed)


@pytest.mark.parametrize("calibration,show_exact", [
    (None, False),
    (fwm_gain_calibration.MODEL_LAB_CURRENT, False),
    (fwm_gain_calibration.MODEL_LITERATURE, True),
])
def test_fwm_seeded_groups_keep_readouts_and_hide_inactive_controls(calibration, show_exact):
    scheme = fwm.FWMScheme()
    params = dict(scheme.defaults(), seeded_gain_model=fwm.SEEDED_GAIN_ZEEMAN24,
                  experimental_gain_calibration=bool(calibration), exact_readout_coordinates=True)
    if calibration:
        params["gain_calibration_model"] = calibration
    original = params.copy()
    groups, claimed = _groups(scheme, params)
    assert params == original
    assert groups["Readout"][0] == ("squeezing_view", "noise_channel")  # A08 selector
    assert groups["Pump Beam"][0] == ("pump_mw", "pump_waist_um")
    assert groups["Seed Beam"][0] == ("probe_uw", "probe_waist_um")
    assert groups["Seed noise"][0] == ("seed_classical_rin_scaled", "seed_shot_noise_b")
    assert groups["Detection"][0] == ("after_cell_eff_pct", "qe_pct", "jasperse_loss_pct",
                                      "eta_probe_pct", "eta_conjugate_pct")
    assert "86.94 %" in groups["Detection"][1]
    assert {"seeded_gain_model", "exact_readout_coordinates"} <= claimed
    gain_choice = "gain_calibration_model" if calibration else "seeded_gain_model"
    assert groups["Gain"][0] == ("experimental_gain_calibration", gain_choice)
    assert not {"Uncalibrated gain", "Jasperse model"} & groups.keys()
    assert ("Numerics" in groups) == show_exact


def test_fwm_conditions_follow_presets_calibration_and_mode():
    # Isolate browser component stubs from the other Streamlit tests.
    script = """
from unittest.mock import patch
import streamlit as st
from streamlit.testing.v1 import AppTest
from gabes.schemes import fwm

with patch.object(st.components.v2, "component", return_value=lambda *a, **kw: {}):
    from gabes_ui import scrub
    scrub._MOUNTABLE = False  # Use the native TPD editor in AppTest.
    app = AppTest.from_file("streamlit_app.py", default_timeout=90)
    app.query_params["scheme"] = "fwm"
    app.run()

    def inspect(seeded=True):
        assert not app.exception and not app.error
        buttons = app.get("button_group")
        # AppTest serializes single-selection buttons as lists on rerun.
        for button in buttons:
            if not isinstance(button.value, list):
                button.set_value([] if button.value is None else [button.value])
        keys = [(widget.key or "").split("-refresh-", 1)[0]
                for widget in [*buttons, *app.slider, *app.selectbox]]
        assert keys.count("fwm___mode_control") == 1
        assert not app.sidebar.selectbox and not app.sidebar.get("button_group")
        assert keys.count("conditions-fwm-squeezing_view") == keys.count("fwm__tpd-display") == int(seeded)
        assert keys.count("fwm__phase_detail") == keys.count("fwm__topology") == int(not seeded)
        rows = [item.value for item in app.main.markdown if "class='g-derived-value'" in item.value]
        assert len(rows) == (3 if seeded else 0)
        assert all("Unavailable" not in row for row in rows)
        return rows

    def calibration():
        control, = [w for w in app.checkbox if w.label == "Empirical gain calibration"]
        return control

    def group(label):
        popup, = [p for p in app.get("popover") if p.proto.popover.label.startswith(label)]
        return popup

    original = inspect()
    assert not any(p.proto.popover.label == "Advanced" for p in app.get("popover"))
    assert group("Atom").text_input(key="conditions-fwm-temp_c").value == "107"
    assert group("Gain").selectbox(key="conditions-fwm-seeded_gain_model").value == fwm.SEEDED_GAIN_LUMPED
    group("Detection").text_input(key="conditions-fwm-jasperse_loss_pct").set_value("2.5").run()
    inspect()
    assert app.session_state["fwm__jasperse_loss_pct"] == 2.5
    readout = group("Readout").selectbox(key="conditions-fwm-squeezing_view")
    readout.select(fwm.SQUEEZING_QUADRATURE_PHASE).run()
    inspect()
    assert app.session_state["fwm__squeezing_view"] == fwm.SQUEEZING_QUADRATURE_PHASE
    next(box for box in app.selectbox if box.label == "Defaults").select("builtin:0").run()
    assert all(a != b for a, b in zip(original, inspect()))
    assert calibration().value
    assert not any(w.label == "Uncalibrated gain model" for w in app.selectbox)
    # Red branch. The saved v1 key holds internal delta, the slider shows lab TPD.
    delta = fwm.FWMScheme().presets()[0].values["tpd"]
    assert app.session_state["fwm__tpd"] == delta
    assert app.slider(key="fwm__tpd-display").value == -delta

    calibration().uncheck().run()
    inspect()
    selector, = [w for w in app.selectbox if w.label == "Uncalibrated gain model"]
    selector.select(fwm.SEEDED_GAIN_ZEEMAN24).run()
    inspect()
    calibration().check().run()
    inspect()
    assert not any(w.label == "Uncalibrated gain model" for w in app.selectbox)
    calibration().uncheck().run()
    inspect()
    restored, = [w for w in app.selectbox if w.label == "Uncalibrated gain model"]
    assert restored.value == fwm.SEEDED_GAIN_ZEEMAN24

    mode, = [b for b in app.get("button_group") if b.label == "Mode"]
    mode.set_value([fwm.MODE_BIPHOTON]).run()
    inspect(seeded=False)
    group("Topology").selectbox(key="fwm__topology").select(fwm.TOPOLOGY_CS_BTW).run()
    inspect(seeded=False)
    assert app.session_state["fwm__biphoton_temp_c"] == 75.0
    group("Topology").selectbox(key="fwm__cs_channel").select(fwm.CS_CHANNEL_795).run()
    inspect(seeded=False)
    assert app.session_state["fwm__cs_channel"] == fwm.CS_CHANNEL_795
    app.selectbox(key="fwm__topology").select(fwm.TOPOLOGY_DIAMOND).run()
    inspect(seeded=False)

    def idler():
        return next(row.value for row in app.caption if row.value.startswith("Idler "))

    assert "761.70196" in idler()
    assert sum(field.label.startswith("Diamond ") for field in app.text_input) == 3
    app.session_state["fwm__diamond_idler_nm"] = 761.702
    app.run()
    inspect(seeded=False)
    assert "761.702" in idler() and "fixed" in idler()
    app.text_input(key="conditions-fwm-diamond_signal_nm").set_value("796").run()
    inspect(seeded=False)
    assert "761.702" in idler()
    next(b for b in app.button if b.label == "Calculate idler from energy conservation").click().run()
    inspect(seeded=False)
    assert "760.78623" in idler()
    assert app.session_state["fwm__diamond_idler_nm"] is None
    app.text_input(key="conditions-fwm-diamond_signal_nm").set_value("300").run()
    assert not app.exception and any("positive idler frequency" in e.value for e in app.error)
    for button in app.get("button_group"):
        if not isinstance(button.value, list):
            button.set_value([] if button.value is None else [button.value])
    app.text_input(key="conditions-fwm-diamond_signal_nm").set_value("795").run()
    inspect(seeded=False)
    assert "761.70196" in idler()
"""
    subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[1],
                   check=True, timeout=240)


def test_biphoton_uses_coupling_scale_and_keeps_preset_selectors():
    scheme = fwm.FWMScheme()
    params = dict(scheme.defaults(), mode=fwm.MODE_BIPHOTON)
    groups, claimed = _groups(scheme, params)
    assert "mode" not in claimed
    assert groups["Topology"][0] == ("topology",)
    cs, _ = _groups(scheme, dict(params, topology=fwm.TOPOLOGY_CS_BTW))
    assert cs["Topology"][0] == ("topology", "cs_channel")
    assert "×" in groups["Coupling Beam"][1] and "mW" not in groups["Coupling Beam"][1]
    assert groups["Collection"][0] == ("signal_angle_deg", "idler_angle_offset_deg")
    assert "Diamond wavelengths" not in groups
    assert "Seed Beam" not in groups


def test_diamond_wavelengths_show_current_idler_beside_three_editors():
    scheme = fwm.FWMScheme()
    defaults = scheme.recommended_defaults({"topology": fwm.TOPOLOGY_DIAMOND})[fwm.MODE_BIPHOTON]
    for signal, idler_text in [(795., "761.70196"), (796., "760.78623")]:
        params = dict(defaults, diamond_signal_nm=signal)
        groups, _ = _groups(scheme, params)
        assert groups["Diamond wavelengths"][0] == (
            "diamond_pump_nm", "diamond_coupling_nm", "diamond_signal_nm")
        group, = [g for g in scheme.condition_groups(params) if g["title"] == "Diamond wavelengths"]
        assert idler_text in group["note"] and "nm" in group["note"]
