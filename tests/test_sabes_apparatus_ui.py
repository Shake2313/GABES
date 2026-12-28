"""Apparatus profiles reach the page's live controls and survive reruns."""
from dataclasses import fields
import math

import pytest


from gabes_ui.sabes import page  # noqa: E402
from sabes.presets import (LAB_PROFILE, PAPER_PROFILE, power_targets,  # noqa: E402
                           profile_calibration, profile_settings)


@pytest.fixture
def state(monkeypatch):
    state = {}
    monkeypatch.setattr(page.st, "session_state", state)
    return state


def _assert_settings_match(actual, expected):
    for field in fields(expected):
        value = getattr(expected, field.name)
        current = getattr(actual, field.name)
        if isinstance(value, float) and math.isnan(value):
            assert math.isnan(current), field.name
        elif isinstance(value, (int, float, tuple)):
            assert current == pytest.approx(value), field.name
        else:
            assert current == value, field.name


def test_first_session_selects_sim_gold_and_passes_its_profile_to_live_settings(state):
    page._seed_session_state()
    assert page._selected_profile() == PAPER_PROFILE
    assert page._table_parts() == (page.layout.PART1, page.SIM_GOLD_PHYSICAL_LAYOUT)
    assert set(page.PROFILES) == {LAB_PROFILE, PAPER_PROFILE}
    settings, detection = page._current()
    expected_settings, expected_detection = profile_settings(PAPER_PROFILE)
    _assert_settings_match(settings, expected_settings)
    _assert_settings_match(detection, expected_detection)
    assert state[page._key("use_recorded_waists")] is False
    assert state[page._key("use_recorded_detection")] is False
    assert state[page._key("_version")] == page.SETTINGS_VERSION


def test_live_calibration_uses_lab_nel_then_keeps_only_allowed_hand_edits(state):
    state[page._key("profile")] = LAB_PROFILE
    page._seed_session_state()
    calibration = page._session_calibration()
    assert calibration.value("t_noise_eater") == 0.928
    assert calibration.get("t_noise_eater").provenance == "lab"
    page._seed_transmission_state(calibration)
    state[page._key("t_noise_eater")] = 0.81
    # A retired duplicate EOM transmission must never enter the active model.
    state[page._key("t_eom")] = 0.1
    edited = page._session_calibration()
    assert edited.value("t_noise_eater") == 0.81
    assert edited.get("t_noise_eater").provenance == "hand"
    assert edited.value("t_eom") == calibration.value("t_eom")
    assert calibration.value("t_noise_eater") == 0.928


def test_switching_profile_clears_hand_edits_and_optic_state_but_keeps_selection(state):
    state[page._key("profile")] = LAB_PROFILE
    page._seed_session_state()
    state[page._key("eom_rf_dbm")] = 10.0
    state[page._key("t_noise_eater")] = 0.2
    state[page._key("selected")] = "bpd"
    state[page._key("open_optic")] = "bpd"
    state[page._key("_solver_error")] = "old error"
    parts = (*page.layout.LAYOUTS, page.SIM_GOLD_PHYSICAL_LAYOUT)
    for part in parts:
        state[page._probe_key(part.key)] = [20.0, 30.0]
        state[page._key(f"inspect_{part.key}")] = "bpd"
    state[page._key("profile")] = PAPER_PROFILE
    page._profile_changed()
    page._seed_session_state()
    assert page._selected_profile() == PAPER_PROFILE
    assert page._key("t_noise_eater") not in state
    for name in ("selected", "open_optic", "_solver_error"):
        assert page._key(name) not in state
    for part in parts:
        assert page._probe_key(part.key) not in state
        assert page._key(f"inspect_{part.key}") not in state
    settings, detection = page._current()
    expected_settings, expected_detection = profile_settings(PAPER_PROFILE)
    _assert_settings_match(settings, expected_settings)
    _assert_settings_match(detection, expected_detection)
    assert settings.pump_waist_override_um is None
    assert settings.seed_waist_override_um is None
    assert detection.post_cell_transmission_override is None
    assert detection.qe_pct_override is None
    assert page._session_calibration().to_dict() == profile_calibration(
        PAPER_PROFILE).to_dict()


def test_same_version_rerun_preserves_live_controls_and_overrides(state):
    state[page._key("profile")] = LAB_PROFILE
    page._seed_session_state()
    edits = {"eom_rf_dbm": 13.5, "cell_temp_c": 119.0,
             "pump_waist_override_um": 570.0,
             "post_cell_transmission_override": 0.92,
             "qe_pct_override": 87.5, "t_lens_probe": 0.88}
    for name, value in edits.items():
        state[page._key(name)] = value
    page._seed_session_state()
    page._seed_transmission_state(page._session_calibration())
    settings, detection = page._current()
    assert settings.eom_rf_dbm == 13.5
    assert settings.cell_temp_c == 119.0
    assert settings.pump_waist_override_um == 570.0
    assert detection.post_cell_transmission_override == 0.92
    assert detection.qe_pct_override == 87.5
    assert page._session_calibration().value("t_lens_probe") == 0.88
    # Turning off recorded inputs must restore the underlying optical model,
    # while retaining the numeric widget contents for a later re-enable.
    state[page._key("use_recorded_waists")] = False
    state[page._key("use_recorded_detection")] = False
    settings, detection = page._current()
    assert settings.pump_waist_override_um is None
    assert detection.post_cell_transmission_override is None
    assert state[page._key("pump_waist_override_um")] == 570.0
    assert state[page._key("post_cell_transmission_override")] == 0.92


@pytest.mark.parametrize("profile", (LAB_PROFILE, PAPER_PROFILE))
def test_reset_restores_the_selected_profile_without_switching_it(state, profile):
    state[page._key("profile")] = profile
    page._seed_session_state()
    state[page._key("eom_rf_dbm")] = 9.5
    state[page._key("use_recorded_waists")] = profile != LAB_PROFILE
    state[page._key("t_noise_eater")] = 0.4
    page._reset_defaults()
    assert page._selected_profile() == profile
    assert page._key("t_noise_eater") not in state
    actual_settings, actual_detection = page._current()
    expected_settings, expected_detection = profile_settings(profile)
    _assert_settings_match(actual_settings, expected_settings)
    _assert_settings_match(actual_detection, expected_detection)


def test_inverse_controls_use_lab_targets_current_calibration_and_sequential_angles(
        state, monkeypatch):
    state[page._key("profile")] = LAB_PROFILE
    page._seed_session_state()
    state[page._key("t_noise_eater")] = 0.84
    calls = []

    def solve(name, answer):
        def run(target, settings, calibration):
            calls.append((name, target, settings, calibration))
            return answer
        return run

    monkeypatch.setattr(page, "solve_split_angle_deg", solve("split", 11.123456))
    monkeypatch.setattr(page, "solve_seed_polarizer_deg", solve("polarizer", 22.234567))
    monkeypatch.setattr(page, "solve_seed_trim_deg", solve("trim", 33.345678))
    page._apply_solved_knobs()
    assert [item[0] for item in calls] == ["split", "polarizer", "trim"]
    assert [item[1] for item in calls] == pytest.approx(power_targets(LAB_PROFILE))
    assert all(item[3].value("t_noise_eater") == 0.84 for item in calls)
    assert calls[1][2].hwp_split_deg == 11.123456
    assert calls[2][2].seed_polarizer_deg == 22.234567
    assert state[page._key("hwp_split_deg")] == 11.1235
    assert state[page._key("seed_polarizer_deg")] == 22.2346
    assert state[page._key("seed_trim_hwp_deg")] == 33.3457


def test_optional_paper_controls_remain_numeric_but_panels_accept_none(
        state, monkeypatch):
    state[page._key("profile")] = PAPER_PROFILE
    page._seed_session_state()
    rendered, controls = [], []
    monkeypatch.setattr(page.st, "markdown", lambda text, **kwargs: rendered.append(text))
    monkeypatch.setattr(page.st, "caption", lambda *args, **kwargs: None)
    monkeypatch.setattr(page.st, "button", lambda *args, **kwargs: False)

    class Container:
        def number_input(self, label, **kwargs):
            assert kwargs["key"].startswith(page._widget_key(""))
            assert isinstance(state[kwargs["key"]], (int, float))
            controls.append((label, kwargs))

    settings, detection = page._current()
    for node in ("seed_l2", "pump_l2", "bpd"):
        page._render_optic_panel(page.layout.PART2, node, settings, detection)
    for name in ("pump_waist_override_um", "seed_waist_override_um",
                 "post_cell_transmission_override", "qe_pct_override"):
        page._render_control(Container(), name)
    assert len(controls) == 4
    assert all(kwargs["disabled"] for _label, kwargs in controls)
    assert sum(text.count("model default") for text in rendered) == 4


def test_widget_callbacks_preserve_model_edits_after_transient_keys_disappear(state):
    state[page._key("profile")] = LAB_PROFILE
    page._seed_session_state()
    for name, value in (("post_cell_transmission_override", 0.92),
                        ("use_recorded_detection", False)):
        state[page._widget_key(name)] = value
        page._copy_widget(name)
        del state[page._widget_key(name)]
    page._seed_session_state()
    assert state[page._key("post_cell_transmission_override")] == 0.92
    assert state[page._key("use_recorded_detection")] is False
    assert page._current()[1].post_cell_transmission_override is None
    state[page._widget_key("post_cell_transmission_override")] = 0.5
    page._reset_defaults()
    assert page._widget_key("post_cell_transmission_override") not in state
    assert state[page._key("post_cell_transmission_override")] == 0.9709
    assert state[page._key("use_recorded_detection")] is True


def test_real_streamlit_editor_keeps_edits_when_widgets_are_removed_and_recreated():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_string("""
import streamlit as st
from gabes_ui.sabes import page
st.session_state.setdefault(page._key("profile"), page.LAB_PROFILE)
page._seed_session_state()
st.checkbox("Show editor", key="show_editor", value=True)
st.button("Reset", on_click=page._reset_defaults)
if st.session_state["show_editor"]:
    page._render_bool_control("Use recorded efficiency", "use_recorded_detection")
    page._render_control(st, "post_cell_transmission_override")
settings, detection = page._current()
st.write("Active transmission", detection.post_cell_transmission_override)
""", default_timeout=10)
    app.run()
    assert not app.exception
    field = page._widget_key("post_cell_transmission_override")
    flag = page._widget_key("use_recorded_detection")
    assert app.number_input(key=field).value == 0.9709
    assert app.checkbox(key=flag).value is True
    app.number_input(key=field).set_value(0.92).run()
    assert not app.exception
    assert app.session_state[page._key("post_cell_transmission_override")] == 0.92

    app.checkbox(key="show_editor").uncheck().run()
    assert not app.exception
    assert len(app.number_input) == 0
    assert field not in app.session_state
    assert flag not in app.session_state
    assert app.session_state[page._key("post_cell_transmission_override")] == 0.92
    app.checkbox(key="show_editor").check().run()
    assert not app.exception
    assert app.number_input(key=field).value == 0.92

    app.checkbox(key=flag).uncheck().run()
    assert app.number_input(key=field).disabled is True
    assert app.session_state[page._key("use_recorded_detection")] is False
    app.checkbox(key="show_editor").uncheck().run()
    app.checkbox(key="show_editor").check().run()
    assert not app.exception
    assert app.checkbox(key=flag).value is False
    assert app.number_input(key=field).value == 0.92

    app.checkbox(key="show_editor").uncheck().run()
    app.button[0].click().run()
    assert app.session_state[page._key("profile")] == LAB_PROFILE
    assert app.session_state[page._key("post_cell_transmission_override")] == 0.9709
    app.checkbox(key="show_editor").check().run()
    assert not app.exception
    assert app.number_input(key=field).value == 0.9709
    assert app.checkbox(key=flag).value is True
    assert not app.warning



@pytest.fixture(scope="module")
def sabes_app():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file("streamlit_app.py", default_timeout=300)
    app.query_params["app"] = "sabes"
    app.run()
    assert not app.exception
    return app


def _bound(app):
    """{stored name: element} of every control on the page that has a stored value."""
    prefix = page._widget_key("")
    return {item.key[len(prefix):]: item for kind in
            ("number_input", "selectbox", "radio", "checkbox") for item in getattr(app, kind)
            if (item.key or "").startswith(prefix)}


def _press(app, label):
    next(button for button in app.button if button.label == label).click().run()
    assert not app.exception


def _assert_shown(app, names):
    """The browser takes a value for a known key only where the script sets it."""
    items = _bound(app)
    for name in names:
        assert items[name].value == app.session_state[page._key(name)], name
        assert items[name].proto.set_value, name


def test_reset_and_profile_reach_every_control_on_the_bench(sabes_app, monkeypatch):
    # The screen offers one profile; switching must still reach every control.
    monkeypatch.setattr(page, "VISIBLE_PROFILES", page.PROFILES)
    app, key = sabes_app, page._widget_key
    app.selectbox(key=key("instrument")).select("Spectrum analyser").run()
    app.radio(key=key("sa_mode")).set_value("Bench").run()
    app.radio(key=key("sa_bench_source")).set_value("Explicit powers").run()
    changed = {"sa_bench_start_mhz": 0.4, "sa_bench_stop_mhz": 3.2, "sa_bench_points": 301,
               "sa_bench_averages": 7, "sa_bench_bypass_mw": 2.5, "sa_bench_marker_mhz": 1.9,
               "sa_bench_sa_floor_dbm_hz": -140.0, "sa_bench_rin_dbc_hz": -141.0,
               "sa_bench_probe_uw": 12.0, "sa_bench_conj_uw": 13.0}
    for name, value in changed.items():
        app.number_input(key=key(name)).set_value(value)
    app.selectbox(key=key("sa_bench_rbw_khz")).set_value(1.0)
    app.selectbox(key=key("sa_bench_vbw_khz")).set_value(1.0)
    app.selectbox(key=key("sa_bench_unit")).select("dBm/Hz")
    app.checkbox(key=key("sa_bench_single_arms")).check()
    app.run()
    assert not app.exception
    for name, value in changed.items():
        assert app.session_state[page._key(name)] == value
        assert _bound(app)[name].value == value
    # A shorter span moves the marker on screen and keeps the stored one.
    app.number_input(key=key("sa_bench_stop_mhz")).set_value(1.5).run()
    assert _bound(app)["sa_bench_marker_mhz"].value == 1.5
    assert app.session_state[page._key("sa_bench_marker_mhz")] == 1.9

    _press(app, "Reset")
    assert {name: app.session_state[page._key(name)] for name in page._defaults()} \
        == page._defaults(PAPER_PROFILE)
    _assert_shown(app, ("instrument",))

    app.selectbox(key=key("instrument")).select("Wavemeter").run()
    app.selectbox(key=page._key("profile")).select(LAB_PROFILE).run()
    assert not app.exception
    assert app.session_state[page._key("instrument")] == page.INSTRUMENTS[0]
    _assert_shown(app, ("instrument",))
    app.selectbox(key=page._key("profile")).select(PAPER_PROFILE).run()


def test_bench_record_stays_off_the_screen(sabes_app):
    app = sabes_app
    assert "Apparatus & wiring" not in [tab.label for tab in app.tabs]
    text = "\n".join(str(item.value) for item in (*app.markdown, *app.caption))
    assert "2026-10-" not in text and "user_2026" not in text


def test_optic_details_show_the_bench_record_for_the_lab_profile_only(state, monkeypatch):
    lines = []
    monkeypatch.setattr(page.st, "markdown", lines.append)
    monkeypatch.setattr(page.st, "caption", lines.append)
    page._render_hardware_details("bpd")
    assert not lines
    state[page._key("profile")] = LAB_PROFILE
    page._render_hardware_details("bpd")
    assert any("PDB450A" in line for line in lines)


def test_automatic_sweep_time_is_shown_and_the_manual_one_kept(sabes_app):
    app, key = sabes_app, page._widget_key
    app.selectbox(key=key("instrument")).select("Spectrum analyser").run()
    app.radio(key=key("sa_mode")).set_value("Bench").run()
    app.checkbox(key=key("sa_bench_swt_auto")).uncheck().run()
    app.number_input(key=key("sa_bench_swt_s")).set_value(2.5).run()
    app.checkbox(key=key("sa_bench_swt_auto")).check().run()
    automatic = app.number_input(key=key("sa_bench_swt_s"))
    assert automatic.disabled and automatic.value != 2.5
    assert app.session_state[page._key("sa_bench_swt_s")] == 2.5
    app.checkbox(key=key("sa_bench_swt_auto")).uncheck().run()
    assert app.number_input(key=key("sa_bench_swt_s")).value == 2.5
    _press(app, "Reset")


def test_buttons_reach_the_open_editor_of_an_optic():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_string("""
import streamlit as st
from gabes_ui.sabes import page
page._seed_session_state()
page._seed_transmission_state(page._session_calibration())
st.button("Solve knobs", on_click=page._apply_solved_knobs)
st.button("Reset", on_click=page._reset_defaults)
for name in ("hwp_split_deg", "seed_polarizer_deg", "seed_trim_hwp_deg"):
    page._render_control(st, name)
page._render_bool_control("Use recorded efficiency", "use_recorded_detection")
""", default_timeout=60).run()
    knobs = ("hwp_split_deg", "seed_polarizer_deg", "seed_trim_hwp_deg")
    for name in knobs:
        field = app.number_input(key=page._widget_key(name))
        field.set_value(field.value + 3.0)
    app.checkbox(key=page._widget_key("use_recorded_detection")).uncheck().run()
    _press(app, "Solve knobs")
    _assert_shown(app, knobs)
    solved = [_bound(app)[name].value for name in knobs]
    for name in knobs:
        field = app.number_input(key=page._widget_key(name))
        field.set_value(field.value + 3.0)
    app.run()
    _press(app, "Reset")
    _assert_shown(app, (*knobs, "use_recorded_detection"))
    assert [_bound(app)[name].value for name in knobs] != solved


def test_instrument_and_profiler_choice_survive_canvas_rerun():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_string("""
import streamlit as st
from gabes_ui.sabes import page
page._seed_session_state()
if st.checkbox("Render instrument", key="show", value=True):
    instrument = page._render_mode_choice(
        st.selectbox, "instrument", "Instrument", page.INSTRUMENTS)
    if instrument == "Beam profiler":
        page._render_mode_choice(st.radio, "profiler_model", "Profiler model",
                                 ("Gaussian optics", "Sim Gold appearance"))
""").run()
    instrument = page._widget_key("instrument")
    profiler = page._widget_key("profiler_model")
    app.selectbox(key=instrument).select("Beam profiler").run()
    app.radio(key=profiler).set_value("Sim Gold appearance").run()
    app.checkbox(key="show").uncheck().run()
    assert instrument not in app.session_state
    assert profiler not in app.session_state
    app.checkbox(key="show").check().run()
    assert not app.exception
    assert app.selectbox(key=instrument).value == "Beam profiler"
    assert app.radio(key=profiler).value == "Sim Gold appearance"
