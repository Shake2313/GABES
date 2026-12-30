"""
SABES page wiring: control coverage, the three compute tiers, and routing.

    python -m pytest -q tests/test_sabes_page.py

The tier claim is tested through `bridge.solve_key`, not through wall-clock
timing: a knob belongs to tier A or C exactly when it leaves the solve key alone,
and that is a property of the code rather than of the machine it runs on.
"""
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent

from gabes.schemes import fwm  # noqa: E402
from sabes import bridge  # noqa: E402
from sabes.beamline import SetupSettings, build_source_chain  # noqa: E402
from sabes.calibration import default_calibration  # noqa: E402
from sabes.detection import DetectionSettings  # noqa: E402

from gabes_ui.sabes import page as sabes_page  # noqa: E402


# ------------------------------------------------------------------ controls

@pytest.mark.parametrize("lab_tpd", [-200., -8., 0., 16., 200.])
def test_signal_generator_control_uses_the_lab_sign(monkeypatch, lab_tpd):
    state = {sabes_page._key(k): v for k, v in sabes_page._defaults().items()}
    state[sabes_page._key("eom_offset_mhz")] = lab_tpd
    monkeypatch.setattr(sabes_page.st, "session_state", state)
    settings, _ = sabes_page._current()
    assert "Lab TPD" in sabes_page.CONTROLS["eom_offset_mhz"][0]
    assert settings.eom_frequency_hz == 3_035_732_439. + lab_tpd * 1e6
    assert settings.lab_tpd_mhz == lab_tpd
    assert settings.tpd_mhz == -lab_tpd


def test_every_control_names_a_real_setting_field():
    known = {f.name for f in fields(SetupSettings)}
    known |= {f.name for f in fields(DetectionSettings)}
    known |= {"eom_offset_mhz"} | set(sabes_page.ETALON_KEYS)
    for name, (label, unit, low, high, step, help_text) in \
            sabes_page.CONTROLS.items():
        assert name in known, f"{name} is not a settings field"
        assert label and help_text, f"{name} is missing label or help"
        assert low < high and step > 0


def test_defaults_cover_every_control_and_land_on_the_paper_point():
    defaults = sabes_page._defaults()
    for name in sabes_page.CONTROLS:
        assert name in defaults, name
    # The generator control is an offset from the hyperfine splitting, and the
    # default offset is the Sim 2025 lab TPD of -8 MHz (internal delta +8 MHz).
    assert defaults["eom_offset_mhz"] == pytest.approx(-8.0, abs=1e-6)
    assert "resolution" not in defaults
    # The shared etalon knob is gone; each stage carries its own.
    assert "etalon_detune_ghz" not in defaults
    for name in sabes_page.ETALON_KEYS:
        assert name in defaults


def test_every_control_is_owned_by_an_optic_on_the_drawing():
    """Stage D's whole point: the sidebar no longer holds the parameters.

    A knob no optic claims would be unreachable once the sidebar stops listing
    them, so this is the check that keeps the drawing complete.
    """
    orphans = set(sabes_page.CONTROLS) - sabes_page._owned_parameters()
    assert not orphans, f"no optic owns: {sorted(orphans)}"


def test_eom_and_etalon_throughput_have_no_duplicate_transmission_control():
    by_id = {node.id: node for part in sabes_page.layout.LAYOUTS
             for node in part.nodes}
    assert by_id["eom"].transmission_key == ""
    for name in ("etalon_1", "etalon_2", "etalon_3"):
        assert by_id[name].transmission_key == ""
        assert by_id[name].params


def test_session_calibration_changes_only_editable_overrides(monkeypatch):
    base = default_calibration()
    editable = next(name for name in sabes_page._editable_transmission_keys()
                    if base.get(name).verified)
    state = {
        sabes_page.SESSION_PREFIX + editable: base.value(editable),
        sabes_page.SESSION_PREFIX + "t_lens_probe": 0.75,
        # Hidden duplicate from an older session must not affect the EOM model.
        sabes_page.SESSION_PREFIX + "t_eom": 0.10,
    }
    monkeypatch.setattr(sabes_page.st, "session_state", state)
    calibration = sabes_page._session_calibration()
    assert calibration.get(editable).provenance == base.get(editable).provenance
    assert calibration.value("t_lens_probe") == pytest.approx(0.75)
    assert calibration.get("t_lens_probe").provenance == "hand"
    assert calibration.value("t_eom") == base.value("t_eom")


def test_solve_knobs_uses_the_session_calibration(monkeypatch):
    sentinel = object()
    seen = []
    monkeypatch.setattr(sabes_page.st, "session_state", {})
    monkeypatch.setattr(sabes_page, "_current",
                        lambda: (SetupSettings(), DetectionSettings()))
    monkeypatch.setattr(sabes_page, "_session_calibration", lambda: sentinel)

    def solved(value):
        def solve(target, settings, calibration):
            seen.append(calibration)
            return value
        return solve

    monkeypatch.setattr(sabes_page, "solve_split_angle_deg", solved(10.0))
    monkeypatch.setattr(sabes_page, "solve_seed_polarizer_deg", solved(20.0))
    monkeypatch.setattr(sabes_page, "solve_seed_trim_deg", solved(30.0))
    sabes_page._apply_solved_knobs()
    assert seen == [sentinel, sentinel, sentinel]


def test_the_sidebar_no_longer_carries_the_parameter_wall():
    """Parameters live on their optic; the sidebar keeps only global controls.

    Checked as a property rather than a widget count: the sidebar may render a
    parameter *only* as the orphan fallback, which a healthy build never enters.
    """
    source = (ROOT / "gabes_ui" / "sabes" / "page.py").read_text(encoding="utf-8")
    sidebar = source[source.index("def _render_sidebar"):
                     source.index("def _owned_parameters")]
    assert "st.number_input" not in sidebar
    assert sidebar.count("_render_control") == 1        # the fallback only
    assert sidebar.index("if orphans:") < sidebar.index("_render_control")
    assert "Click it in the" in sidebar          # points at the drawing instead
    # And the fallback is empty in this build, so nothing is actually listed.
    assert not set(sabes_page.CONTROLS) - sabes_page._owned_parameters()


# ---------------------------------------------------------- production canvas

def test_canvas_events_round_trip_through_the_real_table_state(monkeypatch):
    """Production optic and table clicks survive without the retired spike."""
    state = {}
    monkeypatch.setattr(sabes_page.st, "session_state", state)

    optic = {"seq": 1, "kind": sabes_page.canvas_module.KIND_OPTIC,
             "id": "cell"}
    assert sabes_page._handle_canvas_event(optic, "part2") is True
    assert state[sabes_page._key("selected")] == "cell"
    assert state[sabes_page._key("open_optic")] == "cell"
    assert sabes_page._handle_canvas_event(optic, "part2") is False

    # A remounted iframe's first click is new even when its counter restarts.
    remounted = dict(optic, instance="remounted-frame")
    assert sabes_page._handle_canvas_event(remounted, "part2") is True
    assert sabes_page._handle_canvas_event(remounted, "part2") is False

    point = {"seq": 2, "kind": sabes_page.canvas_module.KIND_POINT,
             "x": 12.5, "y": 34.0}
    assert sabes_page._handle_canvas_event(point, "part2") is True
    assert state[sabes_page._probe_key("part2")] == [12.5, 34.0]
    assert state[sabes_page._key("selected")] is None


# --------------------------------------------------------------- the tiers

def _params(settings=None, detection=None, **overrides):
    return bridge.run(settings or SetupSettings(),
                      detection=detection or DetectionSettings(),
                      solve=False, **overrides).params


def test_detection_knobs_never_touch_the_solve_key():
    """Tier C: lenses, defocus and iris must not trigger a Bloch solve.

    External transmission and QE belong only to the readout, including clipping.
    """
    base = bridge.solve_key(_params())
    for detection in (DetectionSettings(probe_lens_focal_mm=400.0),
                      DetectionSettings(conjugate_lens_focal_mm=250.0),
                      DetectionSettings(pd_defocus_mm=30.0),
                      DetectionSettings(pump_leakage_dbm=-40.0),
                      DetectionSettings(eom_unwanted_rin_db_per_hz=-80.0)):
        assert bridge.solve_key(_params(detection=detection)) == base, detection


def test_pump_leakage_is_a_readout_input_not_a_solve_input():
    """It changes what the analyser shows, never what the atoms do."""
    base = bridge.solve_key(_params())
    leaky = bridge.solve_key(
        _params(detection=DetectionSettings(pump_leakage_dbm=-30.0)))
    assert leaky == base


def test_cell_facing_knobs_do_change_the_solve_key():
    base = bridge.solve_key(_params())
    for settings in (replace(SetupSettings(), cell_temp_c=125.0),
                     replace(SetupSettings(), opd_ghz=1.2),
                     replace(SetupSettings(), hwp_split_deg=14.0),
                     replace(SetupSettings(), seed_telescope_f1_mm=250.0),
                     replace(SetupSettings(), dmirror_separation_mm=5.0)):
        assert bridge.solve_key(_params(settings)) != base, settings


def test_the_generator_is_navigate_only():
    """TPD moves the readout along an already-solved curve, so it must not
    re-solve -- the same two-tier split GABES uses for its own TPD slider."""
    base = bridge.solve_key(_params())
    moved = replace(SetupSettings(),
                    eom_frequency_hz=SetupSettings().eom_frequency_hz + 3e6)
    assert bridge.solve_key(_params(moved)) == base
    assert _params(moved)["tpd"] != _params()["tpd"]


def test_quantisation_absorbs_knob_noise_without_hiding_real_change():
    """A nudge far below any physical significance is a cache hit."""
    base = bridge.solve_key(_params())
    nudged = replace(SetupSettings(),
                     hwp_split_deg=SetupSettings().hwp_split_deg + 1e-7)
    assert bridge.solve_key(_params(nudged)) == base
    real = replace(SetupSettings(),
                   hwp_split_deg=SetupSettings().hwp_split_deg + 0.05)
    assert bridge.solve_key(_params(real)) != base


def test_quantised_parameters_are_what_actually_gets_solved():
    """Displayed and solved values must be the same number, not near-equal."""
    params = _params()
    for key, step in bridge.PARAM_GRID.items():
        value = params[key]
        assert abs(value / step - round(value / step)) < 1e-6, key


def test_solve_key_holds_only_recompute_knobs():
    params = _params()
    keys = {k for k, _ in bridge.solve_key(params)}
    recompute = set(fwm.FWMScheme().recompute_keys())
    assert keys <= recompute | {"mode"} | set(bridge.SOLVE_AUDIT_KEYS)
    assert "tpd" not in keys
    for essential in ("opd", "temp_c", "pump_mw", "pump_waist_um"):
        assert essential in keys
    for readout in ("qe_pct", "after_cell_eff_pct", "loss_pct"):
        assert readout not in keys
    assert "resolution" not in keys
    legacy_key = bridge.solve_key(dict(params, resolution=fwm.FIDELITY_ULTRA))
    assert dict(legacy_key)["resolution"] == fwm.FIDELITY_ULTRA


def test_cached_solve_key_preserves_eom_audit_metadata():
    params = _params()
    reconstructed = fwm.FWMScheme().defaults()
    reconstructed.update(dict(bridge.solve_key(params)))
    raw = fwm.FWMScheme().compute(reconstructed)
    ledger = raw["eom_seed_spectrum"]
    assert ledger["provenance"] == params["eom_seed_spectrum_provenance"]
    assert ledger["status"] == "unsupported"
    assert ledger["application"] == "unapplied"


def test_page_routes_global_noise_only_to_the_post_cell_balanced_analyser():
    source = (ROOT / "gabes_ui" / "sabes" / "page.py").read_text(encoding="utf-8")
    block = source[source.index('if choice == "Spectrum analyser"'):
                   source.index("raise KeyError(choice)")]
    assert 'reading.link.beam in ("probe", "conjugate")' in block
    assert "pump_leakage_dbm=(detection.pump_leakage_dbm" in block
    assert "eom_noise=(readout.eom_noise" in block


def test_scope_scan_uses_the_selected_twin_gain_and_current_path_power(
        monkeypatch):
    chain = build_source_chain()
    raw = {
        "probe_axis_GHz": np.array([-1.0, 0.0, 1.0]),
        "G_s": np.array([50.0, 50.0, 50.0]),
        "G_c": np.array([1.0, 2.0, 3.0]),
    }
    result = SimpleNamespace(
        raw=raw, gains=(15.0, 2.0), chain=chain,
        geometry=SimpleNamespace(optics_transmission=1.0, arms=()),
    )
    reading = SimpleNamespace(
        link=SimpleNamespace(beam="conjugate"),
        beam=sabes_page._twin_states(result)["conjugate"],
    )
    detector = sabes_page.instruments.Photodiode(
        responsivity_a_per_w=0.5, transimpedance_v_per_a=2.0,
        monitor_gain_v_per_a=2.0)
    signal = detector.convert(reading.beam)
    monkeypatch.setattr(
        sabes_page.st, "session_state",
        {sabes_page._key("scope_mode"): "Scan"})

    trace = sabes_page._scope_reading(signal, result, reading).trace
    wanted = reading.beam.power_at(-chain.seed_offset_hz)
    background = reading.beam.total_power_w - wanted
    expected_power = raw["G_c"] * wanted / 2.0 + background
    assert np.allclose(trace.series["signal"], expected_power)


# ------------------------------------------------------------------ routing

def test_the_router_constant_matches_what_the_page_expects():
    source = (ROOT / "streamlit_app.py").read_text(encoding="utf-8")
    assert 'SABES_QUERY_VALUE = "sabes"' in source
    assert 'st.query_params.get("app") == SABES_QUERY_VALUE' in source
    # Only SABES retains a sidebar. GABES uses the shared saved-settings section.
    router = source.index("sabes_page.render")
    assert "st.sidebar" not in source
    assert router < source.index('key="gabes_workspace"')
    assert router < source.index('key="gabes_topbar"')


def test_sabes_is_not_reachable_from_the_scheme_registry():
    """SABES is a separate site, not a scheme: it must stay out of the dropdown."""
    from gabes import schemes
    titles = " ".join(s.title for s in schemes.all_schemes()).lower()
    assert "sabes" not in titles
    assert "sabes" not in " ".join(schemes.REGISTRY).lower()


# ------------------------------------------------- page/model drift

def test_every_model_attribute_the_page_reads_actually_exists():
    """Catches the class of bug a browser would find and a unit test would not.

    Renaming a field on the geometry or readout leaves the page compiling and
    the suite green, and blows up only when someone opens that tab. This walks
    the page's attribute accesses on the model objects and checks them for real.
    """
    import ast

    from sabes import bridge
    from sabes.beamline import build_source_chain
    from sabes.detection import DetectionSettings, geometry, readout

    settings = SetupSettings()
    detection_settings = DetectionSettings()
    chain = build_source_chain(settings)
    geom = geometry(chain, settings, detection_settings)
    read = readout(geom, chain, (14.0, 13.0), settings, detection_settings)
    live = {"geom": geom, "readout": read, "chain": chain,
            "detection": detection_settings, "settings": settings}

    source = (ROOT / "gabes_ui" / "sabes" / "page.py").read_text(encoding="utf-8")
    missing = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Attribute):
            continue
        if not isinstance(node.value, ast.Name) or node.value.id not in live:
            continue
        target = live[node.value.id]
        if not hasattr(target, node.attr):
            missing.append(f"{node.value.id}.{node.attr} (line {node.lineno})")
    assert not missing, "page reads attributes the model does not have: " + \
        ", ".join(missing)


def test_arm_readouts_expose_what_the_detection_tab_prints():
    from sabes.beamline import build_source_chain
    from sabes.detection import DetectionSettings, geometry, readout

    settings = SetupSettings()
    chain = build_source_chain(settings)
    geom = geometry(chain, settings, DetectionSettings())
    read = readout(geom, chain, (14.0, 13.0), settings, DetectionSettings())
    for attribute in ("power_w", "spot_radius_m", "power_density_w_per_cm2",
                      "residual_pump_w"):
        assert hasattr(read.arms[0], attribute), attribute
    for attribute in ("rin_db_per_hz", "fractional_intensity_rms",
                      "unwanted_detector_power_w", "classical_rin_excess_sql"):
        assert hasattr(read.eom_noise, attribute), attribute
    for attribute in ("twin_radius_at_dmirror_m", "pump_separation_m",
                      "separation_margin", "optics_transmission"):
        assert hasattr(geom, attribute), attribute


def test_post_cell_twin_states_amplify_only_the_wanted_mode():
    from sabes.beamline import build_source_chain

    chain = build_source_chain()
    result = SimpleNamespace(
        raw={}, gains=(15.0, 14.0), chain=chain,
        geometry=SimpleNamespace(
            optics_transmission=0.85,
            arms=(SimpleNamespace(name="probe", optics_transmission=0.9),
                  SimpleNamespace(name="conjugate",
                                  optics_transmission=0.8))))
    twin = sabes_page._twin_states(result)

    # Cell-exit states: gain only. The arm transmissions (0.9, 0.8) are applied
    # by each probed plane and at the detector, not here (DAG XP).
    assert twin["probe"].power_at(chain.seed_offset_hz) == pytest.approx(
        chain.wanted_seed_sideband_power_w * 15.0)
    assert twin["conjugate"].power_at(-chain.seed_offset_hz) == pytest.approx(
        chain.wanted_seed_sideband_power_w * 14.0)
    assert twin["conjugate"].power_at(chain.seed_offset_hz) == 0.0
    conjugate_frequency = sabes_page.instruments.Wavemeter(
        wanted_offset_hz=-chain.seed_offset_hz).measure(twin["conjugate"])
    assert conjugate_frequency.quantity(
        "Dominant-line offset").value == pytest.approx(
            -chain.seed_offset_hz / 1e9)
    assert twin["probe"].power_at(0.0) == pytest.approx(
        chain.eom_residual_carrier_power_w)
    assert twin["conjugate"].power_at(0.0) == 0.0


def test_sa04_bench_view_opt_in_zero_solves_and_unchanged_summary_cards(monkeypatch):
    """Ten display edits start zero atomic solves; summary cards stay unchanged."""
    from gabes import spectrum_analyzer as sa

    source = (ROOT / "gabes_ui" / "sabes" / "page.py").read_text(encoding="utf-8")
    # Default mode remains Headroom (Bench is strictly opt-in)
    defaults = sabes_page._defaults()
    assert defaults["sa_mode"] == "Headroom"
    assert defaults["sa_bench_points"] == 601
    assert defaults["sa_bench_floor_mode"] == "DSA875 band table"
    assert defaults["sa_bench_sa_floor_dbm_hz"] == -138.0
    assert defaults["sa_bench_start_mhz"] == 0.0
    assert defaults["sa_bench_stop_mhz"] == 4.0
    assert defaults["sa_bench_rbw_khz"] == 30.0
    assert defaults["sa_bench_vbw_on"] is True
    assert defaults["sa_bench_vbw_khz"] == 0.3
    assert defaults["sa_bench_marker_mhz"] == 0.15
    assert defaults["sa_bench_display"] == "Simulated noise"
    assert defaults["sa_bench_single_arms"] is False
    assert defaults["sa_bench_probe_uw"] == 111.0
    assert defaults["sa_bench_conj_uw"] == 109.0
    # Section D: no disclaimers or SA10 disabled labels on screen
    bench_src = source[source.index("def _render_sa_bench_view"):
                       source.index("def _axis_label")]
    for banned in ("(opt-in)", "INSTRUMENT_ONLY", "SA10", "Squeezing number",
                   "Physical squeezing", "triggers zero atomic solves"):
        assert banned not in bench_src, banned
    # All three required top summary cards remain unchanged
    for label in ("Noise level [dB]", "Gain G_s / G_c", "Detector clearance"):
        assert f'"label": "{label}"' in source

    # 10 display-knob edits must leave solve_key unchanged and call zero solves
    solve_calls = 0

    def _fail_solve(*_args, **_kwargs):
        nonlocal solve_calls
        solve_calls += 1
        raise AssertionError("SA bench display edit must not trigger an atomic solve")

    monkeypatch.setattr(sabes_page, "_cached_solve", _fail_solve)
    base_res = bridge.run(solve=False)
    base_key = bridge.solve_key(base_res.params)
    budget = sa.compute_reference_budget(
        sa.ArmOperatingState("probe", 5e-4),
        sa.ArmOperatingState("conjugate", 5e-4),
        electronic_dark_psd_a2_per_hz=1e-23,
    )
    edits = [
        dict(start_hz=2e5),
        dict(stop_hz=4e6),
        dict(points=201),
        dict(rbw_hz=1e4),
        dict(rbw_hz=1e5),
        dict(vbw_hz=5e3),
        dict(averages=4),
        dict(averages=16),
        dict(display_unit="dBm/Hz"),
        dict(sa_danl_dbm_per_hz=-145.0),
    ]
    assert len(edits) == 10
    for kw in edits:
        bench = sabes_page.instruments.BenchSpectrumAnalyzer(**kw)
        ev = bench.evaluate(budget)
        assert ev.rf_hz.size == bench.points
        assert bridge.solve_key(base_res.params) == base_key
    assert solve_calls == 0


# ------------------------------------------------------------------ no light

def test_no_light_at_the_cell_keeps_the_optics_and_recovers():
    """The lowest TA current gives no pump and a crossed polarizer no seed."""
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=300)
    app.query_params["app"] = "sabes"
    app.run()
    assert not app.exception
    tabs = [tab.label for tab in app.tabs]
    gain = next(item.value for item in app.markdown if "Gain G_s / G_c" in item.value)
    for name, value, beam in (("ta_current_a", sabes_page.CONTROLS["ta_current_a"][2], "pump"),
                              ("seed_polarizer_deg", 90.0, "seed")):
        key = sabes_page._key(name)
        before = app.session_state[key]
        app.session_state[key] = value
        app.run()
        assert not app.exception
        assert any(f"No {beam} light" in item.value for item in app.warning)
        assert [tab.label for tab in app.tabs] == ["Optical table"]
        app.session_state[key] = before
        app.run()
        assert not app.exception and not any("No " + beam in w.value for w in app.warning)
        assert [tab.label for tab in app.tabs] == tabs
        assert gain in [item.value for item in app.markdown]
