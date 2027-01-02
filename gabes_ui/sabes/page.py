"""
SABES front-end — the lab-facing page.

Rendered by `streamlit_app.py` when the URL carries `?app=sabes`, so it deploys
with GABES but presents as its own site: its own name, its own sidebar, its own
vocabulary. Nothing here is reachable from the GABES scheme dropdown; the only
way in is the link at the bottom of the GABES sidebar.

Three compute tiers, which is what makes an optics-heavy UI usable:

  A  optics      the source chain and post-cell geometry. Closed form, sub-
                 millisecond, runs every rerun. Beam sizes, the power budget,
                 spectral purity and the derived-parameter table all live here.
  B  solve       the Bloch equations, seconds, cached on the *derived* GABES
                 parameters. Moving a knob that does not change what reaches the
                 cell is a cache hit, so detection knobs feel instant.
  C  readout     photodiode powers, linearity, clearance. Needs the gains from B
                 but costs nothing, so it re-renders freely.

The tier split is the reason the cache key is `bridge.solve_key(params)` and not
the settings: two different sets of waveplate angles that deliver the same power
to the cell are the same solve.
"""
from dataclasses import fields, replace
from html import escape

import numpy as np
import streamlit as st

from gabes import decibel
from gabes.core import blas_single_thread
from gabes.plot_style import LINE_CYCLE
from gabes.schemes import fwm

from sabes import (bridge, detection as detection_model, etalon_stage, instruments,
                   layout)
from gabes_ui import theme
from gabes_ui.controls import skey
from gabes_ui.format import display_number
from gabes_ui.paths import asset_text
from gabes_ui.plotcard import PLOT_LOCK, render_fig
from gabes_ui.readout import strip_html
from gabes_ui.sabes import (amplifier, balanced_detector, calculated_beam, eom, etalons,
                            measured_traces)
from gabes_ui.sabes.components import canvas as canvas_module
from gabes_ui.sabes.render import BEAM_STYLE, build_spec, focus_text, legend_rows
from gabes_ui.shell import svg_uri
from sabes.balanced_detector import BalancedPhotodetector
from sabes.beam_route import focus_markers
from sabes.beamline import (SetupSettings, solve_seed_polarizer_deg,
                            solve_seed_trim_deg, solve_split_angle_deg)
from sabes.calibration import default_calibration
from sabes.detection import DetectionSettings
from sabes.layout.lab_sim_gold import SIM_GOLD_PHYSICAL_LAYOUT
from sabes.layout.planes import probe_candidates_at
from sabes.layout.table import BEAM_CONJUGATE, BEAM_PROBE, BEAM_PUMP
from sabes.apparatus import default_apparatus
from sabes.presets import (LAB_PROFILE, PAPER_PROFILE, PROFILES, power_targets,
                           profile_calibration, profile_settings)
from sabes.session_export import sa_bench_export_json

SESSION_PREFIX = "_sabes_"
SETTINGS_VERSION = "sabes-apparatus-20261016-v4"

FWM_READOUT_KEYS = (
    "experimental_gain_calibration", "gain_calibration_model",
    "jasperse_loss_pct", "seed_classical_rin_scaled",
)

#: Atoms behind the gain. This choice goes away together with the lumped model.
GAIN_MODELS = {fwm.SEEDED_GAIN_ZEEMAN24: "24-level",
               fwm.SEEDED_GAIN_LUMPED: "Lumped (legacy)"}

#: The gain curves of the FWM figure, by its own colours, in those of the table.
SPECTRUM_BEAMS = {"#1f77b4": BEAM_STYLE[BEAM_PROBE]["stroke"],
                  "#ff7f0e": BEAM_STYLE[BEAM_CONJUGATE]["stroke"]}

#: Every knob, keyed by name. One definition serves the optic dialog and the
#: sidebar, so the two cannot drift apart -- which matters now that almost
#: everything lives behind a click on the drawing rather than in a fixed list.
#:
#: (label, unit, min, max, step, help)
CONTROLS = {
    "ecdl_power_mw": ("ECDL output", "mW", 1.0, 200.0, 1.0,
                      "Seed power into the tapered amplifier."),
    "ta_current_a": ("TA current", "A", 0.5, 4.0, 0.05,
                     "Amplifier drive current. Output saturates, so this is "
                     "not a linear knob."),
    "hwp_ta_deg": ("HWP angle", "°", 0.0, 90.0, 0.5,
                   "Rotates the seed onto the amplifier's gain axis."),
    "hwp_split_deg": ("HWP angle", "°", 0.0, 45.0, 0.01,
                      "Sets how the amplifier output divides between pump and "
                      "seed. This is the pump-power knob."),
    "seed_polarizer_deg": ("Polarizer angle", "°", 0.0, 90.0, 0.05,
                           "Holds the fiber EOM below its optical rating. "
                           "Independent of the split, because the split alone "
                           "cannot satisfy both constraints."),
    "eom_offset_mhz": ("Lab TPD (EOM offset)", "MHz", -200.0, 200.0, 0.1,
                       "EOM frequency minus the ⁸⁵Rb ground-state hyperfine "
                       "splitting. Negative values mean a smaller pump–seed "
                       "frequency separation."),
    "eom_rf_dbm": ("Effective EOM RF input (model)", "dBm", 0.0, 30.0, 0.5,
                   "Sets β = π V_peak / V_π with the nominal V_π. A generator "
                   "display is not this number: cable loss and the V_π of the "
                   "device are not in it."),
    "eom_unwanted_rin_db_per_hz": (
        "Unwanted-mode RIN", "dBc/Hz", -180.0, -60.0, 1.0,
        "One-sided fractional-intensity-noise PSD for each unwanted "
        "post-etalon EOM mode. It is an input, not an RF/EOM calculation. "
        "Measure it at the detector plane before using it as a calibrated value. "
        "The -100 dBc/Hz default is a Sim-scale sensitivity setting, not a "
        "measurement of the installed system."),
    "hwp_eom_deg": ("HWP angle", "°", 0.0, 90.0, 0.5,
                    "Aligns the input to the modulator's polarization axis."),
    "etalon_detune_ghz_1": ("Detuning", "GHz", -2.0, 2.0, 0.01,
                            "Tilt/temperature detuning of this stage from the "
                            "wanted sideband."),
    "etalon_detune_ghz_2": ("Detuning", "GHz", -2.0, 2.0, 0.01,
                            "Tilt/temperature detuning of this stage from the "
                            "wanted sideband."),
    "etalon_detune_ghz_3": ("Detuning", "GHz", -2.0, 2.0, 0.01,
                            "Tilt/temperature detuning of this stage from the "
                            "wanted sideband."),
    "seed_trim_hwp_deg": ("HWP angle", "°", 0.0, 45.0, 0.01,
                          "With the Glan-Taylor, sets the seed power at the "
                          "cell. The seed arm carries far more than the FWM "
                          "needs, so this mostly throws power away."),
    "seed_trim_qwp_deg": ("QWP angle", "°", 0.0, 90.0, 0.5,
                          "Fine polarization control ahead of the "
                          "Glan-Taylor."),
    "seed_gtp_deg": ("Analyser angle", "°", 0.0, 90.0, 0.5,
                     "Glan-Taylor analyser angle for the trim pair."),
    "pump_telescope_f1_mm": ("Focal length", "mm", 25.0, 1000.0, 5.0,
                             "Cell waist = collimator diameter × f2/f1 × the "
                             "shared scale factor."),
    "pump_telescope_f2_mm": ("Focal length", "mm", 25.0, 1000.0, 5.0,
                             "Second lens of the pump telescope."),
    "seed_telescope_f1_mm": ("Focal length", "mm", 25.0, 1000.0, 5.0,
                             "First lens of the seed telescope."),
    "seed_telescope_f2_mm": ("Focal length", "mm", 25.0, 1000.0, 5.0,
                             "Second lens of the seed telescope."),
    "pump_waist_override_um": ("Recorded pump radius", "µm", 10.0, 2000.0, 1.0,
                               "1/e² intensity radius. Its longitudinal position "
                               "has not been measured; this is the model mode size."),
    "seed_waist_override_um": ("Recorded seed radius", "µm", 10.0, 2000.0, 1.0,
                               "1/e² intensity radius; exact waist position unknown."),
    "post_cell_transmission_override": ("Aggregate post-cell transmission", "", 0.0, 1.0, 0.001,
                                        "Common recorded efficiency applied to each arm. "
                                        "Replaces the individual optic-loss model when enabled."),
    "qe_pct_override": ("Recorded quantum efficiency", "%", 1.0, 100.0, 0.1,
                        "Adopted S3883 efficiency at 795 nm; determines detector responsivity."),
    "opd_ghz": ("One-photon detuning Δ", "GHz", -3.0, 3.0, 0.05,
                "Pump detuning selected by visually reading SAS. No electronic "
                "SAS lock is currently in use; temperature/current/PZT do not "
                "uniquely determine this value."),
    "cell_temp_c": ("Temperature", "°C", 60.0, 150.0, 1.0,
                    "Effective vapour-temperature input. The 113 °C reference "
                    "comes from OD; sensor voltage and heater setting are separate quantities."),
    "dmirror_separation_mm": ("Separation here", "mm", 0.5, 15.0, 0.05,
                              "Probe–pump gap at the D-mirror, about 23 inch "
                              "from the cell OUTPUT end. The exit-plane overlap "
                              "triangle estimates the crossing angle."),
    "pump_leakage_dbm": ("Pump leakage", "dBm", -120.0, -10.0, 1.0,
                         "Model input for residual pump power at the detector; "
                         "the default is an assumption requiring measurement. A Gaussian tail claims 1e-9 "
                         "rejection, which is useless and contradicted by the "
                         "paper naming pump scatter as a real limit. It enters "
                         "the spectrum analyser through its calculable shot noise. "
                         "Classical pump RIN remains unapplied until a measured or "
                         "predeclared spectral density is supplied."),
    "probe_lens_focal_mm": ("Focal length", "mm", 25.0, 500.0, 5.0,
                            "Focusing lens onto the probe photodiode."),
    "conjugate_lens_focal_mm": ("Focal length", "mm", 25.0, 500.0, 5.0,
                                "Focusing lens onto the conjugate photodiode."),
    "pd_defocus_mm": ("Defocus", "mm", 0.0, 100.0, 1.0,
                      "Distance of the diode from the focal plane. Spreading "
                      "the spot is the cheapest way out of the linearity "
                      "limit."),
}

#: The etalon stages, in chain order. Each owns its own detuning: the model has
#: always accepted a 3-tuple and only the UI was collapsing it, while in the lab
#: each stage has its own knob and its own temperature.
ETALON_KEYS = ("etalon_detune_ghz_1", "etalon_detune_ghz_2",
               "etalon_detune_ghz_3")

# ----------------------------------------------------------------------
# Tier B — the only cached layer
# ----------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=64)
def _cached_solve(solve_items, cache_version):
    scheme = fwm.FWMScheme()
    params = dict(scheme.defaults())
    params.update(dict(solve_items))
    with blas_single_thread():
        return scheme.compute(params)


@st.cache_data(show_spinner=False, max_entries=64, hash_funcs={complex: repr})
def _cached_observables(raw, param_items, cache_version):
    scheme = fwm.FWMScheme()
    with PLOT_LOCK:
        return scheme.observables(raw, dict(param_items))


def _key(name):
    return SESSION_PREFIX + name


def _widget_key(name):
    return _key("widget_" + name)


def _copy_widget(name):
    # Dialog widgets disappear between optic selections. Keep the model inputs
    # outside Streamlit's widget-cleanup lifecycle.
    st.session_state[_key(name)] = st.session_state[_widget_key(name)]


def _bind(name, shown=None):
    """Widget arguments that tie a control to its stored value.

    The browser knows a widget by its key and ignores a new ``value=`` or ``index=``.
    So the value travels through the widget's own state, which also reaches the browser
    after Reset, a change of profile or a button that fills fields. ``shown`` replaces
    the stored value on screen where a control shows a limited or a calculated one.
    """
    widget_key = _widget_key(name)
    wanted = st.session_state[_key(name)] if shown is None else shown
    if widget_key not in st.session_state or st.session_state[widget_key] != wanted:
        st.session_state[widget_key] = wanted
    return dict(key=widget_key, on_change=_copy_widget, args=(name,))


def _render_bool_control(label, name, **kwargs):
    return st.checkbox(label, **_bind(name), **kwargs)


def _render_mode_choice(widget, name, label, choices, **kwargs):
    selected = st.session_state.get(_key(name))
    return widget(label, choices,
                  **_bind(name, selected if selected in choices else choices[0]), **kwargs)


def _selected_profile():
    return st.session_state.get(_key("profile"), PAPER_PROFILE)


def _defaults(profile=PAPER_PROFILE):
    base, detection = profile_settings(profile)
    values = {f.name: getattr(base, f.name) for f in fields(base)}
    values.update({f.name: getattr(detection, f.name) for f in fields(detection)})
    values["eom_offset_mhz"] = base.lab_tpd_mhz
    for index, name in enumerate(ETALON_KEYS):
        values[name] = float(base.etalon_detune_ghz[index])
    values.pop("etalon_detune_ghz", None)
    values.pop("etalon_physical", None)
    values.pop("eom_physical", None)
    values.pop("ta_physical", None)
    values.update(etalons.DEFAULTS)
    values.update(eom.DEFAULTS)
    values.update(amplifier.DEFAULTS)
    values.update(balanced_detector.DEFAULTS)
    values["seeded_gain_model"] = fwm.SEEDED_GAIN_DEFAULT
    values["instrument"] = INSTRUMENTS[0]
    values["profiler_model"] = "Gaussian optics"
    values["scope_mode"] = "Scan"
    values["sa_mode"] = "Headroom"
    values["sa_bench_scope"] = "Balanced detector"
    values["sa_bench_source"] = "Table detector currents"
    values["sa_bench_start_mhz"] = 0.0
    values["sa_bench_stop_mhz"] = 4.0
    values["sa_bench_points"] = 601
    values["sa_bench_rbw_khz"] = 30.0
    values["sa_bench_vbw_on"] = True
    values["sa_bench_vbw_khz"] = 0.3
    values["sa_bench_swt_auto"] = True
    values["sa_bench_swt_s"] = 1.11
    values["sa_bench_floor_mode"] = "DSA875 band table"
    values["sa_bench_sa_floor_dbm_hz"] = -138.0
    values["sa_bench_averages"] = 1
    values["sa_bench_unit"] = "dBm"
    values["sa_bench_display"] = "Simulated noise"
    values["sa_bench_marker_mhz"] = 0.15
    values["sa_bench_single_arms"] = False
    values["sa_bench_bypass_mw"] = 5.0
    values["sa_bench_probe_uw"] = 111.0
    values["sa_bench_conj_uw"] = 109.0
    values["sa_bench_rin_on"] = False
    values["sa_bench_rin_dbc_hz"] = -120.0
    values["sa_bench_rin_mode"] = "Single arm"
    values["use_recorded_waists"] = profile == LAB_PROFILE
    values["use_recorded_detection"] = profile == LAB_PROFILE
    # Widgets always need numbers; disabled overrides are returned as None by
    # _current so the paper optical model remains available without alteration.
    for name, fallback in (("pump_waist_override_um", 530.0),
                           ("seed_waist_override_um", 330.0),
                           ("post_cell_transmission_override", 0.9709),
                           ("qe_pct_override", 90.5)):
        if values[name] is None:
            values[name] = fallback
    return values


def _seed_session_state():
    version_key = _key("_version")
    st.session_state.setdefault(_key("profile"), PAPER_PROFILE)
    values = _defaults(_selected_profile())
    if st.session_state.get(version_key) != SETTINGS_VERSION:
        for name in _editable_transmission_keys():
            st.session_state.pop(_key(name), None)
        for name, value in values.items():
            st.session_state[_key(name)] = value
        st.session_state[version_key] = SETTINGS_VERSION
    else:
        for name, value in values.items():
            st.session_state.setdefault(_key(name), value)
    if (st.query_params.get("sa_view") == "bench"
            and not st.session_state.get(_key("_sa_view_applied"))):
        st.session_state[_key("instrument")] = "Spectrum analyser"
        st.session_state[_key("sa_mode")] = "Bench"
        if st.query_params.get("sa_source") == "explicit":
            st.session_state[_key("sa_bench_source")] = "Explicit powers"
        st.session_state[_key("_sa_view_applied")] = True


#: Profiles offered on screen. The lab profile is for backend use only (D40).
VISIBLE_PROFILES = (PAPER_PROFILE,)


def _table_parts():
    # Both calculation profiles share the folded apparatus through D1 and D2.
    return (layout.PART1, SIM_GOLD_PHYSICAL_LAYOUT)


def _profile_changed():
    _reset_defaults()
    for name in ("selected", "open_optic", "_solver_error"):
        st.session_state.pop(_key(name), None)
    for part in (*layout.LAYOUTS, SIM_GOLD_PHYSICAL_LAYOUT):
        st.session_state.pop(_probe_key(part.key), None)
        st.session_state.pop(_key(f"probe_route_{part.key}"), None)
        st.session_state.pop(_key(f"inspect_{part.key}"), None)


def _current():
    """Session state -> (SetupSettings, DetectionSettings)."""
    get = lambda name: st.session_state[_key(name)]
    etalon_model, etalon_physical, _ = etalons.route(get)
    eom_model, eom_physical, _ = eom.route(get)
    ta_model, ta_physical, _ = amplifier.route(get)
    settings = SetupSettings(
        ta_model=ta_model,
        ta_physical=ta_physical,
        eom_model=eom_model,
        eom_physical=eom_physical,
        etalon_model=etalon_model,
        etalon_physical=etalon_physical,
        ecdl_power_mw=get("ecdl_power_mw"),
        ta_current_a=get("ta_current_a"),
        hwp_ta_deg=get("hwp_ta_deg"),
        hwp_split_deg=get("hwp_split_deg"),
        seed_polarizer_deg=get("seed_polarizer_deg"),
        hwp_eom_deg=get("hwp_eom_deg"),
        eom_frequency_hz=SetupSettings.eom_hz_from_lab_tpd_mhz(get("eom_offset_mhz")),
        eom_rf_dbm=get("eom_rf_dbm"),
        etalon_detune_ghz=tuple(float(get(name)) for name in ETALON_KEYS),
        seed_trim_qwp_deg=get("seed_trim_qwp_deg"),
        seed_trim_hwp_deg=get("seed_trim_hwp_deg"),
        seed_gtp_deg=get("seed_gtp_deg"),
        pump_telescope_f1_mm=get("pump_telescope_f1_mm"),
        pump_telescope_f2_mm=get("pump_telescope_f2_mm"),
        seed_telescope_f1_mm=get("seed_telescope_f1_mm"),
        seed_telescope_f2_mm=get("seed_telescope_f2_mm"),
        pump_waist_override_um=(get("pump_waist_override_um")
                                if get("use_recorded_waists") else None),
        seed_waist_override_um=(get("seed_waist_override_um")
                                if get("use_recorded_waists") else None),
        opd_ghz=get("opd_ghz"),
        cell_temp_c=get("cell_temp_c"),
        dmirror_separation_mm=get("dmirror_separation_mm"),
    )
    detection = DetectionSettings(
        pump_leakage_dbm=get("pump_leakage_dbm"),
        probe_lens_focal_mm=get("probe_lens_focal_mm"),
        conjugate_lens_focal_mm=get("conjugate_lens_focal_mm"),
        pd_defocus_mm=get("pd_defocus_mm"),
        bpd_gain_v_per_a=get("bpd_gain_v_per_a"),
        eom_unwanted_rin_db_per_hz=get("eom_unwanted_rin_db_per_hz"),
        post_cell_transmission_override=(get("post_cell_transmission_override")
                                         if get("use_recorded_detection") else None),
        qe_pct_override=(get("qe_pct_override")
                          if get("use_recorded_detection") else None),
    )
    return settings, detection


# ----------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------
def _apply_solved_knobs():
    """Re-solve power knobs onto the selected reference targets."""
    settings, _ = _current()
    calibration = _session_calibration()
    pump_w, eom_w, seed_w = power_targets(_selected_profile())
    try:
        split = solve_split_angle_deg(pump_w, settings, calibration)
        settings = replace(settings, hwp_split_deg=split)
        polarizer = solve_seed_polarizer_deg(eom_w, settings, calibration)
        settings = replace(settings, seed_polarizer_deg=polarizer)
        trim = solve_seed_trim_deg(seed_w, settings, calibration)
    except ValueError as exc:
        st.session_state[_key("_solver_error")] = str(exc)
        return
    st.session_state.pop(_key("_solver_error"), None)
    st.session_state[_key("hwp_split_deg")] = round(split, 4)
    st.session_state[_key("seed_polarizer_deg")] = round(polarizer, 4)
    st.session_state[_key("seed_trim_hwp_deg")] = round(trim, 4)
    for name in ("hwp_split_deg", "seed_polarizer_deg", "seed_trim_hwp_deg"):
        st.session_state.pop(_widget_key(name), None)


def _back_to_gabes():
    st.query_params.pop("app", None)


def _section_session():
    return etalons.Session(_key, _widget_key, _bind)


def _reset_defaults():
    for name, value in _defaults(_selected_profile()).items():
        st.session_state[_key(name)] = value
    for name in _editable_transmission_keys():
        st.session_state.pop(_key(name), None)
    for name in list(st.session_state):
        if name.startswith(_key("widget_")):
            st.session_state.pop(name, None)


def _render_sidebar(host):
    st.sidebar.markdown(
        "<div class='sabes-brand'>"
        "<div class='sabes-brand-name'>SABES</div>"
        "<div class='sabes-brand-sub'>Specific Atomic Bloch Equation Solver</div>"
        "<div class='sabes-brand-note'>EOM-based ⁸⁵Rb seeded-FWM "
        "gain diagnostic</div></div>",
        unsafe_allow_html=True,
    )
    st.sidebar.button("← Back to GABES", on_click=_back_to_gabes,
                      use_container_width=True)
    with st.sidebar:
        theme.render_theme_switch()
    st.sidebar.divider()

    if len(VISIBLE_PROFILES) > 1:
        st.sidebar.selectbox("Calculation profile", VISIBLE_PROFILES, key=_key("profile"),
                             on_change=_profile_changed,
                             help="Changing profiles resets model controls and transmission edits.")
    if _selected_profile() == LAB_PROFILE:
        st.sidebar.caption(
            "294.804 mW pump · 113 °C OD reference · 3.039 GHz EOM. "
            "FWM power/temperature reference: 2026-10-13. "
            "Seed input ≈3.92 µW is a detector-based proxy. "
            "Solved angles and effective EOM RF remain model inputs.")

    left, right = st.sidebar.columns([1.25, 1])
    left.button("Solve knobs", on_click=_apply_solved_knobs,
                use_container_width=True,
                help="Solve split, polarizer and trim angles for this profile's "
                     "power targets using the current calibration. Angles are "
                     "model solutions, not recorded bench settings.")
    right.button("Reset", on_click=_reset_defaults, use_container_width=True)

    error = st.session_state.get(_key("_solver_error"))
    if error:
        st.sidebar.warning(error)

    st.sidebar.divider()
    with st.sidebar:
        _render_mode_choice(
            st.radio, "seeded_gain_model", "Gain model", tuple(GAIN_MODELS),
            format_func=GAIN_MODELS.get, horizontal=True,
            disabled=bool(_fwm_readout_settings().get("experimental_gain_calibration")),
            help="24-level: Zeeman-resolved ⁸⁵Rb atoms at zero field. The operating point is "
                 "the gain of the whole beams, the spectrum is that of plane waves. "
                 "A gain calibration chosen in GABES replaces both models.")

    st.sidebar.divider()
    st.sidebar.caption(
        "Every optic's parameters live on the optic. Click it in the "
        "**Optical table** tab to open its editor.")

    # Safety net, not a feature: anything the drawing does not claim would
    # otherwise be unreachable. A test asserts every knob has an owner, so in a
    # healthy build this expander never appears.
    orphans = sorted(set(CONTROLS) - _owned_parameters())
    if orphans:
        with st.sidebar.expander(f"Unplaced knobs ({len(orphans)})",
                                 expanded=False):
            st.caption("No optic on the drawing owns these yet.")
            for name in orphans:
                _render_control(st, name)


def _session_calibration():
    """The shipped calibration with any per-optic transmission edits applied."""
    calibration = profile_calibration(_selected_profile())
    updates = {
        name: st.session_state[SESSION_PREFIX + name]
        for name in _editable_transmission_keys()
        if SESSION_PREFIX + name in st.session_state
    }
    return calibration.with_values(updates)


def _editable_transmission_keys():
    return {node.transmission_key for part in layout.LAYOUTS
            for node in part.nodes if node.transmission_key}


def _seed_transmission_state(calibration):
    for name in _editable_transmission_keys():
        st.session_state.setdefault(SESSION_PREFIX + name,
                                    calibration.value(name))


def _owned_parameters():
    """Every parameter some optic on some layout claims."""
    return {name for part in layout.LAYOUTS
            for node in part.nodes for name in node.params}


def _render_control(container, name):
    """Keep typed, conditionally disabled inputs under persistent optic state."""
    label, unit, low, high, step, help_text = CONTROLS[name]
    flag = ("use_recorded_waists" if name.endswith("waist_override_um") else
            "use_recorded_detection" if name in
            ("post_cell_transmission_override", "qe_pct_override") else None)
    container.number_input(
        f"{label} [{unit}]" if unit else label,
        min_value=float(low), max_value=float(high), step=float(step),
        **_bind(name, float(st.session_state[_key(name)])), help=help_text,
        disabled=flag is not None and not st.session_state[_key(flag)],
        format="%.4f" if step < 0.05 else "%.2f")


# ----------------------------------------------------------------------
# Main panel
# ----------------------------------------------------------------------
def _twin_states(result):
    """Return the probe and conjugate beams at the cell exit.

    Parametric gain applies only to the selected seed mode. Other EOM modes
    remain in the probe arm and are absent from the conjugate arm. No post-cell
    loss is applied here: each probed plane applies the optics passed up to it,
    and the detector the whole route (DAG XP; before, these states already
    carried the route total at every position).
    """
    if result.raw is None:
        return None
    gain_s, gain_c = result.gains
    seed = result.chain.seed
    probe_lines = []
    conjugate_lines = []
    for line in seed.lines:
        if abs(line.offset_hz - result.chain.seed_offset_hz) <= 1.0:
            probe_lines.append(line.scaled(gain_s))
            conjugate_lines.append(replace(
                line,
                offset_hz=-line.offset_hz,
                power_w=line.power_w * gain_c,
                label="conjugate",
            ))
        else:
            probe_lines.append(line)
    return {"probe": seed.with_lines(probe_lines),
            "conjugate": seed.with_lines(conjugate_lines)}


def _twin_reference_powers(result):
    """Twin powers at the cell exit, the plane where the gains are defined (R17b).

    The selected seed line carries the gain; the probe arm also carries the
    other seed lines unamplified. Losses after the cell are applied by the
    plane being probed, only up to that plane.
    """
    if result.raw is None:
        return None
    gain_s, gain_c = result.gains
    probe = conjugate = 0.0
    for line in result.chain.seed.lines:
        if abs(line.offset_hz - result.chain.seed_offset_hz) <= 1.0:
            probe += line.power_w * gain_s
            conjugate += line.power_w * gain_c
        else:
            probe += line.power_w
    return {"probe": probe, "conjugate": conjugate}


def _probe_key(part_key):
    return _key(f"probe_{part_key}")


def _handle_canvas_event(event, part_key):
    """Route a click: an optic selects, empty table drops a probe.

    Returns whether anything changed. The caller reruns on True, because the
    component's value only reaches Python at the *start* of a run -- the panels
    below have already read the old selection by the time this fires, so without
    a rerun the drawing and the readout would trail one click behind.
    """
    if not event:
        return False
    seen = _key(f"seq_{part_key}")
    # Switching table parts remounts the iframe and restarts its counter.
    token = (event.get("instance"), event.get("seq"))
    if st.session_state.get(seen) == token:
        return False
    st.session_state[seen] = token
    if event.get("kind") == canvas_module.KIND_OPTIC:
        st.session_state[_key("selected")] = event.get("id")
        st.session_state[_key(f"inspect_{part_key}")] = event.get("id")
        # Clicking an optic opens its editor straight away; the flag survives
        # the rerun the dialog needs, and the dialog clears it on close.
        st.session_state[_key("open_optic")] = event.get("id")
    else:
        st.session_state[_probe_key(part_key)] = [event["x"], event["y"]]
        st.session_state.pop(_key(f"probe_route_{part_key}"), None)
        st.session_state[_key("selected")] = None
        st.session_state[_key(f"inspect_{part_key}")] = None
    return True


def _inspect_changed(part_key):
    st.session_state[_key("selected")] = st.session_state[
        _key(f"inspect_{part_key}")]


def _dismiss_optic():
    st.session_state.pop(_key("open_optic"), None)


@st.dialog("Optic", on_dismiss=_dismiss_optic)
def _optic_dialog(part_key, node_id):
    """Edit one optic's parameters, in a modal on top of the drawing.

    The controls are the same `CONTROLS` entries the sidebar would render, so an
    optic's knob behaves identically wherever it appears. Streamlit writes each
    widget straight into session state, so there is nothing to apply -- closing
    the dialog is enough, and the drawing behind it is already current.
    """
    part = next((table for table in _table_parts() if table.key == part_key), None)
    if part is None:
        st.warning("This table view is unavailable.")
        return
    try:
        node = part.node(node_id)
    except KeyError:
        st.warning("That optic is not on this part of the table.")
        return

    title = (node.display_label or node.id).replace("*", r"\*")
    st.markdown(f"### {title}")
    if node.note:
        st.caption(node.note)
    _render_hardware_details(node_id)

    editable = [name for name in node.params if name in CONTROLS]
    if any(name.endswith("waist_override_um") for name in editable):
        _render_bool_control("Use recorded cell mode radii", "use_recorded_waists",
                             help="When disabled, both radii follow the telescope model.")
    if "qe_pct_override" in editable:
        _render_bool_control("Use recorded post-cell efficiency and QE",
                             "use_recorded_detection",
                             help="The aggregate transmission replaces per-optic losses in both arms.")
    get = _section_session().get
    unused = _without_effect(etalons.route(get)[0], eom.route(get)[0])
    for name in editable:
        if name not in unused:
            _render_control(st, name)

    if node.transmission_key:
        st.markdown("**Transmission**")
        name = node.transmission_key
        st.number_input(
            "Per-pass transmission", min_value=0.0, max_value=1.0, step=0.001,
            **_bind(name, float(st.session_state[_key(name)])), format="%.4f",
            help="Fraction of power this optic passes. Editing it marks the "
                 "coefficient as hand-set, which is what it is until somebody "
                 "measures it.")
    missing = [name for name in node.params if name not in CONTROLS]
    if missing:
        st.caption("Recorded but not modelled here: " + ", ".join(missing))
    if not editable and not missing and not node.transmission_key:
        st.caption("This item has no adjustable model parameter.")

    if st.button("Done", use_container_width=True):
        st.session_state.pop(_key("open_optic"), None)
        st.rerun()


def _without_effect(etalon_model, eom_model):
    """Controls of the default routes that a physical route replaces."""
    return ((*ETALON_KEYS,) if etalon_model == "physical" else ()) + (
        ("eom_rf_dbm",) if eom_model == "physical" else ())


def _render_optic_panel(part, node_id, settings, detection, *, foci=()):
    """Summary of the selected optic, with a way into its editor."""
    try:
        node = part.node(node_id)
    except KeyError:
        return
    values = {f.name: getattr(settings, f.name) for f in fields(settings)}
    values.update({f.name: getattr(detection, f.name) for f in fields(detection)})
    values["eom_offset_mhz"] = settings.lab_tpd_mhz
    for index, name in enumerate(ETALON_KEYS):
        values[name] = settings.etalon_detune_ghz[index]

    title = (node.display_label or node.id).replace("*", r"\*")
    st.markdown(f"**{title}**")
    if node.note:
        st.caption(node.note)
    _render_hardware_details(node_id)
    unused = _without_effect(settings.etalon_model, settings.eom_model)
    rows = [(CONTROLS[name][0] if name in CONTROLS else name,
             (f"{values[name]:.4g}" if values.get(name) is not None else "model default")
             + (f" {CONTROLS[name][1]}" if name in CONTROLS else ""))
            for name in node.params if name not in unused]
    focus = next((item for item in foci if item.lens == node_id), None)
    if focus is not None:
        rows.append(("Focus", focus_text(focus)))
    if rows:
        st.markdown(_markdown_table(("Parameter", "Value"), rows))
    if focus is not None and focus.reason:
        st.caption(f"Not marked on the table: {focus.reason}.")
    if st.button("Edit…", key=f"edit_{part.key}_{node_id}",
                 use_container_width=True):
        st.session_state[_key("open_optic")] = node_id
        st.rerun()


def _render_hardware_details(node_id):
    # The bench record describes the lab setup, not the one on screen (D40).
    if _selected_profile() != LAB_PROFILE:
        return
    apparatus = default_apparatus()
    for item in apparatus.equipment_for_node(node_id):
        st.markdown(f"**{item.label}** · {item.model_label or 'model unknown'}")
        st.caption(f"Status: {item.status} · sources: {', '.join(item.source_ids)}")
        if item.notes:
            st.caption(item.notes)


#: What can be dropped on a point of the table. The last two need a photodiode,
#: exactly as on the bench, so they read through one rather than off the beam.
INSTRUMENTS = ("Power meter", "Beam profiler", "Wavemeter", "Photodiode",
               "Oscilloscope", "Spectrum analyser")


def _detector_from_calibration(calibration, geometry=None, detection=None):
    own = BalancedPhotodetector.from_calibration(calibration, detection, geometry)
    c = calibration.value
    return instruments.Photodiode.from_detector(
        own, monitor_bandwidth_hz=c("bpd_monitor_bandwidth_hz"),
        monitor_noise_rms_v=c("bpd_monitor_noise_rms_v"))


def _read_instrument(choice, reading, result, calibration, detection):
    """Run the chosen instrument against a probed beam.

    A twin plane whose power is undetermined (only a route total is known) has
    no beam power to measure; power-dependent instruments return None there."""
    beam = reading.beam
    record = getattr(reading, "power", None) or getattr(reading, "power_record", None)
    if (reading.link.beam in ("probe", "conjugate") and record is not None
            and record.power_w is None and choice != "Wavemeter" and choice != "Beam profiler"):
        return None
    seed_offset = result.chain.seed_offset_hz
    # Only the seed path has a "wanted" line; asking the pump about one would
    # report zero and mean nothing.
    wanted = {
        "seed": seed_offset,
        "probe": seed_offset,
        "conjugate": -seed_offset,
    }.get(reading.link.beam)

    if choice == "Power meter":
        return instruments.PowerMeter(wanted_offset_hz=wanted).measure(beam)
    if choice == "Beam profiler":
        return instruments.BeamProfiler().measure(beam)
    if choice == "Wavemeter":
        return instruments.Wavemeter(wanted_offset_hz=wanted).measure(beam)

    detector = _detector_from_calibration(calibration, result.geometry, detection)
    if choice == "Photodiode":
        ref_i = None
        if reading.link.beam in ("probe", "conjugate") and result.readout is not None:
            partner = "conjugate" if reading.link.beam == "probe" else "probe"
            partner_arm = next(
                (a for a in result.readout.arms if a.name == partner), None
            )
            if partner_arm is not None:
                ref_i = detector.responsivity_a_per_w * partner_arm.power_w
        return detector.measure(beam, reference_current_a=ref_i)

    signal = detector.convert(beam)
    if choice == "Oscilloscope":
        return _scope_reading(signal, result, reading)
    if choice == "Spectrum analyser":
        readout = result.readout
        balanced = reading.link.beam in ("probe", "conjugate")
        total = (readout.total_power_w
                 if balanced and readout else beam.total_power_w)
        return instruments.SpectrumAnalyzer().analyze(
            signal,
            result.gain_referred_noise_db if balanced else None,
            total_power_w=total,
            noise_model=(getattr(result, "noise_model", None) if balanced else None),
            pump_leakage_dbm=(detection.pump_leakage_dbm
                              if balanced else None),
            eom_noise=(readout.eom_noise
                       if balanced and readout else None))
    raise KeyError(choice)


def _scope_reading(signal, result, reading):
    """Return a swept-frequency trace or a synthetic time trace."""
    mode = st.session_state.get(_key("scope_mode"), "Scan")
    if mode == "Scan" and result.raw is not None:
        curve = getattr(result, "gain_curve", result.raw)
        axis = np.asarray(curve["probe_axis_GHz"])
        beam_name = reading.link.beam
        gain_key = {"probe": "G_s", "conjugate": "G_c"}.get(beam_name)
        if gain_key is None:
            power = np.full_like(axis, reading.beam.total_power_w, dtype=float)
        else:
            arm_index = 0 if beam_name == "probe" else 1
            # The trace is the curve, so its own value at the point sets the scale.
            operating_gain = getattr(result, "curve_gains", result.gains)[arm_index]
            wanted_offset = (
                -result.chain.seed_offset_hz
                if beam_name == "conjugate"
                else result.chain.seed_offset_hz
            )
            wanted = reading.beam.power_at(wanted_offset)
            scale = wanted / operating_gain if operating_gain > 0.0 else 0.0
            background = max(reading.beam.total_power_w - wanted, 0.0)
            power = np.asarray(curve[gain_key]) * scale + background
        return instruments.Oscilloscope().scan(
            signal, axis, power, x_label="Probe frequency", x_unit="GHz")
    return instruments.Oscilloscope().timeseries(signal)


def _render_reading(reading):
    """Render an instrument reading and its provenance."""
    if reading.synthesised:
        st.markdown(
            "<div class='sabes-synth'>SYNTHESISED — an illustrative trace built "
            "from the declared model inputs. It is not a measured-shape "
            "reproduction or validation evidence.</div>", unsafe_allow_html=True)
    if reading.note:
        st.caption(reading.note)

    st.markdown(_markdown_table(
        ("Quantity", "Value"),
        [(q.label, q.formatted()) for q in reading.quantities]))
    _render_warnings(reading.warnings)
    if reading.trace is not None:
        _render_trace(reading.trace)


def _render_trace(trace):
    import matplotlib.pyplot as plt

    with PLOT_LOCK:
        figure, axis = plt.subplots(figsize=(7.2, 3.0))
        try:
            for index, (name, values) in enumerate(trace.series.items()):
                colour = LINE_CYCLE[index % len(LINE_CYCLE)]
                if trace.kind == "stem":
                    axis.vlines(trace.x, 0 if min(values) >= 0 else min(values),
                                values, linewidth=2.0, colors=colour)
                    axis.plot(trace.x, values, "o", markersize=4, label=name, color=colour)
                else:
                    # The analyser uses the three screen colours twice.
                    axis.plot(trace.x, values, linewidth=1.4, label=name,
                              color=colour, linestyle="-" if index < 3 else "--")
            axis.set_xlabel(_axis_label(trace.x_label, trace.x_unit))
            axis.set_ylabel(_axis_label(trace.y_label, trace.y_unit))
            if len(trace.series) > 1:
                axis.legend(fontsize=8, loc="best")
            axis.grid(alpha=0.3)
        except BaseException:
            plt.close(figure)
            raise
        render_fig(figure)



def _render_origin_figure(figure):
    """Render an Origin-style SA figure directly without plot_theme restyling."""
    import io
    import matplotlib.pyplot as plt

    buf = io.BytesIO()
    try:
        figure.savefig(buf, format="png", dpi=160,
                       facecolor=figure.get_facecolor())
        buf.seek(0)
    finally:
        plt.close(figure)
    st.image(buf, use_container_width=True)


def _apply_origin_frame(axis, palette):
    """Apply closed 4-sided frame with inward major/minor ticks and no grid."""
    from matplotlib.ticker import AutoMinorLocator

    axis.set_facecolor(palette["surface"])
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color(palette["ink"])
        spine.set_linewidth(0.9)
    axis.tick_params(
        which="major", direction="in", top=True, right=True,
        length=4.5, width=0.8, colors=palette["ink"],
    )
    axis.tick_params(
        which="minor", direction="in", top=True, right=True,
        length=2.4, width=0.6, colors=palette["ink"],
    )
    axis.xaxis.set_minor_locator(AutoMinorLocator())
    axis.yaxis.set_minor_locator(AutoMinorLocator())
    axis.grid(visible=False, which="both")


def _render_bench_trace(trace, marker_mhz, *, unit="dBm", simulated=False, measured=()):
    """Render an Origin-style Fig. 3(a) SA trace with direct trace labels.

    ``measured`` holds a loaded set as (name, x in MHz, level): Pump, Elec., SQL
    and FWM, drawn on their own bins. The calculated lines then fade behind them.
    """
    import math
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator

    palette = theme.tokens()
    # Light of a beam has its colour from the table (D42). Noise levels do not.
    colour_map = {
        "SQL": palette["cobalt"],
        "electronic": palette["ink"],
        "pump": BEAM_STYLE[BEAM_PUMP]["stroke"],
        "probe": BEAM_STYLE[BEAM_PROBE]["stroke"],
        "conjugate": BEAM_STYLE[BEAM_CONJUGATE]["stroke"],
    }
    style_map = {
        "SQL": "-",
        "electronic": "-",
        "pump": "--",
        "probe": ":",
        "conjugate": "-.",
    }
    with PLOT_LOCK:
        figure, axis = plt.subplots(figsize=(7.2, 3.0))
        try:
            figure.patch.set_facecolor(palette["surface"])
            _apply_origin_frame(axis, palette)

            x = np.asarray(trace.x, dtype=float)
            x_min = float(np.nanmin(x))
            x_max = float(np.nanmax(x))
            all_finite = []
            label_points = []
            shown_names = {"electronic": "Elec.", "pump": "Pump"}
            faded = bool(measured)
            for name, raw_vals in trace.series.items():
                vals = np.asarray(raw_vals, dtype=float)
                colour = colour_map.get(name, palette["ink"])
                style = style_map.get(name, "-")
                axis.plot(x, vals, linewidth=0.9, color=colour, linestyle=style,
                          alpha=0.4 if faded else 1.0)
                fin = np.isfinite(vals)
                if np.any(fin):
                    all_finite.append(vals[fin])
                    if faded:
                        continue
                    # Use the last 10% mean so direct labels follow the trace height.
                    fin_idx = np.flatnonzero(fin)
                    tail = fin_idx[max(0, len(fin_idx) - max(5, len(fin_idx) // 10)):]
                    label_points.append((shown_names.get(name, name),
                                         float(np.mean(vals[tail])), colour, style))

            measured_look = {"Pump": (colour_map["pump"], (0, (5, 1.5))),
                             "Elec.": (palette["ink"], "-"),
                             "SQL": (palette["cobalt"], "-")}
            for name, m_x, m_y in measured:
                colour, style = measured_look.get(name, (palette["burgundy"], "-"))
                m_x = np.asarray(m_x, dtype=float)
                m_y = np.asarray(m_y, dtype=float)
                axis.plot(m_x, m_y, linewidth=0.9, color=colour, linestyle=style)
                # The zero-frequency line stays drawn but does not set the scale.
                inside = (np.isfinite(m_y) & (m_x >= max(x_min, measured_traces.SCALE_FROM_MHZ))
                          & (m_x <= x_max))
                if np.any(inside):
                    all_finite.append(m_y[inside])
                    idx = np.flatnonzero(inside)
                    tail = idx[max(0, len(idx) - max(5, len(idx) // 10)):]
                    label_points.append((name, float(np.mean(m_y[tail])), colour, style))

            axis.set_xlim(x_min, x_max)
            if unit == "dBm":
                y_lo, y_hi = -100.0, -65.0
                if all_finite:
                    merged = np.concatenate(all_finite)
                    d_min = float(np.min(merged))
                    d_max = float(np.max(merged))
                    if d_min < y_lo:
                        y_lo = math.floor(d_min / 5.0) * 5.0
                    if d_max > y_hi:
                        y_hi = math.ceil(d_max / 5.0) * 5.0
                axis.set_ylim(y_lo, y_hi)
                axis.yaxis.set_major_locator(MultipleLocator(5.0))
                axis.set_ylabel("Noise power (dBm)", color=palette["ink"])
            else:
                axis.set_ylabel(_axis_label(trace.y_label, trace.y_unit),
                                color=palette["ink"])

            if marker_mhz is not None and np.isfinite(marker_mhz):
                axis.axvline(float(marker_mhz), color=palette["muted"],
                             linestyle=":", linewidth=0.8)

            # Place direct labels in a clean right margin outside the frame
            # with collision avoidance so labels never touch traces or each other.
            y_lo_cur, y_hi_cur = axis.get_ylim()
            y_span = float(y_hi_cur - y_lo_cur)
            min_gap = 0.085 * y_span
            label_points.sort(key=lambda item: item[1])
            targets = [item[1] for item in label_points]
            placed = list(targets)
            for i in range(1, len(placed)):
                if placed[i] - placed[i - 1] < min_gap:
                    placed[i] = placed[i - 1] + min_gap
            # Shift downward if top label exits the frame.
            if placed and placed[-1] > y_hi_cur - 0.04 * y_span:
                overflow = placed[-1] - (y_hi_cur - 0.04 * y_span)
                placed = [y - overflow for y in placed]
            x_lbl = x_max + 0.02 * (x_max - x_min)
            for (name, _ly, colour, style), py in zip(label_points, placed):
                # A piece of the line, then the name in ink: readable in grey too.
                axis.add_artist(Line2D([x_lbl, x_lbl + 0.035 * (x_max - x_min)], [py, py],
                                       color=colour, linestyle=style, linewidth=1.4,
                                       clip_on=False))
                axis.text(x_lbl + 0.045 * (x_max - x_min), py, name, color=palette["ink"],
                          fontsize=8.5, fontweight="medium", va="center", ha="left",
                          clip_on=False)

            if simulated or measured:
                key_text = ("Measured; calculated lines faint" if measured
                            else "Simulated noise")
                axis.text(0.02, 0.94, key_text,
                          transform=axis.transAxes, color=palette["muted"],
                          fontsize=7.5, va="top", ha="left")

            axis.set_xlabel("Frequency (MHz)", color=palette["ink"])
            figure.subplots_adjust(left=0.10, right=0.85, top=0.95, bottom=0.17)
        except BaseException:
            plt.close(figure)
            raise
        _render_origin_figure(figure)


def _render_power_test_plot(fit_data):
    """Render Fig. 3(b)-style noise power (pW) vs optical power (uW)."""
    import matplotlib.pyplot as plt

    palette = theme.tokens()
    x = np.asarray(fit_data["optical_power_uw"], dtype=float)
    y = np.asarray(fit_data["noise_power_pw"], dtype=float)
    slope = float(fit_data["fit_slope_pw_per_uw"])
    intercept = float(fit_data["fit_intercept_pw"])
    x_line = np.linspace(0.0, max(float(np.max(x)), 1.0) * 1.08, 60)
    y_line = slope * x_line + intercept

    with PLOT_LOCK:
        figure, axis = plt.subplots(figsize=(6.4, 2.5))
        try:
            figure.patch.set_facecolor(palette["surface"])
            _apply_origin_frame(axis, palette)
            axis.plot(x_line, y_line, color=palette["cobalt"], linewidth=0.95)
            axis.plot(x, y, "o", color=palette["ink"], markersize=4.5)
            axis.set_xlabel("Optical power (uW)", color=palette["ink"])
            axis.set_ylabel("Noise power (pW)", color=palette["ink"])
            axis.set_xlim(0.0, float(x_line[-1]))
            axis.set_ylim(0.0, max(float(np.max(y_line)), float(np.max(y)), 1e-6) * 1.15)
            figure.subplots_adjust(left=0.11, right=0.97, top=0.95, bottom=0.20)
        except BaseException:
            plt.close(figure)
            raise
        _render_origin_figure(figure)


def _fmt_sig4(value, suffix=""):
    if value is None or not np.isfinite(value):
        return "—"
    text = display_number(float(value), digits=4)
    return f"{text} {suffix}".strip() if suffix else text


def _render_sa_bench_view(probed, result, calibration, det_settings):
    """Render the SA04 Bench view matching Sim et al. (2025) Fig. 3(a)-(b)."""
    from gabes import spectrum_analyzer as sa

    st.divider()
    st.markdown("###### Spectrum analyser")

    start_mhz = float(st.session_state[_key("sa_bench_start_mhz")])
    stop_mhz = max(float(st.session_state[_key("sa_bench_stop_mhz")]),
                   start_mhz + 0.01)
    points = int(st.session_state[_key("sa_bench_points")])
    vbw_on = bool(st.session_state[_key("sa_bench_vbw_on")])
    vbw_khz = float(st.session_state[_key("sa_bench_vbw_khz")])
    swt_auto = bool(st.session_state[_key("sa_bench_swt_auto")])
    swt_s_manual = float(st.session_state[_key("sa_bench_swt_s")])
    sa_floor_mode = str(st.session_state[_key("sa_bench_floor_mode")])
    sa_floor_dbm_hz = float(st.session_state[_key("sa_bench_sa_floor_dbm_hz")])
    averages = int(st.session_state[_key("sa_bench_averages")])
    display_unit = str(st.session_state[_key("sa_bench_unit")])
    display_mode = str(st.session_state[_key("sa_bench_display")])
    show_single_arms = bool(st.session_state[_key("sa_bench_single_arms")])
    bypass_mw = float(st.session_state[_key("sa_bench_bypass_mw")])
    rin_on = bool(st.session_state[_key("sa_bench_rin_on")])
    rin_dbc = float(st.session_state[_key("sa_bench_rin_dbc_hz")])
    rin_mode_label = str(st.session_state[_key("sa_bench_rin_mode")])

    # Compact primary row above the plot.
    p_cols = st.columns(4)
    with p_cols[0]:
        bench_scope = _render_mode_choice(
            st.radio, "sa_bench_scope", "Measurement scope",
            ("Balanced detector", "Local beam tap"),
            horizontal=True)
    with p_cols[1]:
        if bench_scope == "Balanced detector":
            bench_source = _render_mode_choice(
                st.radio, "sa_bench_source", "Source",
                ("Table detector currents", "Explicit powers"),
                horizontal=True)
        else:
            bench_source = "Local tap"
    with p_cols[2]:
        rbw_choices = [f / 1e3 for f in sa.DSA875_RBW_STEPS_HZ]
        rbw_cur = float(st.session_state[_key("sa_bench_rbw_khz")])
        rbw_near = rbw_choices[int(np.argmin(np.abs(np.asarray(rbw_choices) - rbw_cur)))]
        rbw_khz = float(st.selectbox(
            "RBW [kHz]", rbw_choices, format_func=lambda v: f"{v:g}",
            **_bind("sa_bench_rbw_khz", rbw_near)))
    with p_cols[3]:
        marker_mhz = st.number_input(
            "Marker [MHz]", min_value=start_mhz, max_value=stop_mhz,
            step=0.05, format="%.3f",
            **_bind("sa_bench_marker_mhz",
                    float(np.clip(st.session_state[_key("sa_bench_marker_mhz")],
                                  start_mhz, stop_mhz))))

    det_obj = _detector_from_calibration(calibration, result.geometry, det_settings)
    elec_psd, elec_quadratic = det_obj.electronic_noise_coefficients

    if bench_scope == "Local beam tap":
        if probed is None:
            st.info("Click a beam on the optical table to inspect a local tap.")
            return
        tap_sig = det_obj.convert(probed.beam)
        tap_arm = sa.ArmOperatingState(
            name=probed.link.beam,
            light_current_a=tap_sig.dc_current_a,
            optical_power_w=tap_sig.optical_power_w,
        )
        bench_budget = sa.compute_reference_budget(
            tap_arm, None,
            electronic_dark_psd_a2_per_hz=elec_psd,
            electronic_dark_quadratic_a2_per_hz3=elec_quadratic,
            mode="local_tap", plane="local_tap",
            rf_transimpedance_v_per_a=det_obj.transimpedance_v_per_a,
            rf_max_swing_v=det_obj.rf_max_swing_v,
            monitor_gain_v_per_a=det_obj.monitor_gain_v_per_a,
            monitor_max_v=det_obj.monitor_max_v,
        )
        include_single = False
    elif bench_source == "Explicit powers":
        ec_cols = st.columns(2)
        with ec_cols[0]:
            probe_uw = st.number_input(
                "Probe power [µW]", min_value=0.0, max_value=100000.0,
                step=1.0, format="%.1f",
                **_bind("sa_bench_probe_uw", float(st.session_state[_key("sa_bench_probe_uw")])))
        with ec_cols[1]:
            conj_uw = st.number_input(
                "Conjugate power [µW]", min_value=0.0, max_value=100000.0,
                step=1.0, format="%.1f",
                **_bind("sa_bench_conj_uw", float(st.session_state[_key("sa_bench_conj_uw")])))
        probe_w = float(probe_uw) * 1e-6
        conj_w = float(conj_uw) * 1e-6
        explicit = sa.ExplicitCurrentInput(
            probe_current_a=det_obj.responsivity_a_per_w * probe_w,
            conjugate_current_a=det_obj.responsivity_a_per_w * conj_w,
        )
        # Enforce RF swing and Monitor saturation limits for explicit powers too.
        bench_budget = sa.compute_reference_budget(
            sa.ArmOperatingState("probe", explicit.probe_current_a,
                                 optical_power_w=probe_w),
            sa.ArmOperatingState("conjugate", explicit.conjugate_current_a,
                                 optical_power_w=conj_w),
            electronic_dark_psd_a2_per_hz=elec_psd,
            electronic_dark_quadratic_a2_per_hz3=elec_quadratic,
            mode="balanced",
            bypass_available_w=bypass_mw * 1e-3,
            ledger=explicit.initial_ledger,
            rf_transimpedance_v_per_a=det_obj.transimpedance_v_per_a,
            rf_max_swing_v=det_obj.rf_max_swing_v,
            monitor_gain_v_per_a=det_obj.monitor_gain_v_per_a,
            monitor_max_v=det_obj.monitor_max_v,
        )
        include_single = show_single_arms
    else:
        bench_budget = bridge.sa_bench_reference(
            result, det_settings, calibration,
            bypass_available_w=bypass_mw * 1e-3)
        include_single = show_single_arms

    vbw_hz = (vbw_khz * 1e3) if vbw_on else None
    span_hz = (stop_mhz - start_mhz) * 1e6
    auto_swt = sa.auto_sweep_time_s(span_hz, float(rbw_khz) * 1e3, vbw_hz)
    effective_swt = auto_swt if swt_auto else swt_s_manual

    bench_sa = instruments.BenchSpectrumAnalyzer(
        start_hz=start_mhz * 1e6,
        stop_hz=stop_mhz * 1e6,
        points=points,
        rbw_hz=float(rbw_khz) * 1e3,
        vbw_hz=vbw_hz,
        sweep_time_s=effective_swt,
        averages=averages,
        gain_convention="open_circuit",
        load_ohm=50.0,
        output_impedance_ohm=50.0,
        sa_danl_dbm_per_hz=(sa_floor_dbm_hz
                            if sa_floor_mode == "Flat override" else None),
        sa_floor_bands=sa.DSA875_DANL_BANDS_DBM_PER_HZ,
        min_valid_rf_hz=sa.DSA875_MIN_RF_HZ,
        display_unit=display_unit,
    )
    include_sample = display_mode == "Simulated noise"
    # C6: Call evaluate ONCE per redraw and pass it to analyze_budget.
    bench_eval = bench_sa.evaluate(
        bench_budget,
        transimpedance_v_per_a=det_obj.transimpedance_v_per_a,
        bandwidth_hz=det_obj.bandwidth_hz,
        include_single_arms=include_single,
        include_sample=include_sample,
        seed=0,
    )
    base_p_i = bench_budget.probe_arm.light_current_a
    base_c_i = (bench_budget.conjugate_arm.light_current_a
                if bench_budget.conjugate_arm is not None else 0.0)
    rin_per_hz = decibel.from_db(rin_dbc) if rin_on else 0.0
    rin_mode_key = "single_arm" if rin_mode_label == "Single arm" else "common_mode"
    three_pwr = bench_sa.three_power_test(
        base_p_i, base_c_i,
        electronic_dark_psd_a2_per_hz=bench_budget.dark_psd_at(float(marker_mhz) * 1e6),
        fractional_rin_per_hz=rin_per_hz,
        rin_mode=rin_mode_key,
        rf_transimpedance_v_per_a=det_obj.transimpedance_v_per_a,
        rf_max_swing_v=det_obj.rf_max_swing_v,
        monitor_gain_v_per_a=det_obj.monitor_gain_v_per_a,
        monitor_max_v=det_obj.monitor_max_v,
    )
    bench_reading = bench_sa.analyze_budget(
        bench_budget,
        transimpedance_v_per_a=det_obj.transimpedance_v_per_a,
        bandwidth_hz=det_obj.bandwidth_hz,
        marker_hz=float(marker_mhz) * 1e6,
        include_single_arms=include_single,
        include_sample=include_sample,
        seed=0,
        three_power=three_pwr,
        evaluation=bench_eval,
    )
    mk = bench_reading.payload["marker"]

    _render_warnings(bench_reading.warnings)

    loaded_traces, _problems = measured_traces.loaded(_key)
    if bench_reading.trace is not None:
        _render_bench_trace(
            bench_reading.trace, mk["rf_hz"] / 1e6,
            unit=display_unit, simulated=include_sample,
            measured=measured_traces.overlays(loaded_traces, display_unit))

    mk_rows = [
        ("Marker", _fmt_sig4(mk["rf_hz"] / 1e6, "MHz")),
        ("RBW / VBW", (f"{_fmt_sig4(mk['enbw_hz'] / 1e3, 'kHz')} / "
                       f"{_fmt_sig4(vbw_khz * 1e3, 'Hz') if vbw_on else 'off'}")),
        ("SWT", (f"{_fmt_sig4(effective_swt, 's')} (Auto)"
                 if swt_auto else _fmt_sig4(effective_swt, "s"))),
        ("SQL", _fmt_sig4(mk["sql_total_level"], display_unit)),
        ("SQL − Elec.", _fmt_sig4(mk["shot_level"], display_unit)),
        ("Elec.", _fmt_sig4(mk["dark_level"], display_unit)),
        ("Clearance ((SQL − Elec.)/Elec.)", _fmt_sig4(mk["clearance_db"], "dB")),
        ("Probe / conjugate", (f"{_fmt_sig4(base_p_i * 1e6, 'µA')} / "
                               f"{_fmt_sig4(base_c_i * 1e6, 'µA')}")),
    ]
    if bench_budget.bypass is not None:
        bp = bench_budget.bypass
        bp_text = (f"T = {_fmt_sig4(bp.transmission)} "
                   f"({_fmt_sig4(bp.attenuation_db, 'dB')})"
                   if bp.valid and bp.transmission is not None and np.isfinite(bp.attenuation_db)
                   else (bp.reason or "unavailable"))
        mk_rows.append(("Bypass", bp_text))
    st.markdown(_markdown_table(("Marker quantity", "Value"), mk_rows))

    with st.expander("Acquisition & analyser settings"):
        s_cols = st.columns(4)
        with s_cols[0]:
            st.number_input(
                "Start [MHz]", min_value=0.0, max_value=100.0,
                step=0.1, format="%.3f", **_bind("sa_bench_start_mhz", start_mhz))
            _render_bool_control("Enable VBW filter", "sa_bench_vbw_on")
            _render_bool_control("Show single-arm traces", "sa_bench_single_arms")
        with s_cols[1]:
            st.number_input(
                "Stop [MHz]", min_value=start_mhz + 0.01, max_value=200.0,
                step=0.5, format="%.3f", **_bind("sa_bench_stop_mhz", stop_mhz))
            vbw_choices = [f / 1e3 for f in sa.DSA875_VBW_STEPS_HZ]
            vbw_near = vbw_choices[
                int(np.argmin(np.abs(np.asarray(vbw_choices) - vbw_khz)))]
            st.selectbox(
                "VBW [kHz]", vbw_choices, format_func=lambda v: f"{v:g}",
                disabled=not vbw_on, **_bind("sa_bench_vbw_khz", vbw_near))
            _render_bool_control("Auto SWT", "sa_bench_swt_auto")
        with s_cols[2]:
            st.number_input(
                "Points", min_value=11, max_value=4001,
                step=50, **_bind("sa_bench_points", points))
            st.number_input(
                "Averages (m)", min_value=1, max_value=10000,
                step=1, **_bind("sa_bench_averages", averages))
            st.number_input(
                "SWT [s]", min_value=0.001, max_value=1500.0,
                step=0.1, format="%.2f", disabled=swt_auto,
                **_bind("sa_bench_swt_s", float(auto_swt if swt_auto else swt_s_manual)))
        with s_cols[3]:
            _render_mode_choice(
                st.selectbox, "sa_bench_unit", "Scale", ("dBm", "dBm/Hz"))
            _render_mode_choice(
                st.radio, "sa_bench_display", "Display",
                ("Simulated noise", "Expectation"), horizontal=True)
            st.number_input(
                "Bypass available [mW]", min_value=0.0, max_value=50.0,
                step=0.5, format="%.2f",
                **_bind("sa_bench_bypass_mw", bypass_mw))
        f_cols = st.columns(2)
        with f_cols[0]:
            _render_mode_choice(
                st.radio, "sa_bench_floor_mode", "SA floor",
                ("DSA875 band table", "Flat override"), horizontal=True,
                help="DSA875 typ., preamp off, 0 dB atten. (upper limits per band): "
                     "-120 dBm/Hz (9-100 kHz), -138 dBm/Hz (0.1-5 MHz), "
                     "-144 dBm/Hz (5 MHz-1.5 GHz).")
        with f_cols[1]:
            st.number_input(
                "Flat SA floor [dBm/Hz]",
                min_value=-180.0, max_value=-80.0,
                step=1.0, format="%.1f",
                disabled=(sa_floor_mode != "Flat override"),
                **_bind("sa_bench_sa_floor_dbm_hz", sa_floor_dbm_hz))

    measured_traces.render_controls(_key, display_unit)

    # Fig. 3(b)-style power test plot; numeric table inside expander below.
    fit_data = sa.three_power_integrated_pw(
        three_pwr, bench_eval.settings, float(marker_mhz) * 1e6,
        det_obj.responsivity_a_per_w)
    st.markdown("###### Power test")
    _render_warnings(three_pwr.warnings)
    _render_power_test_plot(fit_data)

    with st.expander("Power test table"):
        rc1, rc2 = st.columns(2)
        with rc1:
            _render_bool_control("Include fractional RIN", "sa_bench_rin_on")
        with rc2:
            _render_mode_choice(
                st.radio, "sa_bench_rin_mode", "RIN coupling",
                ("Common mode", "Single arm"), horizontal=True)
        st.number_input(
            "Fractional RIN [dBc/Hz]", min_value=-180.0, max_value=-60.0,
            step=1.0, format="%.1f", disabled=not rin_on,
            **_bind("sa_bench_rin_dbc_hz", rin_dbc))
        p_rows = []
        for idx, case in enumerate(three_pwr.all_cases):
            s_step = "—" if case.shot_step_db is None else f"{case.shot_step_db:+.3f} dB"
            r_step = "—" if case.rin_step_db is None else f"{case.rin_step_db:+.3f} dB"
            p_rows.append((
                case.label,
                _fmt_sig4(fit_data["optical_power_uw"][idx], "µW"),
                _fmt_sig4(fit_data["noise_power_pw"][idx], "pW"),
                s_step,
                r_step,
            ))
        st.markdown(_markdown_table(
            ("Case", "Optical power", "Noise power", "Shot Δ/step", "RIN Δ/step"),
            p_rows))
        st.caption(
            f"Linear fit intercept: {_fmt_sig4(fit_data['fit_intercept_pw'], 'pW')} "
            f"(electronic: {_fmt_sig4(fit_data['electronic_intercept_pw'], 'pW')})")

    st.download_button(
        "Download SA bench JSON",
        sa_bench_export_json(bench_eval, float(marker_mhz) * 1e6,
                             three_power=three_pwr),
        file_name="sabes_sa_bench.json",
        mime="application/json")


def _axis_label(label, unit):
    """Matplotlib strings stay ASCII -- the mathtext layout lock in the GABES
    app is there because unicode in axis labels has crashed layout before."""
    text = f"{label} [{unit}]" if unit else label
    return text.replace("µ", "u").replace("√", "sqrt").replace("²", "^2")


def _power_rows(reading):
    """Power at this plane, and for the twins the detector end and route total."""
    record = getattr(reading, "power", None) or getattr(reading, "power_record", None)
    if record is None or record.status == "stage_state":
        return [("Power", f"{reading.beam.total_power_w * 1e3:.4g} mW")]
    here = ("Undetermined" if record.power_w is None
            else f"{record.power_w * 1e3:.4g} mW")
    rows = [("Power here", here)]
    if record.reference_power_w is not None and record.route_total_transmission is not None:
        rows.append(("Detector-end power", f"{record.reference_power_w * record.route_total_transmission * 1e3:.4g} mW"))
        rows.append(("Cell exit → detector", f"{record.route_total_transmission:.4f}"))
    if record.leakage_w is not None:
        rows.append(("Pump leakage (separate)", f"{record.leakage_w * 1e6:.4g} µW"))
    return rows


def _render_probe_panel(reading):
    if reading is None:
        st.caption("No beam there. Click a beam to probe it, or an optic to "
                   "select it.")
        return
    link = reading.link
    st.markdown(f"**{link.beam} beam** · {link.a} → {link.b}")
    plane = getattr(reading, "plane", None)
    distance = (plane.s_m if plane is not None else
                reading.distance_along_m if link.path_m is not None else None)
    record = getattr(reading, "power", None) or getattr(reading, "power_record", None)
    rows = [
        *_power_rows(reading),
        ("1/e² radius", f"{reading.beam.mode.radius_m * 1e6:.4g} µm"),
        ("Along this segment",
         "Undetermined" if distance is None else f"{distance * 1e3:.4g} mm"),
        ("Spectral lines", str(len(reading.beam.lines))),
    ]
    if link.path_m is not None:
        uncertainty = getattr(link, "uncertainty_m", None)
        bound = "" if uncertainty is None else f" ± {uncertainty * 1e3:.3g} mm"
        rows.append(("Segment length",
                     f"{link.path_m * 1e3:.4g} mm{bound} ({link.provenance})"))
    if plane is not None:
        rows.append(("Reference plane", plane.reference_plane.replace("_", " ")))
    st.markdown(_markdown_table(("Quantity", "Value"), rows))
    if record is not None and record.scope and record.status not in ("stage_state",):
        st.caption(f"Power: {record.scope}.")


def _physical_probe(part, point, chain, *, twin, detection, calibration,
                    twin_reference=None):
    """Resolve the folded-view click through the BP1 branch/plane contract."""
    from sabes.sim_gold_gaussian import trace_sim_gold_gaussian

    choices = probe_candidates_at(part, *point, chain, twin_states=twin,
                                  detection=detection, calibration=calibration,
                                  twin_reference_powers=twin_reference)
    selected = choices.selected
    if selected is None:
        return None
    if choices.overlap_count > 1:
        by_id = {item.plane.segment_id: item for item in choices.candidates}

        def route_label(segment_id):
            link = by_id[segment_id].link
            beam = "probe input" if link.beam == "seed" else link.beam
            return f"{beam} · {link.a} → {link.b}"

        key = _key(f"probe_route_{part.key}")
        if st.session_state.get(key) not in by_id:
            st.session_state.pop(key, None)
        segment = st.selectbox("Beam at probe", tuple(by_id),
                               format_func=route_label, key=key)
        selected = by_id[segment]
    if selected.plane.branch_id in ("pump", "seed"):
        from gabes_ui.sabes.sim_gold import FIXED_INCIDENT_DISPLAY

        trace = trace_sim_gold_gaussian(selected.plane.branch_id)
        sample = trace.at_plane(selected.plane)
        if sample is not None:
            # R18a: this reading is the fixed back-propagated display, not a
            # live propagation of the current incident beam and lenses.
            inferred = replace(selected.plane, scope=(
                f"{trace.launch_provenance}; fixed incident display "
                f"[{FIXED_INCIDENT_DISPLAY['id']}]: does not follow lens or input edits"))
            selected = replace(selected, plane=inferred,
                               beam=selected.beam.with_mode(sample.mode))
    return selected


def _render_table_tab(result, calibration, host, detection):
    settings, detection = _current()
    twin = _twin_states(result)
    twin_reference = _twin_reference_powers(result)
    selected = st.session_state.get(_key("selected"))

    # A radio rather than nested tabs: Streamlit does not re-lay-out custom
    # components inside an inactive tab, so a canvas that first mounts hidden
    # stays collapsed at zero height. Drawing one part at a time sidesteps that
    # and halves the work per rerun.
    parts = _table_parts()
    names = [p.title.split("—")[0].strip() for p in parts]
    choice = st.radio("Setup", names, key=_key("part"), horizontal=True,
                      label_visibility="collapsed")
    part = parts[names.index(choice)]
    folded = part is SIM_GOLD_PHYSICAL_LAYOUT

    st.caption(part.title)
    if folded:
        st.caption("Positions up to D1 and D2 are estimated from table holes "
                   "(25.4 mm pitch). Positions after them are approximate.")
    else:
        st.caption("The order follows the setup drawing. Spacing is approximate.")
    probe = st.session_state.get(_probe_key(part.key))
    foci = focus_markers(part, result.chain, settings, detection, calibration)
    spec = build_spec(part, result.chain, selected=selected,
                             probe=probe, twin_states=twin, foci=foci)
    event = canvas_module.svg_canvas(spec, selected=selected,
                                     key=f"sabes_table_{part.key}")
    if _handle_canvas_event(event, part.key):
        st.rerun()

    pending = st.session_state.get(_key("open_optic"))
    if pending:
        _optic_dialog(part.key, pending)

    swatches = " ".join(
        f"<span class='sabes-key'><i style='border-color:{colour};"
        f"border-top-style:{'dashed' if dashed else 'solid'}'></i>{escape(name)}</span>"
        for colour, dashed, name in legend_rows())
    st.markdown(
        f"<div class='sabes-legend'>{swatches}"
        "<span class='sabes-key sabes-key--note'>* Detailed component model "
        "not yet implemented</span></div>",
        unsafe_allow_html=True)

    profiler_mode = "Gaussian optics"
    left, right = st.columns([1, 1])
    with left:
        st.markdown("###### Selected optic")
        node_ids = [node.id for node in part.nodes if node.kind != "plane"]
        selector_key = _key(f"inspect_{part.key}")
        inspected = st.selectbox(
            "Inspect hardware", [None] + node_ids, key=selector_key,
            on_change=_inspect_changed, args=(part.key,),
            format_func=lambda value: ("Choose an optic" if value is None else
                                      part.node(value).display_label or value))
        selected = inspected
        if selected:
            _render_optic_panel(part, selected, settings, detection, foci=foci)
        else:
            st.caption("Click an optic or choose hardware above to inspect its "
                       "settings.")
    with right:
        st.markdown("###### Instrument")
        choice = _render_mode_choice(
            st.selectbox, "instrument", "Instrument", INSTRUMENTS,
            label_visibility="collapsed",
            help="Click anywhere on the table to put its head there. The "
                 "oscilloscope and the spectrum analyser read through a "
                 "photodiode, as they do on the bench.")
        if choice == "Beam profiler":
            modes = ("Gaussian optics", "Rb single-beam")
            if folded:
                modes += ("Sim Gold appearance",)
            profiler_mode = _render_mode_choice(
                st.radio, "profiler_model", "Profiler model", modes, horizontal=True)
        if choice == "Oscilloscope":
            st.caption("Monitor+ mainly probe, Monitor− mainly conjugate; "
                       "high-impedance input.")
            _render_mode_choice(st.radio, "scope_mode", "Mode", ("Scan", "Time series"),
                                horizontal=True, label_visibility="collapsed",
                     help="Scan is a swept-laser trace and is computed. Time "
                          "series is sampled from the modelled noise PSD.")
        if choice == "Spectrum analyser":
            _render_mode_choice(
                st.radio, "sa_mode", "Analyser view",
                ("Headroom", "Bench"),
                horizontal=True, label_visibility="collapsed")
        probed = None
        if profiler_mode == "Gaussian optics":
            if probe and folded:
                probed = _physical_probe(part, probe, result.chain, twin=twin,
                                         detection=detection, calibration=calibration,
                                         twin_reference=twin_reference)
            elif probe:
                probed = layout.beam_at(part, *probe, result.chain,
                                        twin_states=twin, detection=detection,
                                        calibration=calibration,
                                        twin_reference_powers=twin_reference)
            _render_probe_panel(probed)
            if probed is not None:
                scope = probed.plane.scope if folded else probed.mode_scope
                if scope:
                    st.caption(scope)
        elif profiler_mode == "Rb single-beam":
            st.caption("Choose an incident cell beam below. Profiles are shown at the cell exit "
                       "and a free-space camera plane.")

    if choice == "Beam profiler" and profiler_mode == "Rb single-beam":
        from gabes_ui.sabes.beam_profiler import cell_composition_source, render_profiler
        st.divider()
        render_profiler(result.chain, temperature_c=settings.cell_temp_c,
                        cell_length_m=calibration.value("cell_length_mm")*1e-3,
                        cell_composition=cell_composition_source(default_apparatus()))
        return

    if choice == "Beam profiler" and folded:
        from gabes_ui.sabes.sim_gold import render_appearance, render_gaussian

        st.divider()
        if profiler_mode == "Sim Gold appearance":
            render_appearance(key=_key("sim_gold_camera"))
            return
        if probed is not None:
            calculated_beam.render(part, probed, result.chain, result.params,
                                   detection=detection, calibration=calibration, key=_key)
        render_gaussian(key=_key("sim_gold_gaussian"), chain=result.chain, settings=settings,
                        observation=probed.plane if probed is not None else None)

    if choice == "Spectrum analyser" and st.session_state.get(_key("sa_mode")) == "Bench":
        _render_sa_bench_view(probed, result, calibration, detection)
        return

    if probed is not None:
        if probed.link.beam == "reference":
            st.caption("SQL bypass: available coherent branch power before "
                       "unmeasured attenuation. The ideal 50:50 split is a model "
                       "assumption. A matched-power SQL trace is not inferred.")
        st.divider()
        st.markdown(f"###### {choice} on the {probed.link.beam} beam")
        instrument_reading = _read_instrument(choice, probed, result, calibration, detection)
        if instrument_reading is None:
            st.info("Undetermined here: only the route's total transmission is known, "
                    "so the power at this plane is not resolved. Probe the cell exit "
                    "or the detector.")
        else:
            _render_reading(instrument_reading)


def _render_warnings(messages):
    """Draw messages in one container that is there without them too.

    Streamlit finds an element without a key by its place. A message that came or went
    would shift everything below it, close open groups and return to the first tab.
    """
    with st.container():
        for message in messages:
            st.warning(message, icon="⚠️")


def _markdown_table(header, rows):
    head = "| " + " | ".join(str(c).replace("|", "\\|") for c in header) + " |\n"
    rule = "|" + "|".join("---" for _ in header) + "|\n"
    body = "".join("| " + " | ".join(str(c) for c in row) + " |\n" for row in rows)
    return head + rule + body


def _noise_db_text(value, digits=2):
    """Format available NF-derived dB without converting unavailable to zero."""
    if value is not None and value == -np.inf:
        return "−∞ dB (ideal zero)"
    return (f"{value:+.{digits}f} dB"
            if value is not None and np.isfinite(value) else "unavailable")


def _budget_table(chain):
    rows = []
    for path, name, power_w, waist_m in chain.budget_rows():
        power = (f"{power_w * 1e3:.4f} mW" if power_w >= 1e-6
                 else f"{power_w * 1e6:.4f} µW")
        rows.append((path, name, power, f"{waist_m * 1e6:.0f} µm"))
    return _markdown_table(("Path", "Stage", "Power", "Waist w₀"), rows)


def _etalon_transfer_table(chain):
    """Return per-mode transmission through each etalon."""
    transfers = [row for row in chain.etalon_mode_transfers
                 if row.eom_power_fraction >= 1.0e-8]
    headers = ["Mode", "Offset", "At EOM"]
    headers += [f"T{k + 1}" for k in range(len(chain.etalon_filters))]
    headers += ["Net pass", "Filtered", "|Eout/Ein|", "At cell"]

    def power(value_w):
        if value_w >= 1.0e-6:
            return f"{value_w * 1e6:.3g} µW"
        if value_w >= 1.0e-9:
            return f"{value_w * 1e9:.3g} nW"
        return f"{value_w * 1e12:.3g} pW"

    rows = []
    for transfer in transfers:
        role = " wanted" if transfer.order == -1 else ""
        row = [f"n={transfer.order:+d}{role}",
               f"{transfer.offset_hz / 1e9:+.4f} GHz",
               f"{100.0 * transfer.eom_power_fraction:.3g} %"]
        row += [f"{100.0 * value:.3g} %"
                for value in transfer.stage_power_transmissions]
        row += [f"{100.0 * transfer.total_power_transmission:.3g} %",
                f"{100.0 * transfer.filtered_power_fraction:.3g} %",
                f"{100.0 * transfer.field_magnitude_transmission:.3g} %",
                power(transfer.cell_power_w)]
        rows.append(row)
    return _markdown_table(tuple(headers), rows)


def _provenance_panel(calibration):
    counts = calibration.evidence_counts()
    st.markdown(_markdown_table(("Evidence class", "Applicability", "Coefficients"), [
        (source, status.replace("_", " "), str(count))
        for (source, status), count in sorted(counts.items())
    ]))
    rows = []
    for coefficient in sorted(calibration, key=lambda c: c.name):
        evidence = coefficient.evidence
        applicability = evidence["applicability"]
        rows.append((
            coefficient.name, f"{coefficient.value:g}", coefficient.unit or "—",
            evidence["evidence_class"], applicability["status"].replace("_", " "),
            evidence["source"] or "unknown", coefficient.note,
        ))
    st.markdown(_markdown_table(
        ("Coefficient", "Value", "Unit", "Evidence", "Applicability", "Source", "Scope"),
        rows))


def _set_browser_title(title):
    """Retitle the browser tab, and keep it that way.

    `st.set_page_config` can only run once per app and GABES already called it,
    so the tab would otherwise still say GABES on a page meant to read as a
    separate site. A zero-height component reaching out to the top document fixes
    that -- but Streamlit re-asserts its configured title on every rerun, so a
    one-shot assignment flips back on the next interaction. An observer re-applies
    it, and disconnects itself the moment the URL stops being SABES so it cannot
    follow the user back to GABES.

    It targets `window.top`, not `window.parent`: Streamlit Community Cloud wraps
    the app in a second same-origin iframe, so reaching only one level up retitles
    a document nobody sees while the real browser tab keeps its old name.
    """
    import streamlit.components.v1 as components
    components.html(
        """
        <script>
        (function () {
          var want = %s;
          // Highest same-origin ancestor: the real tab locally, and the tab
          // rather than the Community Cloud wrapper when deployed.
          var host = window.parent, doc = null;
          try {
            window.top.document.title;
            host = window.top;
          } catch (e) { host = window.parent; }
          try { doc = host.document; } catch (e) { return; }

          if (host.__sabesTitleObserver) { host.__sabesTitleObserver.disconnect(); }
          function inSabes() {
            try { return host.location.search.indexOf('app=sabes') !== -1; }
            catch (e) { return false; }
          }
          function apply() {
            if (!inSabes()) {
              if (host.__sabesTitleObserver) {
                host.__sabesTitleObserver.disconnect();
                host.__sabesTitleObserver = null;
              }
              return;
            }
            if (doc.title !== want) { doc.title = want; }
          }
          var head = doc.querySelector('head');
          var obs = new MutationObserver(apply);
          obs.observe(head, {subtree: true, childList: true, characterData: true});
          host.__sabesTitleObserver = obs;
          apply();
        })();
        </script>
        """ % repr(title),
        height=0,
    )


def _fwm_readout_settings():
    """Carry the FWM readout choices across the separate SABES route."""
    settings = {}
    for name in FWM_READOUT_KEYS:
        key = skey(fwm.FWMScheme.name, name)
        if key in st.session_state:
            value = st.session_state[key]
            # Preserve values when the FWM widgets are absent from this route.
            st.session_state[key] = value
            settings[name] = value
    return settings


def _render_header(gate):
    """Mark and title with the model status, which it returns."""
    mark = "sabes-mark-v1-dark.svg" if theme.current_base() == "dark" else "sabes-mark-v1.svg"
    validation_level = gate.get("level", "MEAN_FIELD_DIAGNOSTIC").replace("_", " ").title()
    st.markdown(
        "<div class='sabes-header'><div class='sabes-title'>"
        "<h1><img class='sabes-mark' src='{mark}' alt=''>SABES</h1>"
        "<span class='g-chip g-chip--neutral sabes-status' "
        "aria-label='Validation level: {level}' "
        "title='Model status. See Detection for calculation details.'>{level}</span>"
        "</div><p>The EOM-based ⁸⁵Rb twin-beam apparatus, based on "
        "Sim, Kim &amp; Moon (2025).</p></div>".format(
            level=escape(validation_level), mark=svg_uri(asset_text(mark))),
        unsafe_allow_html=True,
    )
    return validation_level


def _missing_beam(params):
    """The beam without light at the cell, "pump" before "seed", None if both are there."""
    return next((beam for beam, name in (("pump", "pump_mw"), ("seed", "probe_uw"))
                 if params[name] <= 0.0), None)


def _render_without_gain(missing, result, calibration, host, detection, waiting):
    """The page without pump or seed light. The atoms have nothing to calculate then, but
    the optics stay, because the setting that brings the light back is on them."""
    _render_header({})
    where = ("the TA current, which must be above the threshold" if missing == "pump"
             else "the polarizer and the wave plates of the seed path")
    _render_warnings((f"No {missing} light reaches the cell, so there is no gain to "
                      f"calculate. Check {where}.", *result.warnings, *waiting))
    with st.tabs(["Optical table"])[0]:
        _render_table_tab(result, calibration, host, detection)


def render(host=None):
    """Entry point called by `streamlit_app.py`."""
    _set_browser_title("SABES — Specific Atomic Bloch Equation Solver")
    _inject_css()

    _seed_session_state()
    _render_sidebar(host)

    settings, detection = _current()
    calibration = _session_calibration()
    _seed_transmission_state(calibration)

    # ---- Tier A: optics ----
    result = bridge.run(settings, calibration, detection, solve=False,
                        seeded_gain_model=st.session_state[_key("seeded_gain_model")],
                        **_fwm_readout_settings())
    params = result.params
    get = _section_session().get
    waiting = [text for section in (amplifier, eom, etalons) if (text := section.route(get)[2])]
    missing = _missing_beam(params)
    if missing:
        _render_without_gain(missing, result, calibration, host, detection, waiting)
        return

    # ---- Tier B: the solve ----
    raw = _cached_solve(bridge.solve_key(params), fwm.FWMScheme().cache_version)
    if bridge.uses_whole_beam(params) and "seeded_gain_reference" in raw:
        with st.spinner("Calculating the gain of the whole beams…"):
            raw = dict(raw, seeded_whole_beam_gain=calculated_beam.operating_gain(
                result.chain, params, key=_key))
    result = replace(result, raw=raw,
                     observables=bridge.noise_observables(raw, params))
    readout = detection_model.readout(
        result.geometry, result.chain, result.gains, settings, detection,
        calibration)
    result = replace(result, readout=readout)

    # ---- Tier C: readout ----
    validation_level = _render_header(raw.get("claim_gate", {}))
    metrics = [
        {"label": "Noise level [dB]",
         "value": _noise_db_text(result.gain_referred_noise_db),
         "help": f"{result.noise_model}: modelled 10·log10(NF) at the selected "
                 "two-photon detuning. See Detection for assumptions."},
        {"label": "Gain G_s / G_c",
         "value": f"{result.gains[0]:.2f} / {result.gains[1]:.2f}",
         "help": result.readout_evidence["gain"]["basis"]},
        {"label": "Detector clearance",
         "value": f"{readout.clearance_db:.1f} dB",
         "help": "Shot noise above the amplifier noise at 1 MHz. This is detector "
                 "headroom only and does not validate the modeled dB diagnostic."},
    ]
    _render_metrics(metrics)

    _render_warnings((*result.warnings, *waiting))

    tabs = st.tabs(["Optical table", "Spectrum", "Derived parameters",
                    "Power budget", "Detection", "Calibration"])

    with tabs[0]:
        _render_table_tab(result, calibration, host, detection)

    with tabs[1]:
        st.caption("Gain and noise versus lab TPD. The analyser uses RF frequency.")
        observables = _cached_observables(
            raw, tuple(sorted(params.items(), key=lambda kv: kv[0])),
            (fwm.FWMScheme.cache_version, fwm.FWMScheme.readout_cache_version))
        figure = observables.get("figure")
        if figure is not None:
            if host is None:
                render_fig(figure, recolor=SPECTRUM_BEAMS)
            else:
                with PLOT_LOCK:
                    host.render_fig(figure, recolor=SPECTRUM_BEAMS)

    with tabs[2]:
        st.markdown(
            "Left column is what you set on the table; right column is what "
            "GABES receives. Every SABES number can be checked by driving GABES "
            "by hand with the right column."
        )
        st.markdown(_markdown_table(
            ("Setting", "Value", "GABES quantity", "Derived"),
            bridge.derived_table(result)))

    with tabs[3]:
        st.markdown(_budget_table(result.chain))
        st.markdown(_markdown_table(("Spectral purity", "Value"), [
            ("Residual carrier : seed",
             f"{params['eom_residual_carrier_to_wanted_ratio'] * 100:.3g} %"),
            *amplifier.gain_rows(result.chain),
            *eom.drive_rows(result.chain),
            *etalons.purity_rows(result.chain),
        ]))
        st.caption(
            "Residual pump-frequency power / wanted seed power after the etalon "
            "chain, using the quantized solver inputs. The residual carrier "
            "is not applied to the reduced atomic response; its effective RIN "
            "is handled separately in Detection.")
        st.markdown(
            "#### EOM mode → etalon transfer",
            help="Each etalon attenuates each EOM line by the listed power "
                 "transmission. The table reports √(T) because phase was not "
                 "measured. Modes below 10⁻⁸ of EOM power are omitted.")
        st.markdown(_etalon_transfer_table(result.chain))
        st.markdown(_markdown_table(*etalons.stage_table(
            result.chain, st.session_state[_key("et_material")])))
        # An empty container keeps its place, so that the groups below stay open when the
        # table appears.
        with st.container():
            broad = amplifier.broad_light_table(result.chain)
            if broad:
                st.markdown("#### Broad light of the TA")
                st.markdown(_markdown_table(*broad))
        amplifier.render_inputs(_section_session())
        eom.render_inputs(_section_session())
        etalons.render_inputs(_section_session(), settings, result.chain,
                              etalon_stage.calibrated_stage(calibration))

    with tabs[4]:
        geom = result.geometry
        eom_penalty = result.eom_rin_penalty_db
        eom_loaded_text = _noise_db_text(result.eom_rin_loaded_noise_db, digits=3)
        if eom_penalty is not None:
            eom_loaded_text += f" ({eom_penalty:+.3g} dB penalty)"
        elif result.eom_rin_loaded_noise_db is not None and result.gain_referred_noise_db is not None:
            eom_shift = (result.eom_rin_loaded_noise_db
                         - result.gain_referred_noise_db)
            eom_loaded_text += (
                f" ({eom_shift:+.3g} dB normalized shift; absolute EOM PSD "
                "is positive)")
        evidence = result.readout_evidence
        gain = evidence["gain"]
        noise = evidence["noise"]
        rows = [
            ("Atomic source status", validation_level),
            ("Noise model", result.noise_model),
            ("Noise evidence", noise["evidence_class"].replace("_", " ")),
            ("Noise status", noise["status"].replace("_", " ").lower()),
            ("Gain model", gain["reference_model"]),
            ("Gain basis", gain["basis"]),
            ("Gain evidence", gain["evidence_class"].replace("_", " ")),
            ("Gain calibration", (f"{gain['calibration_model']} · "
                                  f"{gain['calibration_point']['status']}"
                                  if gain["calibration_applied"] else "Off")),
            ("Calculated NF [dB]", _noise_db_text(result.gain_referred_noise_db)),
            ("NF (linear)", (f"{result.noise_factor:.6g}"
                             if result.noise_factor is not None else "unavailable")),
            ("Algebraic detection floor",
             f"{result.gain_referred_detection_floor_db:+.2f} dB"),
            ("Cell output end → D-mirror", f"{geom.exit_to_dmirror_m * 1e3:.1f} mm"),
            ("Gaussian propagation origin", geom.mode_origin),
            ("Twin radius at D-mirrors",
             f"{geom.twin_radius_at_dmirror_m * 1e6:.0f} µm"),
            ("Pump–twin separation",
             f"{geom.pump_separation_m * 1e3:.2f} mm"),
            ("Separation margin",
             f"{geom.separation_margin:.1f} twin radii"),
            ("Mean post-cell transmission",
             f"{geom.optics_transmission * 100:.2f} %"),
            ("Pump leakage input (assumed until measured)",
             f"{detection.pump_leakage_dbm:.0f} dBm"),
            ("Effective unwanted-mode RIN",
             f"{readout.eom_noise.rin_db_per_hz:.1f} dBc/Hz"),
            ("Unwanted-mode fractional RMS",
             f"{100.0 * readout.eom_noise.fractional_intensity_rms:.3g} % "
             f"over {readout.eom_noise.analysis_bandwidth_hz / 1e3:.0f} kHz"),
            ("Unwanted EOM power at detector",
             f"{readout.eom_noise.unwanted_detector_power_w * 1e9:.3g} nW"),
            ("Classical EOM RIN excess",
             f"{readout.eom_noise.classical_rin_excess_sql:.3g} × SQL"),
            ("Shot-noise-only diagnostic",
             _noise_db_text(result.eom_shot_noise_only_db)),
            ("RIN-loaded diagnostic",
             eom_loaded_text),
            ("Total power on the detector",
             f"{readout.total_power_w * 1e6:.1f} µW"),
            ("Margin above electronic noise",
             (_noise_db_text(readout.margin_above_electronic_db(
                 result.gain_referred_noise_db), digits=1)
              if result.gain_referred_noise_db is not None else "unavailable")),
        ]
        if noise["common_cell_loss_pct"] is not None:
            rows.append(("Assumed common in-cell loss",
                         f"{noise['common_cell_loss_pct']:g} %"))
        for arm in readout.arms:
            arm_geometry = next(item for item in geom.arms
                                if item.name == arm.name)
            rows += [
                (f"{arm.name}: post-cell transmission",
                 f"{arm_geometry.optics_transmission * 100:.2f} %"),
                (f"{arm.name}: power", f"{arm.power_w * 1e6:.1f} µW"),
                (f"{arm.name}: spot radius", f"{arm.spot_radius_m * 1e6:.0f} µm"),
                (f"{arm.name}: power density",
                 f"{arm.power_density_w_per_cm2:.2f} W/cm²"),
                (f"{arm.name}: residual pump",
                 f"{arm.residual_pump_w * 1e9:.2f} nW"),
            ]
        st.markdown(_markdown_table(("Quantity", "Value"), rows))
        balanced_detector.render(
            _section_session(),
            BalancedPhotodetector.from_calibration(calibration, detection, geom),
            [arm.power_w for arm in readout.arms], calibration,
            table=_markdown_table, draw=_render_trace)
        st.caption(
            f"{noise['scope']} "
            "NF = Var(N_probe−N_conjugate) / mean(N_probe+N_conjugate). "
            "The algebraic floor 10·log10(1−η) assumes ideal-vacuum completion; "
            "it is not a physical squeezing bound for the current atomic model. "
            "The RIN-loaded diagnostic adds unwanted-mode shot noise and the "
            "specified EOM RIN; it is not a physical squeezing prediction.")
        st.caption(
            "Bench detector: S3883 eyes on the PDB450A circuit, gain switch "
            f"{balanced_detector.GAINS[detection.bpd_gain_v_per_a]}. RF → Rigol DSA875; Monitor +/- → Keysight DSOX1204A. "
            "Termination is unknown. Virtual SA uses a 50 Ω conversion and "
            "a stock noise-floor assumption; absolute output volts are uncalibrated.")
        if detection.post_cell_transmission_override is not None:
            st.caption("Recorded aggregate efficiency is active: it replaces "
                       "individual post-cell optic losses. Disable it on the "
                       "balanced detector to explore per-optic transmission edits.")
        st.caption(
            "The shipped RIN is an assumption. Unwanted modes pass through the "
            "probe arm without atomic gain or a conjugate partner. Treat the "
            "result as calibrated only after measuring detector-plane mode "
            "powers and RIN.")

    with tabs[5]:
        _provenance_panel(calibration)


def _render_metrics(metrics):
    st.markdown(strip_html(metrics, (), (), preserve_text=True), unsafe_allow_html=True)


def _inject_css():
    st.markdown(f"<style>{asset_text('ui/sabes.css')}</style>", unsafe_allow_html=True)
