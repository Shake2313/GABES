"""Practical FWM models stay active across detuning and apparatus controls."""
from copy import deepcopy
import json

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from gabes.schemes import fwm
from gabes_ui.export import build_export_payload


@pytest.fixture(scope="module")
def experimental_case():
    scheme = fwm.FWMScheme()
    params = dict(scheme.defaults(), opd=-1.4, temp_c=113.0,
                  seeded_gain_model=fwm.SEEDED_GAIN_LUMPED,
                  pump_mw=300.0, probe_uw=3.0, cell_mm=12.5,
                  pump_waist_um=530.0, probe_waist_um=330.0,
                  seeded_angle_deg=0.32, transit_rate_khz=100.0,
                  resolution=fwm.FIDELITY_FAST, tpd=-124.317286437,
                  after_cell_eff_pct=94.5, qe_pct=92.0,
                  seed_classical_rin_scaled=0.0,
                  noise_model=fwm.NOISE_EXPERIMENTAL_JASPERSE,
                  experimental_gain_calibration=True, gain_calibration_model=fwm.MODEL_LAB)
    raw = scheme.compute(params)
    return scheme, params, raw


def test_practical_defaults_and_controls_only_change_readout():
    scheme = fwm.FWMScheme()
    specs = {spec.name: spec for spec in scheme.param_schema()}
    assert "noise_model" not in specs
    assert "noise_model" not in scheme.defaults()
    assert scheme.defaults()["experimental_gain_calibration"] is False
    for name in ("jasperse_loss_pct", "experimental_gain_calibration"):
        assert specs[name].recompute is False
        assert name not in scheme.recompute_keys()


def test_experimental_nf_fills_the_screenshot_gap_and_preserves_cached_model(experimental_case):
    scheme, params, raw = experimental_case
    original = deepcopy(raw)
    view = scheme.headless_observables(raw, params)
    assert view["noise_model"] == fwm.NOISE_EXPERIMENTAL_JASPERSE
    assert view["experimental_gain_calibration"]["applied"]
    assert "changed conditions" in view["metrics"][1]["delta"]
    profile = view["experimental_gain_calibration"]["profile"]
    assert profile["frozen_source_model"]["dipole_normalization"] == "uniform-manifold-rms"
    assert not profile["retired"]
    assert "23 points" in view["tables"][0]["markdown"]
    assert view["experimental_jasperse_readout"] is not None
    point = view["noise_operating_point"]
    assert np.isfinite(point["NF"]) and point["NF"] > 0.0
    assert point["NF_dB"] == pytest.approx(10*np.log10(point["NF"]), abs=1e-12)
    assert view["metrics"][0]["value"] == f"{point['NF_dB']:.2f} dB"
    assert "passive_l1_operating_point" not in view
    for key in ("G_s", "G_c", "T_canonical_small_signal", "gain_referred_noise_dB"):
        np.testing.assert_array_equal(raw[key], original[key])
    assert raw["claim_gate"] == original["claim_gate"]


def test_extrapolated_selected_points_keep_gain_and_noise_available(experimental_case):
    scheme, params, raw = experimental_case
    for delta in (-200.0, -40.0, 40.0, 200.0):
        view = scheme.headless_observables(raw, dict(params, tpd=delta))
        calibration = view["experimental_gain_calibration"]
        assert calibration["applied"]
        point = calibration["selected_point"]
        assert point["available"]
        assert np.isfinite(point["G_s"]) and point["G_s"] >= 0.0
        assert np.isfinite(point["G_c"]) and point["G_c"] >= 0.0
        assert np.isfinite(view["noise_operating_point"]["NF_dB"])


def test_operating_condition_changes_keep_correction_active_and_model_responsive(experimental_case):
    scheme, params, raw = experimental_case
    first = scheme.headless_observables(raw, params)
    changed_params = dict(params, pump_mw=330.0, temp_c=115.0, opd=-1.2)
    changed_raw = scheme.compute(changed_params)
    changed = scheme.headless_observables(changed_raw, changed_params)
    assert changed["experimental_gain_calibration"]["applied"]
    assert changed["experimental_gain_calibration"]["selected_point"]["available"]
    assert np.isfinite(changed["noise_operating_point"]["NF_dB"])
    assert not np.allclose(first["experimental_gain_calibration"]["G_s"],
                           changed["experimental_gain_calibration"]["G_s"])


@pytest.mark.parametrize("calibrated, zeeman", [(False, False), (True, False), (False, True)],
                         ids=["lumped", "calibrated", "zeeman24"])
def test_focused_plot_marker_headless_and_strict_export_agree(experimental_case, calibrated, zeeman):
    import matplotlib.pyplot as plt
    scheme, params, raw = experimental_case
    params = dict(params, experimental_gain_calibration=calibrated)
    if zeeman:
        params["seeded_gain_model"] = fwm.SEEDED_GAIN_ZEEMAN24
        raw = scheme.compute(params)
    rendered = scheme.observables(raw, params)
    headless = scheme.headless_observables(raw, params)
    try:
        assert rendered["metrics"] == headless["metrics"]
        lab_tpd = -params["tpd"]
        gain_axis = rendered["figure"].axes[0]
        assert gain_axis.collections[0].get_offsets()[0, 0] == lab_tpd
        for panel in rendered["figure"].axes:
            np.testing.assert_array_equal(panel.lines[1].get_xdata(), [lab_tpd, lab_tpd])
            assert np.all(np.diff(panel.lines[0].get_xdata()) > 0)
        labels = [line.get_label() for line in gain_axis.lines]
        conjugate_label = "Calibrated conjugate" if calibrated else "Conjugate"
        conjugate = gain_axis.lines[labels.index(conjugate_label)]
        assert conjugate_label in gain_axis.get_legend_handles_labels()[1]
        if zeeman:
            reference = raw["seeded_gain_reference"]
            coords, values = conjugate.get_data()
            lab_grid = -reference["internal_delta_mhz"][::-1]
            indices = np.searchsorted(coords, lab_grid)
            np.testing.assert_array_equal(coords[indices], lab_grid)
            np.testing.assert_array_equal(values[indices], reference["G_c"][::-1])
            assert np.interp(lab_tpd, coords, values) == pytest.approx(
                headless["gain_operating_point"]["G_c"])
            assert "Zeeman24" in headless["gain_reference_model"]
        elif calibrated:
            band, = gain_axis.patches
            bounds = band.get_path().transformed(band.get_patch_transform()).get_extents()
            np.testing.assert_allclose(bounds.intervalx, np.array([3022., 3044.]) - 3035.732439,
                                       rtol=0, atol=1e-12)
            curve = headless["experimental_jasperse_readout"]
            np.testing.assert_array_equal(conjugate.get_xdata(), -curve["internal_delta_mhz"][::-1])
            np.testing.assert_array_equal(conjugate.get_ydata(), curve["input_G_c"][::-1])
        else:
            np.testing.assert_array_equal(conjugate.get_ydata(), raw["G_c"][::-1])
        point = rendered["noise_operating_point"]
        axis = rendered["figure"].axes[1]
        assert float(axis.collections[0].get_offsets()[0, 1]) == pytest.approx(point["NF_dB"])
        assert axis.collections[0].get_offsets()[0, 0] == lab_tpd
        assert np.interp(lab_tpd, *axis.lines[0].get_data()) == pytest.approx(point["NF_dB"])
        payload = build_export_payload(
            scheme=scheme, raw=raw, params=params, view=rendered,
            plot_payloads=[], comparison_payload=None,
            cache_version=scheme.cache_version, readout_cache_version="experiment-test")
        decoded = json.loads(json.dumps(payload, allow_nan=False))
        assert decoded["view"]["experimental_gain_calibration"]["applied"] is calibrated
        assert decoded["view"]["gain_reference_model"] == headless["gain_reference_model"]
        assert decoded["view"]["gain_peak"] == headless["gain_peak"]
        assert decoded["view"]["experimental_jasperse_readout"] is not None
        assert decoded["view"]["noise_operating_point"]["NF"] == pytest.approx(point["NF"])
        ledger = decoded["view"]["seeded_normalization_audit"]
        assert ledger["medium"]["external_manifold_population_factor"] == 1.0
        eta = rendered["experimental_jasperse_readout"]["eta_after_cell_QE"]
        assert ledger["reported_detection"]["effective_arm_efficiencies"] == [eta, eta]
        assert ledger["phenomenological_parameters"]["ell_s"]["uncertainty_interval"] is None
    finally:
        plt.close(rendered["figure"])


def test_detection_and_classical_noise_change_nf_without_refitting_gain(experimental_case):
    scheme, params, raw = experimental_case
    first = scheme.headless_observables(raw, params)
    changed = scheme.headless_observables(raw, dict(
        params, seed_classical_rin_scaled=20.0, qe_pct=60.0, after_cell_eff_pct=80.0))
    for key in ("G_s", "G_c"):
        np.testing.assert_array_equal(first["experimental_gain_calibration"][key],
                                      changed["experimental_gain_calibration"][key])
    assert first["noise_operating_point"]["NF"] != changed["noise_operating_point"]["NF"]
    zero = scheme.headless_observables(raw, dict(params, qe_pct=0.0))
    assert np.all(np.isnan(zero["experimental_jasperse_readout"]["NF"]))
    assert not zero["noise_operating_point"]["available"]


def test_extreme_effective_gain_mismatch_is_visible_in_selected_readout(experimental_case):
    scheme, params, raw = experimental_case
    extreme = dict(raw, G_s=np.full_like(raw["G_s"], 14.6092),
                   G_c=np.full_like(raw["G_c"], .0143289))
    view = scheme.headless_observables(extreme, dict(params, experimental_gain_calibration=False))
    point = view["noise_operating_point"]
    assert point["available"] and point["inference_approximate"]
    assert point["fit_relative_residual"] > .01
    assert "approximate gain match" in view["metrics"][0]["delta"]
    assert "Assumed Jasperse common loss" in view["tables"][0]["markdown"]
    assert "cannot reproduce this pair exactly" in view["tables"][0]["markdown"]


def test_live_cursor_uses_calibrated_gain_and_committed_nf(experimental_case):
    import matplotlib.pyplot as plt
    from gabes_ui.liveplot import preview_data
    scheme, params, raw = experimental_case
    view = scheme.observables(raw, params)
    try:
        figure = view["figure"]
        data, moving = preview_data(figure, "fwm", canonical_noise=True)
        lab_tpd = -params["tpd"]
        assert data["original"]["tpd"] == pytest.approx(lab_tpd)
        gain_point = view["experimental_gain_calibration"]["selected_point"]
        gain_curve = data["curves"][0]
        assert np.interp(lab_tpd, gain_curve["x"], gain_curve["y"]) == pytest.approx(gain_point["G_s"])
        assert float(figure.axes[0].collections[0].get_offsets()[0, 1]) == pytest.approx(gain_point["G_s"])
        for axis in figure.axes:
            assert axis.lines[1] in moving
            assert axis.collections[0] in moving
        assert data["linear_noise"]
        assert data["curves"][1]["x"] == list(figure.axes[1].lines[0].get_xdata())
    finally:
        plt.close(view["figure"])


@pytest.mark.parametrize("selection", [fwm.MODEL_LAB, fwm.MODEL_LAB_REFIT])
def test_full_view_routes_both_practical_models_and_branch_coordinates(experimental_case, selection):
    import matplotlib.pyplot as plt
    from gabes.fwm_gain_calibration import calibrate_spectrum
    from gabes.fwm_experiment_noise import experimental_jasperse_readout
    scheme, params, raw = experimental_case
    params = dict(params, gain_calibration_model=selection)
    plus = dict(raw, branch=1, probe_axis_GHz=(raw["probe_axis_GHz"]
                +raw["raman_center_plus_GHz"]-raw["raman_center_minus_GHz"]))
    full = {"D_GHz": params["opd"], "minus": raw, "plus": plus}
    figure = scheme.extra_views()[0].render(full, params)
    try:
        assert set(figure._gabes_experimental_gain_calibration) == {"minus", "plus"}
        assert set(figure._gabes_experimental_jasperse_readout) == {"minus", "plus"}
        for index, branch in enumerate(("minus", "plus")):
            spec = full[branch]
            gains = calibrate_spectrum(spec, enabled=True, model=selection)
            noise = experimental_jasperse_readout(spec, params, gains=gains)
            assert figure._gabes_experimental_gain_calibration[branch]["applied"]
            np.testing.assert_array_equal(figure.axes[0].lines[index].get_xdata(), spec["probe_axis_GHz"])
            np.testing.assert_allclose(figure.axes[0].lines[index].get_ydata(), gains["G_s"])
            np.testing.assert_allclose(figure.axes[1].lines[index].get_ydata(), noise["NF_dB"], equal_nan=True)
    finally:
        plt.close(figure)


def test_phase_switch_uses_same_selected_gains_and_covariance():
    scheme = fwm.FWMScheme()
    gold = next(p.values for p in scheme.presets() if p.name == "Sim Gold Reference")
    params = dict(gold, pump_mw=100., temp_c=100., pump_waist_um=950., tpd=7.)
    raw = scheme.compute(params)
    intensity = fwm.seeded_operating_readout(raw, params)
    phase = scheme.headless_observables(raw, dict(params, squeezing_view=fwm.SQUEEZING_QUADRATURE_PHASE))
    assert phase["gain_operating_point"] == intensity["gain_operating_point"]
    assert phase["noise_operating_point"] == intensity["noise_operating_point"]
    from gabes.fwm_quadrature import experimental_quadrature_phase_scan
    selected = intensity["noise_operating_point"]
    frequency = fwm.seeded_option_a_wavenumbers(params["opd"], intensity["atomic_operating_point"]["probe_GHz"])
    from gabes import constants
    source = dict(G_s=selected["input_G_s"], G_c=selected["input_G_c"],
                  omega_probe_rad_s=constants.C_LIGHT*frequency[1],
                  omega_conjugate_rad_s=constants.C_LIGHT*frequency[2])
    point = fwm.experimental_jasperse_readout(source, params)
    expected = experimental_quadrature_phase_scan(point, [params["tpd"]], params["tpd"])
    np.testing.assert_allclose(phase["quadrature_phase_scan"]["covariance"], expected["covariance"])


def test_failed_off_grid_floquet_audit_reaches_selected_readout(monkeypatch):
    from gabes.schemes.fwm import readout
    scheme = fwm.FWMScheme()
    params = dict(scheme.defaults(), tpd=7.125, experimental_gain_calibration=False)
    raw = scheme.compute(params)
    original = readout._focused_readout_reference

    def failed_source(*args, **kwargs):
        result = original(*args, **kwargs)
        return dict(result, floquet_convergence=dict(result["floquet_convergence"], status="UNCONVERGED"))

    monkeypatch.setattr(readout, "_focused_readout_reference", failed_source)
    selected = fwm.seeded_operating_readout(raw, params)
    assert selected["readout_certification_scope"] == "FLOQUET_UNCONVERGED"
    assert selected["readout_source_provenance"]["selected_readout"]["floquet_status"] == "UNCONVERGED"


def test_off_grid_operating_table_uses_the_selected_jasperse_fit():
    scheme = fwm.FWMScheme()
    params = dict(scheme.defaults(), tpd=85.5, seeded_gain_model=fwm.SEEDED_GAIN_ZEEMAN24)
    raw = scheme.compute(params)
    view = scheme.headless_observables(raw, params)
    assert view["readout_coordinate_status"] == "DENSE_POLE_READOUT_COORDINATES"
    assert "Zeeman24" in view["gain_operating_point"]["model"]
    coordinate = raw["raman_center_minus_GHz"] + 1e-3 * params["tpd"]
    modes = {key: np.interp(coordinate, raw["probe_axis_GHz"], raw[key])
             for key in ("omega_probe_rad_s", "omega_conjugate_rad_s")}
    # User decision 2026-12-11: Zeeman24 selection feeds its own gains to the noise.
    selected = view["gain_operating_point"]
    direct = fwm.experimental_jasperse_readout(dict(modes, G_s=selected["G_s"], G_c=selected["G_c"]), params)
    noise = view["noise_operating_point"]
    for key in ("effective_squeeze", "probe_transmission", "conjugate_transmission",
                "fit_relative_residual"):
        assert noise[key] == pytest.approx(direct[key], rel=1e-11, abs=1e-14)
    table = view["tables"][0]["markdown"]
    assert f"| Effective squeeze parameter | {direct['effective_squeeze']:.6g} |" in table
    assert (f"| Effective probe / conjugate transmission | {direct['probe_transmission']:.6g} / "
            f"{direct['conjugate_transmission']:.6g} |") in table
    assert f"| Effective gain fit relative residual | {direct['fit_relative_residual']:.3g} |" in table


def test_focused_exact_readout_uses_solved_native_jasperse_gains():
    scheme = fwm.FWMScheme()
    gold = next(p.values for p in scheme.presets() if p.name == "Sim Gold Reference")
    params = dict(gold, tpd=393.25, noise_model=fwm.NOISE_PASSIVE_L1)
    raw = scheme.compute(params)
    exact = fwm.seeded_operating_readout(raw, params)
    assert exact["readout_certification_scope"] == "FOCUSED_EXACT_MAXWELL_TESTED_CASES"
    assert exact["readout_coordinate_status"] in {
        "NATIVE_SOURCE_GRID", "DENSE_POLE_READOUT_COORDINATES"}
    assert exact["noise_operating_point"]["available"]
    assert raw["response_estimator"]["solved_probe_points"] == len(raw["probe_axis_GHz"])
    ultra = scheme.compute(dict(params, resolution=fwm.FIDELITY_ULTRA))
    expected = fwm.seeded_operating_readout(ultra, params)
    assert expected["readout_certification_scope"] == exact["readout_certification_scope"]
    for key in ("G_s", "G_c"):
        assert exact["gain_operating_point"][key] == pytest.approx(expected["gain_operating_point"][key])
    for key in ("G_s", "G_c"):
        np.testing.assert_array_equal(exact["gain_curve"][key], expected["gain_curve"][key])
    np.testing.assert_array_equal(exact["jasperse_readout"]["NF_dB"],
                                  expected["jasperse_readout"]["NF_dB"])
    phase = fwm.seeded_operating_readout(raw, dict(
        params, exact_readout_coordinates=True, squeezing_view=fwm.SQUEEZING_QUADRATURE_PHASE))
    assert phase["readout_certification_scope"] == exact["readout_certification_scope"]


@pytest.mark.parametrize("selection", [fwm.MODEL_LAB, fwm.MODEL_LAB_REFIT])
def test_focused_lab_warp_uses_exact_gains_and_separate_curve_cache(selection):
    from gabes import fwm_experiment_gain as lab

    scheme = fwm.FWMScheme()
    params = next(p.values for p in scheme.presets() if p.name == "2026-10-13 experiment")
    params = dict(params, gain_calibration_model=selection, tpd=7.123,
                  line_strength=0.74, transit_rate_khz=100.0)  # lab fit controls
    model_id = lab.CURRENT_MODEL_ID
    raw = scheme.compute(params)
    original = {key: raw[key].copy() for key in ("G_s", "G_c", "T_canonical_small_signal")}
    fwm._focused_readout_reference.cache_clear()
    exact = fwm.seeded_operating_readout(raw, params)
    prior = fwm.seeded_operating_readout(dict(raw, focused_readout_reference=False), params)
    tpd = params["tpd"]
    coordinates = lab.source_detunings(tpd, model_id=model_id)
    probe = raw["raman_center_minus_GHz"]
    context = dict(raw["stark_recompute_context"], response_method=fwm.RESPONSE_POLE)
    dense = fwm.compute_spectrum(**context, extra_probe_points_GHz=(
        probe + float(coordinates["probe"]) * 1e-3,
        probe + float(coordinates["conjugate"]) * 1e-3,
    ))
    expected = lab.evaluate(dense, tpd, model_id=model_id)
    for key in ("G_s", "G_c"):
        assert exact["gain_operating_point"][key] == pytest.approx(expected[key], rel=2e-12)
    assert exact["gain_operating_point"]["G_c"] != pytest.approx(prior["gain_operating_point"]["G_c"])
    assert exact["experimental_gain_calibration"]["profile"]["model_id"] == model_id
    assert exact["experimental_gain_calibration"]["exact_nominal_node_deviation"]["point_count"] == 23
    assert exact["readout_coordinate_status"] == "DENSE_POLE_READOUT_COORDINATES"
    audit = exact["readout_source_provenance"]
    assert audit["mapped_curve_and_training"]["requested_probe_points"] > 400
    assert 0 < audit["selected_readout"]["requested_probe_points"] <= 3
    assert audit["selected_readout"]["adjacent_orders"] == (3, 2)
    for source in audit.values():
        assert source["interpolation"] == "none"
        assert source["pole_guard_max_relative"] <= fwm.POLE_GUARD_RTOL
    misses = fwm._focused_readout_reference.cache_info().misses
    changed = fwm.seeded_operating_readout(raw, dict(params, qe_pct=60.0))
    assert fwm._focused_readout_reference.cache_info().misses == misses
    assert changed["noise_operating_point"]["NF"] != exact["noise_operating_point"]["NF"]
    np.testing.assert_array_equal(changed["gain_curve"]["G_c"], exact["gain_curve"]["G_c"])
    fwm.seeded_operating_readout(raw, dict(params, tpd=10.284))
    assert fwm._focused_readout_reference.cache_info().misses == misses + 1
    for key, values in original.items():
        np.testing.assert_array_equal(raw[key], values)


# ---------------------------------------------------------------------------
# DAG A00: pin today's selected-point and selection contracts.
# Default preset, recorded at 7e6afb6.  The default knob is +8 MHz; +50 MHz
# lies between the native rows at +49.5 and +52.25 MHz.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def default_case():
    scheme = fwm.FWMScheme()
    params = dict(scheme.defaults(), seeded_gain_model=fwm.SEEDED_GAIN_LUMPED)
    return scheme, params, scheme.compute(params)


def _direct_point_noise(raw, params, gain_point):
    """Jasperse readout on the selected gains, with carriers at that detuning."""
    probe = raw["raman_center_minus_GHz"] + params["tpd"] * 1e-3
    carriers = {key: np.interp(probe, raw["probe_axis_GHz"], raw[key])
                for key in ("omega_probe_rad_s", "omega_conjugate_rad_s")}
    return fwm.experimental_jasperse_readout(
        dict(carriers, G_s=gain_point["G_s"], G_c=gain_point["G_c"]), params)


def test_off_grid_plus_50_mhz_direct_value_and_cached_grid_value_differ(default_case):
    scheme, params, raw = default_case
    params = dict(params, tpd=50.0)
    axis = (raw["probe_axis_GHz"] - raw["raman_center_minus_GHz"]) * 1e3
    assert 50.0 not in axis
    exact = fwm.seeded_operating_readout(raw, params)
    assert exact["readout_coordinate_status"] == "DENSE_POLE_READOUT_COORDINATES"
    gain = exact["gain_operating_point"]
    assert gain["G_s"] == pytest.approx(.06584704753163258, rel=1e-8)
    assert gain["G_c"] == pytest.approx(.0697724693505189, rel=1e-8)
    noise = exact["noise_operating_point"]
    assert noise["available"]
    assert noise["NF_dB"] == pytest.approx(-1.4628300349097567, abs=1e-8)
    assert exact["jasperse_readout"]["eta_after_cell_QE"] == pytest.approx(.945 * .92)
    direct = _direct_point_noise(raw, params, gain)
    assert noise["NF"] == pytest.approx(float(direct["NF"][()]), rel=1e-10)

    # Without the focused source the readout interpolates the native grid:
    # gains through operating_point, NF linearly in the linear NF column.
    grid = fwm.seeded_operating_readout(dict(raw, focused_readout_reference=False), params)
    assert grid["readout_coordinate_status"] == "CACHED_GRID_INTERPOLATION"
    for key in ("G_s", "G_c"):
        assert grid["gain_operating_point"][key] == pytest.approx(np.interp(50.0, axis, raw[key]))
    assert grid["gain_operating_point"]["G_s"] == pytest.approx(.10556650382861056, rel=1e-8)
    assert grid["gain_operating_point"]["G_c"] == pytest.approx(.09893724737358389, rel=1e-8)
    column = grid["jasperse_readout"]["NF"]
    assert grid["noise_operating_point"]["NF"] == pytest.approx(np.interp(50.0, axis, column))
    assert grid["noise_operating_point"]["NF_dB"] == pytest.approx(-1.5628700924175418, abs=1e-8)
    assert abs(grid["noise_operating_point"]["NF_dB"] - noise["NF_dB"]) > .09


def test_native_row_next_to_plus_50_mhz_uses_the_source_grid(default_case):
    scheme, params, raw = default_case
    params = dict(params, tpd=49.5)
    selected = fwm.seeded_operating_readout(raw, params)
    assert selected["readout_coordinate_status"] == "NATIVE_SOURCE_GRID"
    index = int(np.argmin(np.abs(
        (raw["probe_axis_GHz"] - raw["raman_center_minus_GHz"]) * 1e3 - 49.5)))
    for key in ("G_s", "G_c"):
        assert selected["gain_operating_point"][key] == pytest.approx(raw[key][index], rel=1e-12)
    assert selected["gain_operating_point"]["G_s"] == pytest.approx(.10243394567222718, rel=1e-8)
    assert selected["gain_operating_point"]["G_c"] == pytest.approx(.07381017250941664, rel=1e-8)
    assert selected["noise_operating_point"]["NF_dB"] == pytest.approx(
        -1.6251422634124901, abs=1e-8)


# Calibrated selected gains and NF at the default +8 MHz for each of the five
# gain calibrations, recorded at 7e6afb6.  Columns: model, G_s, G_c, NF dB.
_CALIBRATED_DEFAULT_POINTS = [
    (fwm.MODEL_LAB_CURRENT, .00831109083266598, .004495717017008896, -.4436778003598556),
    ("Multi-paper literature (experimental)",
     1.0344848606011328, .09485831253506569, -.684984694183405),
    ("Multi-paper χ propagation (experimental)",
     1.1774858271393585, .2210465616745556, -1.394824730282328),
    ("Multi-paper pump/Stark + χ (experimental)",
     .9003269398122561, .019125659493042044, -.15938097162344556),
    # Frozen Zeeman calibration evaluated on Steck rev. 2.3.4 constants (not refit);
    # pre-G1b values were (18.170052834403304, 17.434777027178338, -8.205128654937479).
    ("Multi-paper Zeeman pump + χ (experimental)",
     18.162757540945684, 17.427467185351123, -8.204890514761125),
]


def test_five_calibration_table_covers_every_selectable_model():
    from gabes.fwm_gain_calibration import MODELS
    assert tuple(row[0] for row in _CALIBRATED_DEFAULT_POINTS) == MODELS


@pytest.mark.parametrize("model,gs,gc,db", _CALIBRATED_DEFAULT_POINTS,
                         ids=["lab", "literature", "chi", "stark", "zeeman"])
def test_each_calibration_feeds_its_own_selected_gains_to_the_noise(default_case, model, gs, gc, db):
    scheme, params, raw = default_case
    params = dict(params, experimental_gain_calibration=True, gain_calibration_model=model)
    selected = fwm.seeded_operating_readout(raw, params)
    assert selected["experimental_gain_calibration"]["applied"]
    gain, atomic = selected["gain_operating_point"], selected["atomic_operating_point"]
    assert gain["G_s"] == pytest.approx(gs, rel=1e-7)
    assert gain["G_c"] == pytest.approx(gc, rel=1e-7)
    # The calibrated pair, not the atomic pair, reaches the noise point.
    assert (gain["G_s"], gain["G_c"]) != pytest.approx((atomic["G_s"], atomic["G_c"]))
    noise = selected["noise_operating_point"]
    assert noise["available"]
    assert noise["input_G_s"] == pytest.approx(gain["G_s"], rel=1e-12)
    assert noise["input_G_c"] == pytest.approx(gain["G_c"], rel=1e-12)
    assert noise["NF_dB"] == pytest.approx(db, abs=1e-7)
    direct = _direct_point_noise(raw, params, gain)
    assert noise["NF"] == pytest.approx(float(direct["NF"][()]), rel=1e-10)


# A01: every NF value carries one descriptor of its source and status.

from gabes.fwm_experiment_noise import MODEL_ID as NOISE_MODEL_ID

def _strict(value):
    return json.loads(json.dumps(value, allow_nan=False))


@pytest.mark.parametrize("calibrated, zeeman, source", [
    (False, False, "uncalibrated_lumped"),
    (True, False, "calibrated:" + fwm.MODEL_LAB_CURRENT),
    (False, True, "uncalibrated_zeeman24"),
], ids=["lumped", "calibrated", "zeeman24"])
def test_point_and_curve_carry_matching_noise_source(default_case, calibrated, zeeman, source):
    scheme, params, raw = default_case
    params = dict(params, experimental_gain_calibration=calibrated)
    if zeeman:
        params["seeded_gain_model"] = fwm.SEEDED_GAIN_ZEEMAN24
        raw = scheme.compute(params)
    selected = fwm.seeded_operating_readout(raw, params)
    point, curve = selected["noise_operating_point"], selected["jasperse_readout"]
    point_source, curve_source = point["noise_source"], curve["noise_source"]
    assert point_source["kind"] == "selected_point" and curve_source["kind"] == "scan_curve"
    for descriptor in (point_source, curve_source):
        assert descriptor == _strict(descriptor)
        assert descriptor["gain_source"] == source
        assert descriptor["model_id"] == NOISE_MODEL_ID
        assert descriptor["gain_plane"]["basis"] == selected["gain_operating_point"]["gain_basis"]
        assert descriptor["coordinates"]["atomic_source"] == selected["readout_coordinate_status"]
        assert descriptor["detection_plane"]["arm_efficiencies"] == [
            pytest.approx(curve["eta_after_cell_QE"])] * 2
    assert point_source["available"] and point["unavailable_reason"] is None
    assert sum(curve_source["row_status_counts"].values()) == np.size(curve["NF"])
    if calibrated:
        assert point_source["gain_plane"]["reference_plane"]
        assert point_source["calibration"]["context_changed"] is selected[
            "experimental_gain_calibration"]["context_changed"]
    else:
        assert point_source["gain_plane"]["reference_plane"] is None
        assert "calibration" not in point_source


def test_noise_coordinates_name_direct_row_versus_interpolation(default_case):
    scheme, params, raw = default_case
    exact = fwm.seeded_operating_readout(raw, dict(params, tpd=50.0))
    assert exact["noise_operating_point"]["noise_coordinates"] == "DIRECT_SELECTED_ROW"
    native = fwm.seeded_operating_readout(raw, dict(params, tpd=49.5))
    assert native["noise_operating_point"]["noise_coordinates"] in (
        "AXIS_ROW", "DIRECT_SELECTED_ROW")
    grid = fwm.seeded_operating_readout(
        dict(raw, focused_readout_reference=False), dict(params, tpd=50.0))
    assert grid["noise_operating_point"]["noise_coordinates"] == "LINEAR_NF_INTERPOLATION"
    # The descriptor is metadata: the three NF values are the A00 pins.
    assert exact["noise_operating_point"]["NF_dB"] == pytest.approx(-1.4628300349097567, abs=1e-8)
    assert grid["noise_operating_point"]["NF_dB"] == pytest.approx(-1.5628700924175418, abs=1e-8)


@pytest.fixture(scope="module")
def zeeman_case(default_case):
    scheme, params, _ = default_case
    params = dict(params, seeded_gain_model=fwm.SEEDED_GAIN_ZEEMAN24)
    return scheme, params, scheme.compute(params)


def test_withheld_zeeman_row_is_unavailable_without_placeholder_values(zeeman_case):
    scheme, params, raw = zeeman_case
    reference = dict(raw["seeded_gain_reference"])
    finite = np.flatnonzero(np.isfinite(reference["G_s"]) & np.isfinite(reference["G_c"]))
    index = int(finite[finite.size // 2])
    tpd = float(reference["internal_delta_mhz"][index])
    for key in ("G_s", "G_c"):
        reference[key] = reference[key].copy()
        reference[key][index] = np.nan
    withheld = dict(raw, seeded_gain_reference=reference)
    selected = fwm.seeded_operating_readout(withheld, dict(params, tpd=tpd))
    point = selected["noise_operating_point"]
    assert not point["available"]
    assert point["unavailable_reason"] == "WITHHELD_GAIN_INPUT"
    assert point["noise_source"]["reason"] == "WITHHELD_GAIN_INPUT"
    for key in ("effective_squeeze", "probe_transmission", "conjugate_transmission", "G_s", "G_c"):
        assert np.isnan(point[key]), key
    curve = selected["jasperse_readout"]
    assert curve["status"][index] == "WITHHELD_GAIN_INPUT"
    assert np.isnan(curve["effective_squeeze"][index])
    assert curve["noise_source"]["row_status_counts"]["WITHHELD_GAIN_INPUT"] >= 1
    phase = scheme.headless_observables(
        withheld, dict(params, tpd=tpd, squeezing_view=fwm.SQUEEZING_QUADRATURE_PHASE))
    assert not phase["quadrature_phase_scan"]["available"]
    assert phase["quadrature_phase_scan"]["status"] == "INVALID_EFFECTIVE_QUADRATURE_INPUT"


def test_selected_point_outside_zeeman_axis_reports_the_axis(zeeman_case):
    scheme, params, raw = zeeman_case
    axis = raw["seeded_gain_reference"]["internal_delta_mhz"]
    selected = fwm.seeded_operating_readout(raw, dict(params, tpd=float(axis[-1]) + 10.0))
    point = selected["noise_operating_point"]
    assert not point["available"]
    assert point["unavailable_reason"] == "OUTSIDE_GAIN_AXIS"
    assert point["noise_source"]["coordinates"]["noise"] == "OUTSIDE_GAIN_AXIS"


def test_strict_export_keeps_both_noise_sources(default_case):
    scheme, params, raw = default_case
    view = scheme.headless_observables(raw, params)
    payload = build_export_payload(
        scheme=scheme, raw=raw, params=params, view=view, plot_payloads=[],
        comparison_payload=None, cache_version=scheme.cache_version,
        readout_cache_version="noise-source-test")
    decoded = _strict(payload)["view"]
    assert decoded["noise_operating_point"]["noise_source"] == view[
        "noise_operating_point"]["noise_source"]
    assert decoded["experimental_jasperse_readout"]["noise_source"]["kind"] == "scan_curve"
    assert decoded["noise_source"] == decoded["noise_operating_point"]["noise_source"]


# A02: the table states what the effective inverse means; numbers unchanged.

def _markdown(view):
    return "\n".join(table["markdown"] for table in view["tables"])


def test_table_shows_noise_source_and_net_transmission_status(default_case):
    scheme, params, raw = default_case
    view = scheme.headless_observables(raw, params)
    text = _markdown(view)
    point = view["noise_operating_point"]
    assert "| NF availability | available |" in text
    assert f"| NF model ID | {NOISE_MODEL_ID} |" in text
    assert "| NF gain source | uncalibrated_lumped |" in text
    assert "| Effective inverse meaning |" in text
    eta = view["experimental_jasperse_readout"]["eta_after_cell_QE"]
    assert f"{eta:.6g} / {eta:.6g} per arm, once" in text
    for arm in ("probe", "conjugate"):
        assert f"| Pumped-cell {arm} net transmission status |" in text
    assert view["metrics"][0]["value"] == f"{point['NF_dB']:.2f} dB"
    assert "unavailable" not in view["metrics"][0]["delta"]


def test_unavailable_point_is_labelled_in_metric_and_table(zeeman_case):
    scheme, params, raw = zeeman_case
    axis = raw["seeded_gain_reference"]["internal_delta_mhz"]
    view = scheme.headless_observables(raw, dict(params, tpd=float(axis[-1]) + 10.0))
    assert view["metrics"][0]["value"] == "unavailable"
    assert "unavailable: The selected detuning lies outside the gain axis." in view[
        "metrics"][0]["delta"]
    assert "| NF availability | OUTSIDE_GAIN_AXIS:" in _markdown(view)
