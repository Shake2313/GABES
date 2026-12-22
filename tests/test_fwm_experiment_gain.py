"""Experimental model calibration continues outside support and tracks controls."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.interpolate import PchipInterpolator

from gabes import fwm_experiment_gain as practical
from gabes import fwm_measured_gain as measured


RECORD = Path(__file__).resolve().parent/"fixtures/fwm_experiment_20261022/gain_profile.json"


@pytest.fixture(scope="module")
def nominal_raw():
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    context = measured.nominal_context()
    return {
        "probe_axis_GHz": np.array(record["reference_model_internal_delta_mhz"])*1e-3,
        "raman_center_minus_GHz": 0.0,
        "G_s": np.array(record["reference_model_G_s"]),
        "G_c": np.array(record["reference_model_G_c"]),
        "D_GHz": context["D_GHz"], "temperature_K": context["T"],
        "input_pump_power_W": context["P_pump"], "input_seed_power_W": context["P_probe"],
        "w_pump_m": context["w_pump"], "w_probe_m": context["w_probe"],
        "cell_length_m": context["L"], "pump_probe_angle_deg": context["pump_probe_angle_deg"],
        "branch": -1,
    }


def test_nominal_model_calibration_recovers_raw_measurements_and_moves_peaks(nominal_raw):
    observed = measured.observations()
    nodes = measured.internal_delta_mhz_from_eom(observed["eom_MHz"])
    result = practical.evaluate(nominal_raw, nodes, model_id=practical.LEGACY_MODEL_ID)
    for arm, key in (("probe", "G_s"), ("conjugate", "G_c")):
        np.testing.assert_allclose(result[key], observed[arm+"_ratio"], rtol=2e-13, atol=1e-13)
    dense = np.linspace(-12., 18., 3001)
    corrected = practical.evaluate(nominal_raw, dense, model_id=practical.LEGACY_MODEL_ID)
    assert np.argmax(nominal_raw["G_s"]) == np.argmax(nominal_raw["G_c"])
    for key in ("G_s", "G_c"):
        peak = dense[np.argmax(corrected[key])]
        assert 1.7 <= peak <= 3.1
    assert not result["context_changed"]
    assert result["source_model"] is None
    assert result["source_model_differences"] is None


def test_affine_fit_and_frozen_coefficients_have_reproducible_source_metadata():
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    profile = practical.profile(model_id=practical.LEGACY_MODEL_ID)
    assert profile["retired"]
    assert profile["measurement_date"] == "2026-10-13"
    assert profile["source_workbook_sha256"] == measured.SOURCE_WORKBOOK_SHA256
    assert not profile["independent_validation"]
    assert not profile["noise_covariance_calibrated"]
    assert profile["calibration_record_commit"].startswith("4fbf04b")
    assert profile["frozen_source_model"]["scan_points"] == len(record["reference_model_G_s"])
    assert profile["frozen_source_model"]["velocity_measure"] == "truncated"
    assert profile["frozen_source_model"]["velocity_cutoff_sigma"] == 4.0
    assert profile["frozen_source_model"]["linewidth_hz"] == 5.746e6
    for arm in ("probe", "conjugate"):
        fitted = profile["arms"][arm]
        assert fitted["gain_scale"] > 0
        assert fitted["frequency_scale"] > 0
        for key, value in fitted.items():
            np.testing.assert_allclose(value, record["arms"][arm][key], rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("model_id", [practical.LEGACY_MODEL_ID, practical.REFIT_MODEL_ID, practical.CURRENT_MODEL_ID])
def test_wide_frequency_continuation_uses_current_model_not_a_clamped_gain(nominal_raw, model_id):
    delta = np.array([-1e6, -550., -100., -25., 25., 100., 550., 1e6])
    first = practical.evaluate(nominal_raw, delta, model_id=model_id)
    assert first["applied"]
    assert not np.any(first["within_measured_support"])
    for arm, key in (("probe", "G_s"), ("conjugate", "G_c")):
        fit = first["profile"]["arms"][arm]
        sizes = np.exp(fit["log_total_coefficient_at_nodes"])
        unscaled, _ = practical._sample_model(practical._axis(nominal_raw), nominal_raw[key],
                                              first["source_delta_mhz"][arm], arm=arm)
        boundary = np.where(delta < 0, sizes[0], sizes[-1])
        np.testing.assert_allclose(first[key], unscaled*boundary, atol=1e-14, rtol=1e-13)
    assert np.all(first["point_status"] == "EXTRAPOLATED_FREQUENCY")
    for key in ("G_s", "G_c"):
        assert np.all(np.isfinite(first[key]))
        assert np.all(first[key] >= 0)
        assert np.ptp(first[key]) > .01
    changed = deepcopy(nominal_raw)
    changed["G_s"] *= 1.4
    changed["G_c"] *= .6
    changed["input_pump_power_W"] *= 1.1
    changed["temperature_K"] += 5
    second = practical.evaluate(changed, [-100., -25., 25., 100.], model_id=model_id)
    original = practical.evaluate(nominal_raw, [-100., -25., 25., 100.], model_id=model_id)
    np.testing.assert_allclose(second["G_s"], 1.4*original["G_s"], rtol=1e-13)
    np.testing.assert_allclose(second["G_c"], .6*original["G_c"], rtol=1e-13)
    assert second["applied"] and second["context_changed"]
    assert "input_pump_power_W" in second["changed_context_inputs"]
    assert "temperature_K" in second["changed_context_inputs"]


@pytest.mark.parametrize("context_key,value", [
    ("D_GHz", -1.4), ("temperature_K", 395.), ("input_pump_power_W", .6),
    ("input_seed_power_W", 8e-6), ("w_pump_m", 700e-6), ("w_probe_m", 450e-6),
    ("cell_length_m", .02), ("pump_probe_angle_deg", .5), ("branch", 1),
])
def test_operating_conditions_never_disable_requested_correction(nominal_raw, context_key, value):
    changed = dict(nominal_raw, **{context_key: value})
    result = practical.calibrate_spectrum(changed, enabled=True, selected_delta_mhz=150.)
    assert result["applied"] and result["context_changed"]
    point = result["selected_point"]
    assert point["available"] and point["applied"]
    assert point["G_s"] >= 0 and point["G_c"] >= 0
    assert "EXTRAPOLATED_FREQUENCY" in point["status"]
    assert "CHANGED_OPERATING_CONDITIONS" in point["status"]


def test_disabled_identity_nonmutation_and_profile_copy(nominal_raw):
    before = deepcopy(nominal_raw)
    result = practical.calibrate_spectrum(nominal_raw, enabled=False)
    assert not result["applied"]
    for key in ("G_s", "G_c"):
        np.testing.assert_array_equal(result[key], nominal_raw[key])
        result[key][:] = -1
        np.testing.assert_array_equal(nominal_raw[key], before[key])
    practical.calibrate_spectrum(nominal_raw, enabled=True)
    for key in nominal_raw:
        np.testing.assert_array_equal(nominal_raw[key], before[key])
    profile = practical.profile()
    profile["arms"]["probe"]["gain_scale"] = -1
    assert practical.profile()["arms"]["probe"]["gain_scale"] > 0


def test_zero_conjugate_remains_zero_instead_of_affine_background(nominal_raw):
    raw = dict(nominal_raw, G_c=np.zeros_like(nominal_raw["G_c"]))
    result = practical.evaluate(raw, [-1e6, -10., 2., 15., 1e6])
    np.testing.assert_array_equal(result["G_c"], np.zeros(5))


def test_spectrum_order_does_not_change_calibrated_evaluation(nominal_raw):
    reversed_raw = dict(nominal_raw)
    for key in ("probe_axis_GHz", "G_s", "G_c"):
        reversed_raw[key] = nominal_raw[key][::-1]
    first = practical.evaluate(nominal_raw, [-15., 2.2, 20.])
    second = practical.evaluate(reversed_raw, [-15., 2.2, 20.])
    np.testing.assert_array_equal(first["G_s"], second["G_s"])
    np.testing.assert_array_equal(first["G_c"], second["G_c"])


def test_invalid_inputs_are_reported_instead_of_generating_finite_fake_gains(nominal_raw):
    with pytest.raises(ValueError, match="finite"):
        practical.evaluate(nominal_raw, [np.nan])
    with pytest.raises(ValueError, match="nonnegative"):
        practical.calibrate_spectrum(dict(nominal_raw, G_s=-nominal_raw["G_s"]), enabled=True)


def test_live_atomic_solver_uses_frozen_correction_and_reports_training_node_deviation(nominal_raw):
    from gabes.schemes import fwm

    scheme = fwm.FWMScheme()
    context = measured.nominal_context()
    params = dict(scheme.defaults(), opd=context["D_GHz"], temp_c=context["T"]-273.15,
                  pump_mw=context["P_pump"]*1e3, probe_uw=context["P_probe"]*1e6,
                  cell_mm=context["L"]*1e3, pump_waist_um=context["w_pump"]*1e6,
                  probe_waist_um=context["w_probe"]*1e6,
                  seeded_angle_deg=context["pump_probe_angle_deg"], resolution=fwm.FIDELITY_BALANCED,
                  line_strength=0.74, transit_rate_khz=100.0)  # lab fit controls
    observed = measured.observations()
    nodes = measured.internal_delta_mhz_from_eom(observed["eom_MHz"])
    raw = scheme.compute(params)
    nominal = practical.evaluate(raw, nodes)
    selected = fwm.seeded_operating_readout(raw, dict(
        params, experimental_gain_calibration=True, gain_calibration_model=fwm.MODEL_LAB))
    calibration = selected["experimental_gain_calibration"]
    assert calibration["applied"] and not calibration["context_changed"]
    assert calibration["source_model"]["velocity_measure"] == "exact"
    assert calibration["source_model"]["dipole_normalization"] == "uniform-manifold-rms"
    assert calibration["source_model"]["scan_points"] > raw["probe_axis_GHz"].size
    # The record was fitted on the vacuum-only mismatch with the post-hoc pump
    # cap, before the 2026-12-08 decisions; the live source reports both changes.
    assert calibration["source_model_differences"] == nominal["source_model_differences"] == [
        "phase_mismatch", "pump_depletion"]
    assert calibration["profile"]["model_id"] == practical.CURRENT_MODEL_ID
    assert calibration["profile"]["model_id"] == practical.MODEL_ID
    assert not calibration["profile"]["independent_validation"]

    # The live source is sampled both on the native grid and at each fitted arm coordinate.
    native_diagnostic = calibration["nominal_node_deviation"]
    exact_diagnostic = calibration["exact_nominal_node_deviation"]
    assert native_diagnostic["point_count"] == exact_diagnostic["point_count"] == 23
    coordinates = {
        arm: raw["raman_center_minus_GHz"] + 1e-3 * positions
        for arm, positions in nominal["source_delta_mhz"].items()
    }
    ultra = scheme.compute(dict(params, resolution=fwm.FIDELITY_ULTRA))
    dense = fwm.compute_spectrum(**ultra["stark_recompute_context"],
                                 extra_probe_points_GHz=np.unique(np.r_[*coordinates.values()]))
    live_axis = (raw["probe_axis_GHz"] - raw["raman_center_minus_GHz"]) * 1e3
    for arm, key in (("probe", "G_s"), ("conjugate", "G_c")):
        positions = nominal["source_delta_mhz"][arm]
        live_sample = np.exp(PchipInterpolator(live_axis, np.log(raw[key]))(positions))
        coefficient = np.exp(calibration["profile"]["arms"][arm]["log_total_coefficient_at_nodes"])
        observed_ratio = observed[f"{arm}_ratio"]
        np.testing.assert_allclose(nominal[key], live_sample * coefficient, rtol=2e-13)
        assert native_diagnostic["max_relative_error"][arm] == pytest.approx(
            np.max(np.abs(nominal[key] / observed_ratio - 1)))
        rows = np.searchsorted(dense["probe_axis_GHz"], coordinates[arm])
        np.testing.assert_array_equal(dense["probe_axis_GHz"][rows], coordinates[arm])
        exact_corrected = dense[key][rows] * coefficient
        assert exact_diagnostic["max_relative_error"][arm] == pytest.approx(
            np.max(np.abs(exact_corrected / observed_ratio - 1)))
    changed_raw = scheme.compute(dict(params, pump_mw=350., temp_c=118., transit_rate_khz=None))
    changed = practical.calibrate_spectrum(changed_raw, enabled=True, selected_delta_mhz=150.)
    assert changed["applied"] and changed["context_changed"]
    assert changed["selected_point"]["available"]
    assert "transit_reset_rate_rad_s" in changed["changed_context_inputs"]
    assert changed["nominal_node_deviation"] is None
    assert changed["source_model_differences"] == nominal["source_model_differences"]
    assert not np.allclose(changed["G_s"], calibration["G_s"])
    assert practical.calibrate_spectrum(raw, enabled=False)["nominal_node_deviation"] is None
    assert np.all(np.isfinite(changed["G_s"]))
    assert np.all(np.isfinite(changed["G_c"]))


@pytest.mark.parametrize("control,changed", [
    ("transit_reset_rate_rad_s", 2*np.pi*1e6), ("line_strength_residual", 0.9),
    ("mode_overlap_penalty", 0.8), ("polarization_penalty", 0.8), ("zeeman_participation_penalty", 0.8),
])
def test_changed_atomic_control_labels_calibration_extrapolation(nominal_raw, control, changed):
    raw = dict(nominal_raw, **{control: changed})
    result = practical.calibrate_spectrum(raw, enabled=True, selected_delta_mhz=0.)
    assert result["applied"] and result["selected_point"]["available"]
    assert result["changed_context_inputs"] == [control]
    assert result["selected_point"]["context_changed"]
    assert result["nominal_node_deviation"] is None


@pytest.mark.parametrize("model_id,historical", [(practical.REFIT_MODEL_ID, True),
                                                (practical.CURRENT_MODEL_ID, False)])
def test_refit_recovers_all_measured_points_on_direct_ultra_source_rows(monkeypatch, model_id, historical):
    from gabes import constants
    from gabes.schemes import fwm

    if historical:
        # Retired v2 record was fitted with pre-G1b I_SAT = 4.484 mW/cm^2.
        monkeypatch.setattr(constants, "I_SAT", 4.484e-3 * 1e4)
    scheme = fwm.FWMScheme()
    preset = next(p.values for p in scheme.presets() if p.name == "2026-10-13 experiment")
    raw = scheme.compute(dict(preset, resolution=fwm.FIDELITY_ULTRA, velocity_measure="exact",
                              legacy_coupling_fixture=historical,
                              line_strength=0.74, transit_rate_khz=100.0))  # lab fit controls
    obs = measured.observations()
    nodes = measured.internal_delta_mhz_from_eom(obs["eom_MHz"])
    arms = practical.profile(model_id=model_id)["arms"]
    coordinates = {
        arm: raw["raman_center_minus_GHz"] + 1e-3 * (
            fit["source_center_delta_mhz"] + fit["frequency_scale"] * (nodes-fit["measured_peak_delta_mhz"]))
        for arm, fit in arms.items()
    }
    # Both records were fitted before the pump-index decision (2026-12-08).
    dense = fwm.compute_spectrum(**raw["stark_recompute_context"],
                                 vacuum_phase_mismatch_fixture=True,
                                 extra_probe_points_GHz=np.unique(np.r_[*coordinates.values()]))
    assert dense["response_estimator"]["pole_guard_fallback_rows"] == 0
    evaluated = practical.evaluate(dense, nodes, model_id=model_id)
    assert evaluated["profile"]["retired"] == historical
    # The post-hoc pump cap the records were fitted with is retired (2026-12-08).
    assert evaluated["source_model_differences"] == ["pump_depletion"]
    # Provenance check only: re-applying that retired cap to the live
    # propagated gains reproduces every fitted measured point.
    cap = 0.5*dense["input_pump_power_W"]/dense["input_seed_power_W"]
    excess = np.maximum(dense["G_s"]-1., 0.)
    fitted_source = {"G_s": np.where(dense["G_s"] <= 1., dense["G_s"], 1.+excess/(1.+excess/cap)),
                     "G_c": dense["G_c"]/(1.+dense["G_c"]/cap)}
    for arm, key in (("probe", "G_s"), ("conjugate", "G_c")):
        rows = np.searchsorted(dense["probe_axis_GHz"], coordinates[arm])
        np.testing.assert_array_equal(dense["probe_axis_GHz"][rows], coordinates[arm])
        coefficient = np.exp(arms[arm]["log_total_coefficient_at_nodes"])
        np.testing.assert_allclose(dense[key][rows]*coefficient, evaluated[key], atol=0, rtol=1e-8)
        np.testing.assert_allclose(fitted_source[key][rows]*coefficient, obs[arm+"_ratio"],
                                   atol=0, rtol=1e-8)


# --- B1 · as-is lab preset kept apart from the training points (DAG C0) -----
#
# The named "2026-10-13 experiment" preset runs the current engine with its
# own controls (line strength 1, waist transit, pump-index Δk, no post-hoc cap).
# The calibration was trained at 0.74, 2π·100 kHz, vacuum Δk and the cap.
# These pins describe the preset as it is at 7e6afb6; they are not targets.

@pytest.fixture(scope="module")
def as_is_lab_preset():
    from gabes.schemes import fwm

    scheme = fwm.FWMScheme()
    params = dict(next(p.values for p in scheme.presets()
                       if p.name == "2026-10-13 experiment"))
    raw = scheme.compute(params)
    tpd = float(measured.internal_delta_mhz_from_eom(np.array([3034.0]))[0])
    params = dict(params, tpd=tpd, experimental_gain_calibration=True,
                  gain_calibration_model=fwm.MODEL_LAB)
    return fwm, scheme, params, raw, fwm.seeded_operating_readout(raw, params)


def test_as_is_preset_selected_3034_mhz_point_is_pinned(as_is_lab_preset):
    fwm, _, params, _, readout = as_is_lab_preset
    observed = measured.observations()
    index = list(observed["eom_MHz"]).index(3034.0)
    assert params["tpd"] == pytest.approx(1.732439, abs=1e-6)
    point = readout["experimental_gain_calibration"]["selected_point"]
    assert point["eom_MHz"] == 3034.0 and point["within_measured_support"]
    assert point["context_changed"]
    assert point["G_s"] == pytest.approx(0.0073740244, rel=1e-6)
    assert point["G_c"] == pytest.approx(0.0024744930, rel=1e-6)
    # The training observation at the same EOM setting.
    assert observed["probe_ratio"][index] == pytest.approx(870 / 35)
    assert observed["conjugate_ratio"][index] == pytest.approx(850 / 35)
    assert readout["noise_operating_point"]["NF_dB"] == pytest.approx(-0.309694, abs=1e-5)


def test_as_is_preset_training_node_comparison_spans_are_pinned(as_is_lab_preset):
    _, _, _, raw, _ = as_is_lab_preset
    observed = measured.observations()
    nodes = measured.internal_delta_mhz_from_eom(observed["eom_MHz"])
    evaluated = practical.evaluate(raw, nodes)
    for arm, key, low, high in (("probe", "G_s", 1.6722498e-4, 2.4011323e-2),
                                ("conjugate", "G_c", 3.4174412e-5, 1.3554524e-1)):
        ratio = evaluated[key] / observed[f"{arm}_ratio"]
        assert ratio.size == 23
        assert ratio.min() == pytest.approx(low, rel=1e-6)
        assert ratio.max() == pytest.approx(high, rel=1e-6)


def test_as_is_preset_reports_control_and_source_differences(as_is_lab_preset):
    _, _, _, _, readout = as_is_lab_preset
    calibration = readout["experimental_gain_calibration"]
    assert calibration["status"] == "EMPIRICAL_CALIBRATION_CHANGED_CONDITIONS"
    assert calibration["changed_context_inputs"] == [
        "transit_reset_rate_rad_s", "line_strength_residual"]
    assert calibration["source_model_differences"] == ["phase_mismatch", "pump_depletion"]
    # Changed controls suppress the nominal training-node diagnostic.
    assert calibration["nominal_node_deviation"] is None
    assert calibration.get("exact_nominal_node_deviation") is None


def test_as_is_preset_calibration_off_and_outside_support(as_is_lab_preset):
    fwm, _, params, raw, _ = as_is_lab_preset
    off = fwm.seeded_operating_readout(raw, dict(params, experimental_gain_calibration=False))
    assert not off["experimental_gain_calibration"]["applied"]
    assert off["gain_operating_point"]["gain_basis"] == "atomic-medium power gain"
    outside = practical.calibrate_spectrum(raw, enabled=True, selected_delta_mhz=40.0)
    assert outside["applied"] and outside["context_changed"]
    assert not outside["selected_point"]["within_measured_support"]
    assert outside["selected_point"]["status"] == (
        "EXTRAPOLATED_FREQUENCY; CHANGED_OPERATING_CONDITIONS")


# --- B1 · training vs current conditions are disclosed (DAG C1) -------------

def _rows(result, group):
    return {row["key"]: row for row in result["training_conditions"] if row["group"] == group}


def test_as_is_preset_discloses_fitted_and_current_conditions(as_is_lab_preset):
    _, _, _, raw, readout = as_is_lab_preset
    calibration = readout["experimental_gain_calibration"]
    controls = _rows(calibration, "controls")
    assert controls["line_strength_residual"]["training"] == 0.74
    assert controls["line_strength_residual"]["current"] == 1.0
    assert controls["line_strength_residual"]["status"] == "differs"
    transit = controls["transit_reset_rate_rad_s"]
    assert transit["training"] == pytest.approx(2 * np.pi * 100e3)
    assert transit["current"] == pytest.approx(raw["transit_reset_rate_rad_s"])
    assert transit["status"] == "differs"
    source = _rows(calibration, "source_model")
    assert (source["phase_mismatch"]["training"], source["phase_mismatch"]["status"]) == (
        "vacuum", "differs")
    assert source["pump_depletion"]["training"] == "dynamic plus post-hoc Manley-Rowe cap"
    assert source["pump_depletion"]["current"] == "dynamic"
    assert all(row["status"] == "same" for row in _rows(calibration, "apparatus").values())
    summary = calibration["training_condition_summary"]
    assert summary["changed_groups"] == ["controls", "source_model"]
    assert not summary["matches_training"]
    assert calibration["source_status"] == "SOURCE_CHANGED"
    assert not calibration["source_only_change"]


def test_missing_control_metadata_is_unknown_not_assumed(nominal_raw):
    result = practical.evaluate(nominal_raw, np.array([0.0]))
    assert not result["context_changed"]           # unchanged behaviour
    assert {row["status"] for row in _rows(result, "controls").values()} == {"unknown"}
    assert result["source_status"] == "SOURCE_NOT_REPORTED"
    assert result["training_condition_summary"]["unknown_groups"] == [
        "controls", "source_model"]


def test_source_only_change_is_explicit_and_keeps_the_correction(nominal_raw):
    controls = dict(transit_reset_rate_rad_s=2 * np.pi * 100e3, line_strength_residual=0.74,
                    mode_overlap_penalty=1.0, polarization_penalty=1.0,
                    zeeman_participation_penalty=1.0)
    profile = practical.profile()
    source = dict(profile["frozen_source_model"], phase_mismatch="vacuum plus pump index",
                  pump_depletion="dynamic plus post-hoc Manley-Rowe cap")
    raw = dict(nominal_raw, **controls, gain_source_model=source)
    plain = dict(nominal_raw, **controls)
    changed = practical.evaluate(raw, np.array([-3.0, 0.0, 5.0]))
    reference = practical.evaluate(plain, np.array([-3.0, 0.0, 5.0]))
    assert not changed["context_changed"] and changed["status"] == "EMPIRICAL_CALIBRATION"
    assert changed["source_model_differences"] == ["phase_mismatch"]
    assert changed["source_only_change"] and changed["source_status"] == "SOURCE_CHANGED"
    assert changed["training_condition_summary"]["changed_groups"] == ["source_model"]
    for key in ("G_s", "G_c"):
        np.testing.assert_array_equal(changed[key], reference[key])


# --- B1 · reference plane and training-point comparison shown (DAG C2) ------

def test_as_is_preset_discloses_plane_coordinates_and_changed_discrepancy(as_is_lab_preset):
    _, _, params, raw, readout = as_is_lab_preset
    disclosure = readout["experimental_gain_calibration"]["calibration_disclosure"]
    assert disclosure["reference_plane"].startswith("pump-off seed detector output")
    assert disclosure["gain_quantity"] == (
        "pump-on arm output / measured pump-off seed detector output")
    selected = disclosure["selected_point"]
    assert selected["eom_MHz"] == 3034.0
    expected = practical.source_detunings(np.array([params["tpd"]]))
    for arm in ("probe", "conjugate"):
        assert selected["source_delta_mhz"][arm] == pytest.approx(expected[arm][0])
    assert selected["source_delta_mhz"]["probe"] != selected["source_delta_mhz"]["conjugate"]
    comparison = disclosure["training_point_comparison"]
    assert comparison["kind"] == "changed_condition_discrepancy"
    assert comparison["point_count"] == 23
    assert comparison["arms"]["probe"]["min_model_over_measured"] == pytest.approx(
        1.6722498e-4, rel=1e-6)
    assert comparison["arms"]["conjugate"]["max_model_over_measured"] == pytest.approx(
        1.3554524e-1, rel=1e-6)
    assert {row["key"] for row in disclosure["differing_conditions"]} == {
        "transit_reset_rate_rad_s", "line_strength_residual",
        "phase_mismatch", "pump_depletion"}


def test_as_is_preset_table_and_export_carry_the_disclosure(as_is_lab_preset):
    from gabes_ui.export import build_export_payload

    _, scheme, params, raw, _ = as_is_lab_preset
    view = scheme.headless_observables(raw, params)
    table = view["tables"][0]["markdown"]
    assert "| Calibration reference plane | pump-off seed detector output" in table
    assert "Changed-condition discrepancy (not a fit residual)" in table
    assert "line_strength_residual: 0.74 → 1" in table
    assert "phase_mismatch: vacuum → vacuum plus pump index" in table
    payload = build_export_payload(
        scheme=scheme, raw=raw, params=params, view=view, plot_payloads=[],
        comparison_payload=None, cache_version="test", readout_cache_version="test")
    exported = payload["view"]["experimental_gain_calibration"]
    assert exported["calibration_disclosure"]["training_point_comparison"]["kind"] == (
        "changed_condition_discrepancy")
    assert exported["training_condition_summary"]["changed_groups"] == [
        "controls", "source_model"]


def test_nominal_lab_controls_report_a_nominal_deviation():
    from gabes.schemes import fwm

    scheme = fwm.FWMScheme()
    params = dict(next(p.values for p in scheme.presets() if p.name == "2026-10-13 experiment"),
                  line_strength=0.74, transit_rate_khz=100.0)
    raw = scheme.compute(params)
    readout = fwm.seeded_operating_readout(raw, params)
    calibration = readout["experimental_gain_calibration"]
    # Controls match the training; the atomic source still differs (phase, cap).
    assert not calibration["context_changed"] and calibration["source_only_change"]
    comparison = calibration["calibration_disclosure"]["training_point_comparison"]
    assert comparison["kind"] == "changed_condition_discrepancy"
    assert calibration["nominal_node_deviation"]["point_count"] == 23


# --- B1 · χ / Stark / Zeeman training-vs-current conditions (DAG C3) --------

@pytest.mark.parametrize(("module_name", "total"), [
    ("fwm_chi_gain", -1046.017),
    # The Stark profile recomputes the pump state (fraction 0.75), so its own
    # pump index, and hence the total it removes and restores, differ slightly.
    ("fwm_stark_gain", -1043.896),
])
def test_chi_profiles_disclose_the_changed_delta_k_basis(as_is_lab_preset, module_name, total):
    import importlib

    module = importlib.import_module(f"gabes.{module_name}")
    _, _, params, raw, _ = as_is_lab_preset
    result = module.evaluate(raw, np.array([params["tpd"]]))
    phase = result["phase_mismatch_disclosure"]
    assert phase["training_basis"] == "vacuum"
    assert phase["current_basis"] == "vacuum plus pump index"
    assert phase["status"] == "differs"
    assert phase["supplied_total_used"] and phase["pump_index_applications"] == 1
    assert phase["total_delta_k_per_m"][0] == pytest.approx(total, abs=1e-3)
    assert phase["vacuum_delta_k_per_m"][0] == pytest.approx(246.536, abs=1e-3)
    assert result["training_condition_summary"]["changed_groups"] == ["source_model"]
    # Grouped validation failure is kept as recorded.
    assert result["archived_validation_status"] == "GROUPED_PREDICTION_NOT_ESTABLISHED"
    disabled = module.evaluate(raw, np.array([params["tpd"]]), enabled=False)
    assert disabled["phase_mismatch_disclosure"]["status"] == "differs"


def test_zeeman_profile_discloses_residual_and_rebuilt_phase(as_is_lab_preset):
    from gabes import fwm_zeeman_gain

    _, _, params, raw, _ = as_is_lab_preset
    result = fwm_zeeman_gain.evaluate(raw, np.array([params["tpd"]]))
    rows = {row["key"]: row for row in result["training_conditions"]}
    residual = rows["line_strength_residual"]
    assert (residual["training"], residual["current"], residual["status"]) == (
        0.74, 1.0, "differs")
    phase = result["phase_mismatch_disclosure"]
    assert phase["training_basis"] == phase["current_basis"] == "vacuum plus pump index"
    assert not phase["supplied_total_used"] and phase["pump_index_applications"] == 1
    assert result["validation_status"] == "GROUPED_PREDICTION_NOT_ESTABLISHED"
    assert not result["profile"]["predictive_gate_passed"]


def test_source_model_differences_uses_scale_safe_relative_tolerance(nominal_raw):
    controls = dict(transit_reset_rate_rad_s=2 * np.pi * 100e3, line_strength_residual=0.74,
                    mode_overlap_penalty=1.0, polarization_penalty=1.0,
                    zeeman_participation_penalty=1.0)
    profile = practical.profile()
    frozen = profile["frozen_source_model"]
    base_source = dict(frozen, phase_mismatch="vacuum",
                       pump_depletion="dynamic plus post-hoc Manley-Rowe cap")

    # ~7.07e-11 relative mass update (G1b Steck rev. 2.3.4) stays within rtol=1e-6.
    tiny = dict(base_source, rb85_mass_kg=frozen["rb85_mass_kg"] * (1.0 - 7.066e-11))
    res_tiny = practical.evaluate(dict(nominal_raw, **controls, gain_source_model=tiny),
                                  np.array([0.0]))
    assert res_tiny["source_model_differences"] == []
    assert res_tiny["source_status"] == "SOURCE_MATCHES_TRAINING"

    # A 1e-3 relative shift in rb85_mass_kg (~1.4e-28 kg << 1e-12 abs) must still flag.
    real_mass = dict(base_source, rb85_mass_kg=frozen["rb85_mass_kg"] * (1.0 + 1e-3))
    res_mass = practical.evaluate(dict(nominal_raw, **controls, gain_source_model=real_mass),
                                  np.array([0.0]))
    assert res_mass["source_model_differences"] == ["rb85_mass_kg"]
    assert res_mass["source_status"] == "SOURCE_CHANGED"

    # 5.746e6 vs 5.750e6 (~6.96e-4 relative) must still flag.
    old_lw = dict(base_source, linewidth_hz=5.746e6)
    res_lw = practical.evaluate(dict(nominal_raw, **controls, gain_source_model=old_lw),
                                np.array([0.0]))
    assert res_lw["source_model_differences"] == ["linewidth_hz"]
    assert res_lw["source_status"] == "SOURCE_CHANGED"
