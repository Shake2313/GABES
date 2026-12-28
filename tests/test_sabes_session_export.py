"""Live apparatus profiles and portable sessions, without a Bloch solve."""
from dataclasses import fields, replace
import json

import numpy as np
import pytest


from sabes import bridge  # noqa: E402
from sabes.apparatus import default_apparatus  # noqa: E402
from sabes.beamline import SetupSettings  # noqa: E402
from sabes.calibration import default_calibration  # noqa: E402
from sabes.detection import DetectionSettings  # noqa: E402
from sabes.presets import (LAB_PROFILE, PAPER_PROFILE, PROFILES,  # noqa: E402
                           LAB_AFTER_CELL_TRANSMISSION, LAB_PUMP_W,
                           LAB_SEED_INPUT_PROXY_W, power_targets,
                           profile_calibration, profile_settings)
from sabes.session_export import json_value, session_json, session_payload  # noqa: E402


def _profile(profile):
    calibration = profile_calibration(profile)
    settings, detection = profile_settings(profile, calibration)
    result = bridge.run(settings, calibration, detection, solve=False)
    assert result.raw is None
    return result, detection, calibration


def test_paper_profile_preserves_default_settings_calibration_and_bridge_inputs():
    result, detection, calibration = _profile(PAPER_PROFILE)
    original = SetupSettings()
    for field in fields(original):
        expected = getattr(original, field.name)
        actual = getattr(result.settings, field.name)
        if isinstance(expected, float) and np.isnan(expected):
            assert np.isnan(actual), field.name
        else:
            assert actual == expected, field.name
    assert detection == DetectionSettings()
    assert calibration.to_dict() == default_calibration().to_dict()
    assert result.params == bridge.run(solve=False).params
    assert power_targets(PAPER_PROFILE) == (0.600, 7e-3, 8e-6)


def test_lab_profile_drives_the_actual_source_and_detection_inputs():
    result, detection, calibration = _profile(LAB_PROFILE)
    assert result.settings.cell_temp_c == 113.0
    assert result.settings.opd_ghz == 1.0
    assert result.settings.eom_frequency_hz == 3.039e9
    assert result.chain.pump_power_w == pytest.approx(LAB_PUMP_W, rel=1e-7)
    assert result.chain.wanted_seed_sideband_power_w == pytest.approx(
        LAB_SEED_INPUT_PROXY_W, rel=1e-7)
    assert result.params["pump_mw"] == pytest.approx(294.8)
    assert result.params["probe_uw"] == pytest.approx(3.922)
    assert result.params["pump_waist_um"] == 530.0
    assert result.params["probe_waist_um"] == 330.0
    assert result.params["after_cell_eff_pct"] == pytest.approx(
        LAB_AFTER_CELL_TRANSMISSION * 100.0)
    assert result.params["qe_pct"] == pytest.approx(90.5)
    assert result.eta == pytest.approx(LAB_AFTER_CELL_TRANSMISSION * 0.905)
    assert detection.post_cell_transmission_override == LAB_AFTER_CELL_TRANSMISSION
    eater = calibration.get("t_noise_eater")
    assert eater.value == 0.928
    assert eater.provenance == "lab"
    assert "2026-01-07" in eater.note
    assert "Not a new 10/16 measurement" in eater.note


def test_profile_calibrations_are_independent_and_do_not_keep_session_edits():
    lab = profile_calibration(LAB_PROFILE)
    edited = lab.with_value("t_noise_eater", 0.5)
    assert edited.get("t_noise_eater").provenance == "hand"
    assert profile_calibration(LAB_PROFILE).value("t_noise_eater") == 0.928
    paper = profile_calibration(PAPER_PROFILE)
    assert paper.to_dict() == default_calibration().to_dict()
    assert lab.value("t_noise_eater") != paper.value("t_noise_eater")


@pytest.mark.parametrize("profile", PROFILES)
def test_export_preserves_separate_rf_power_planes_and_unknown_termination(profile):
    result, detection, calibration = _profile(profile)
    result = bridge.run(replace(result.settings, eom_rf_dbm=14.5),
                        calibration, detection, solve=False)
    payload = session_payload(result, detection, calibration,
                              default_apparatus(), profile)
    scope = payload["scope"]
    assert scope["rf_generator_display_dbm"] == 11.8
    assert scope["rf_eom_port_measured_dbm"] is None
    assert scope["rf_model_input_dbm"] == 14.5
    assert payload["settings"]["eom_rf_dbm"] == 14.5
    assert scope["detector_gain_switch_v_per_a"] == 1e5
    assert scope["detector_load_measured_ohm"] is None
    facts = {item["id"]: item for item in payload["apparatus"]["facts"]}
    assert facts["eom_port_power"]["value"] is None
    assert facts["detector_load"]["value"] is None
    assert facts["table_coordinates"]["value"] is None
    assert facts["rf_display_setting"]["status"] == "recorded"
    assert "assumptions" in scope["instrument_models"]
    assert "no suppression" in scope["noise_eater"]


def test_export_records_live_knobs_calibration_and_their_derived_result():
    base, detection, calibration = _profile(LAB_PROFILE)
    settings = replace(base.settings, eom_rf_dbm=14.5,
                       seed_trim_hwp_deg=base.settings.seed_trim_hwp_deg + 1.0)
    detection = replace(detection, pd_defocus_mm=5.0,
                        post_cell_transmission_override=0.91,
                        qe_pct_override=88.0)
    calibration = calibration.with_value(
        "t_m_seed_1", 0.8, note="Live session throughput edit")
    result = bridge.run(settings, calibration, detection, solve=False)
    payload = session_payload(result, detection, calibration,
                              default_apparatus(), LAB_PROFILE)
    assert payload["settings"]["seed_trim_hwp_deg"] == settings.seed_trim_hwp_deg
    assert payload["detection_settings"]["pd_defocus_mm"] == 5.0
    assert payload["calibration"]["t_m_seed_1"] == {
        "value": 0.8, "unit": calibration.get("t_m_seed_1").unit,
        "provenance": "hand", "note": "Live session throughput edit",
        "evidence": json_value(calibration.get("t_m_seed_1").evidence)}
    assert payload["derived_parameters"] == json_value(result.params)
    assert payload["derived_parameters"]["probe_uw"] != base.params["probe_uw"]
    assert payload["derived_parameters"]["after_cell_eff_pct"] == 91.0
    assert payload["derived_parameters"]["qe_pct"] == 88.0
    at_cell = next(row for row in payload["source_power_budget"]
                   if row["path"] == "seed" and row["stage"] == "at cell")
    assert at_cell["power_w"] == result.chain.seed.total_power_w
    # The payload is independent; editing a downloaded record cannot alter inputs.
    payload["calibration"]["t_m_seed_1"]["value"] = 0.2
    payload["apparatus"]["facts"][0]["value"] = "changed in export"
    assert calibration.value("t_m_seed_1") == 0.8
    assert default_apparatus().get_fact("table_coordinates").value is None


def test_session_json_replaces_unavailable_numbers_with_null_and_is_strict_json():
    result, detection, calibration = _profile(LAB_PROFILE)
    params = dict(result.params, unavailable=np.array([np.nan, np.inf, -np.inf]),
                  nested={"value": np.float32(np.nan), "count": np.int64(2)})
    result = replace(result, params=params)
    serialized = session_json(result, detection, calibration,
                              default_apparatus(), LAB_PROFILE)
    payload = json.loads(serialized, parse_constant=lambda value:
                         pytest.fail(f"non-JSON numeric constant: {value}"))
    json.dumps(payload, allow_nan=False)
    assert payload["schema_version"] == "sabes-session-v1"
    assert payload["calculation_profile"] == LAB_PROFILE
    assert payload["apparatus"]["baseline_date"] == "2026-10-16"
    assert payload["settings"]["ecdl_temp_c"] is None
    assert payload["derived_parameters"]["unavailable"] == [None, None, None]
    assert payload["derived_parameters"]["nested"] == {"value": None, "count": 2}
    assert payload["operating_point"] == {
        "gains": None, "NF_dB": None, "claim_gate": None}
    assert np.isnan(result.params["unavailable"][0])


@pytest.mark.parametrize("function", [profile_calibration, power_targets,
                                      profile_settings])
def test_unknown_profile_fails_instead_of_silently_using_a_reference(function):
    with pytest.raises(ValueError, match="unknown SABES profile"):
        function("unregistered apparatus profile")


def test_export_marks_modified_detector_evidence_and_reports_gold_planes():
    result, detection, calibration = _profile(LAB_PROFILE)
    payload = session_payload(result, detection, calibration, default_apparatus(), LAB_PROFILE)
    nep = payload["calibration"]["bpd_nep_w_per_rthz"]["evidence"]
    assert nep["evidence_class"] == "datasheet"
    assert nep["applicability"]["status"] == "reference_only"
    assert nep["uncertainty"] is None
    dependencies = payload["calibration_dependencies"]
    assert "bpd_nep_w_per_rthz" not in dependencies["noise"]["coefficients"]
    assert "bpd_nep_w_per_rthz" in dependencies["detector_clearance"]["unknown_applicability_or_uncertainty"]
    assert "loss_post_cell_residual" not in dependencies["noise"]["coefficients"]
    assert "pd_responsivity_a_per_w" not in dependencies["noise"]["coefficients"]
    fit = payload["calibration"]["etalon_leak"]["evidence"]
    assert fit["role"] == "development_fit"
    assert fit["fit"]["objective"]
    assert fit["fit"]["holdout"] is None
    gold = payload["literature_reference"]
    assert gold["detector_efficiency"]["paper"]["eta"] == pytest.approx(0.865)
    assert gold["detector_efficiency"]["code"]["eta"] == pytest.approx(0.8694)
    assert gold["rounded_output_power"]["paper_measurement_plane"] is None
    assert gold["rounded_output_power"]["v7_model_plane"].startswith("cell exit")
    assert gold["ids"]["direct_detector_dB"] == -7.8
    assert gold["ids"]["slope_detector_dB"] == pytest.approx(10*np.log10(0.134))
    assert gold["ids"]["intrinsic_inferred_from_slope"]["dB"] < -8.7


def test_sa04_bench_export_is_strict_json_without_squeezing_number():
    from gabes import spectrum_analyzer as sa
    from sabes.session_export import sa_bench_export_json

    budget = sa.compute_reference_budget(
        sa.ArmOperatingState("probe", 5e-4),
        sa.ArmOperatingState("conjugate", 5e-4),
        electronic_dark_psd_a2_per_hz=1e-23,
    )
    ev = sa.evaluate_bench_spectrum(budget, sa.SAInstrumentSettings(points=21))
    tp = sa.generate_three_power_cases(5e-4, 5e-4, fractional_rin_per_hz=1e-10)
    raw_json = sa_bench_export_json(ev, 1e6, three_power=tp)
    data = json.loads(raw_json, parse_constant=lambda v:
                      pytest.fail(f"non-JSON constant: {v}"))
    assert data["schema_version"] == "sabes-sa-bench-v1"
    assert data["physical_squeezing_dB"] is None
    assert data["scalar_nf_as_rf"] is False
    assert data["three_power_test"]["power_cases"][1]["shot_step_db"] == pytest.approx(
        10.0 * np.log10(2.0), abs=1e-4)

    # Legacy session_payload without sa_bench stays unchanged (no sa_bench key)
    res, det, cal = _profile(PAPER_PROFILE)
    base_payload = session_payload(res, det, cal, default_apparatus(), PAPER_PROFILE)
    assert "sa_bench" not in base_payload
    with_bench = session_payload(res, det, cal, default_apparatus(), PAPER_PROFILE,
                                 sa_bench=data)
    assert with_bench["sa_bench"]["schema_version"] == "sabes-sa-bench-v1"


@pytest.mark.parametrize("physical, exported", ((False, 18.0), (True, None)))
def test_unused_rf_input_is_not_exported_as_a_drive(physical, exported):
    from sabes.eom_stage import PhysicalModulator
    calibration, (settings, detection) = default_calibration(), profile_settings(PAPER_PROFILE)
    if physical:
        settings = replace(settings, eom_model="physical",
                           eom_physical=PhysicalModulator(index=1.0))
    result = bridge.run(settings, calibration, detection, solve=False)
    payload = session_payload(result, detection, calibration, default_apparatus(),
                              PAPER_PROFILE)
    assert payload["scope"]["rf_model_input_dbm"] == exported
    assert payload["eom"]["model"] == ("physical" if physical else "effective")
