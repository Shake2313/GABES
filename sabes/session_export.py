"""Portable SABES session record with measurement planes and unknowns intact."""
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import json
import math

from gabes import decibel

from .amplifier_stage import amplifier_record
from .ase_budget import ase_budget
from .eom_stage import eom_record
from .etalon_stage import etalon_record


def json_value(value):
    """Strict JSON: unavailable numeric values become null, not NaN/Infinity."""
    if is_dataclass(value):
        return json_value(asdict(value))
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if hasattr(value, "tolist"):
        return json_value(value.tolist())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, (str, int, bool)):
        return value
    raise TypeError(f"unsupported SABES export value: {type(value).__name__}")


def _gold_reference():
    """Separate reported and model-derived IDS for the 85Rb operating point."""
    paper_eta = 0.865
    code_eta = 0.945 * 0.92
    slope_nf = 0.134
    # Invert NF_det = 1 - eta + eta * NF_src for the slope-derived readout.
    inferred_nf = (slope_nf - (1.0 - code_eta)) / code_eta
    return {
        "source": "https://doi.org/10.1038/s41598-025-86479-w",
        "detector_efficiency": {
            "paper": {"eta": paper_eta, "uncertainty": 0.002,
                      "convention": "one minus the reported total loss"},
            "code": {"eta": code_eta, "uncertainty": None,
                     "convention": "sequential optics transmission times detector QE"},
        },
        "rounded_output_power": {
            "probe_uW": 111.0, "conjugate_uW": 109.0,
            "paper_measurement_plane": None, "uncertainty_uW": None,
            "v7_model_plane": "cell exit before external detection loss",
        },
        "ids": {
            "direct_detector_dB": -7.8,
            "slope_detector_dB": decibel.power_db(slope_nf),
            "slope_detector_analysis_frequency_Hz": 150e3,
            "intrinsic_inferred_from_slope": {
                "dB": decibel.power_db(inferred_nf),
                "assumed_eta": code_eta,
                "method": "invert symmetric vacuum loss with slope NF=0.134",
                "uncertainty": None,
            },
        },
        "v7_gaussian": {
            "evidence_class": "output-constrained model estimate",
            "record": "docs/squeezing_report/v7_science/theory_results.json",
            "predicted_ids_dB_at_eta_0p865": -7.70926151275678,
            "predicted_ids_dB_at_eta_0p8694": -7.81890347354036,
        },
    }


def session_payload(result, detection, calibration, apparatus, profile, *,
                    sa_bench=None, drive_noise=None, amplifier_noise=None, beam=None):
    """Export actual active inputs, not merely the shipped apparatus JSON."""
    raw = result.raw or {}
    evidence = result.readout_evidence
    dependencies = calibration.output_evidence(
        gain_calibrated=bool(evidence and evidence["gain"]["calibration_applied"]),
        recorded_transmission=detection.post_cell_transmission_override is not None,
        recorded_qe=detection.qe_pct_override is not None,
    )
    rows = [{"path": path, "stage": stage, "power_w": power,
             "waist_radius_m": waist}
            for path, stage, power, waist in result.chain.budget_rows()]
    payload = {
        "schema_version": "sabes-session-v1",
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "calculation_profile": profile,
        "apparatus": apparatus.as_dict(),
        "settings": result.settings,
        "detection_settings": detection,
        "calibration": {c.name: c.as_dict() for c in calibration},
        "derived_parameters": result.params,
        "calibration_dependencies": dependencies,
        "literature_reference": _gold_reference(),
        "detection_geometry": result.geometry,
        "source_power_budget": rows,
        "amplifier": dict(amplifier_record(result.chain),
                          ase_by_plane=ase_budget(result.chain)),
        "eom": eom_record(result.chain),
        "etalons": etalon_record(result.settings, result.chain),
        "operating_point": {
            "gains": result.gains,
            "NF_dB": result.gain_referred_noise_db,
            "claim_gate": raw.get("claim_gate"),
        },
        "selected_readout": {
            "noise_model": result.noise_model,
            "raw_atomic_gains": result.raw_gains,
            "physical_squeezing_dB": result.physical_squeezing_db,
            "evidence": result.readout_evidence,
        },
        "scope": {
            "display_coordinates": "schematic units; physical x/y/z unknown",
            "distance_plane": "cell output end to D-mirror",
            "rf_generator_display_dbm": apparatus.get_fact("rf_display_setting").value,
            "rf_eom_port_measured_dbm": apparatus.get_fact("eom_port_power").value,
            "rf_model_input_dbm": (result.settings.eom_rf_dbm
                                   if result.chain.eom_model == "effective" else None),
            "detector_gain_switch_v_per_a": apparatus.get_fact("detector_gain_switch").value,
            "detector_load_measured_ohm": apparatus.get_fact("detector_load").value,
            "instrument_models": "Virtual traces; 50-ohm SA conversion and "
                                 "stock noise floor are assumptions. Actual "
                                 "Monitor +/- volts are not calibrated here.",
            "noise_eater": "Transmission only; no suppression model.",
            "sql_reference": "Ideal coherent bypass power before unmeasured "
                             "SQL attenuation; not a measured matched SQL.",
        },
    }
    if sa_bench is not None:
        payload["sa_bench"] = sa_bench
    if drive_noise is not None:
        payload["eom_drive_noise"] = drive_noise.as_record()
    if amplifier_noise is not None:
        payload["amplifier_noise"] = amplifier_noise.as_record()
    if beam is not None:            # sabes.beam_picture.output_record
        payload["beam"] = beam
    return json_value(payload)


def session_json(result, detection, calibration, apparatus, profile, *,
                 sa_bench=None, drive_noise=None, amplifier_noise=None, beam=None):
    return json.dumps(session_payload(result, detection, calibration,
                                     apparatus, profile, sa_bench=sa_bench,
                                     drive_noise=drive_noise,
                                     amplifier_noise=amplifier_noise, beam=beam),
                      ensure_ascii=False, indent=2, allow_nan=False)


def sa_bench_export_json(bench_eval, marker_hz, *, three_power=None):
    """Export an SA04 bench view record as strict JSON (no squeezing number)."""
    from gabes import spectrum_analyzer as sa

    mk = sa.marker_readout(bench_eval, marker_hz)
    payload = json_value({
        "schema_version": "sabes-sa-bench-v1",
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "capability": sa.CAPABILITY_INSTRUMENT_ONLY,
        "provenance": bench_eval.provenance,
        "physical_squeezing_dB": None,
        "physical_squeezing_reason": "instrument_only: no atomic RF covariance",
        "scalar_nf_as_rf": False,
        "budget": bench_eval.budget.to_dict(),
        "marker": mk,
        "shot_record": bench_eval.shot_record.to_json_dict(),
        "dark_record": bench_eval.dark_record.to_json_dict(),
        "probe_shot_record": (
            bench_eval.probe_shot_record.to_json_dict()
            if bench_eval.probe_shot_record is not None else None),
        "conjugate_shot_record": (
            bench_eval.conjugate_shot_record.to_json_dict()
            if bench_eval.conjugate_shot_record is not None else None),
        "three_power_test": (
            three_power.to_dict() if three_power is not None else None),
        "warnings": list(bench_eval.warnings),
    })
    return json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
