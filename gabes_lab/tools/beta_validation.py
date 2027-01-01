"""Compare the effective inverse and the microscopic beta option at named check points (A16).

Example::

    python -m gabes_lab.tools.beta_validation
    python -m gabes_lab.tools.beta_validation --points sim_gold low_power --collinear-counterpart
    python -m gabes_lab.tools.beta_validation --out runs/squeezing/beta_validation/demo

Every point is solved once by the product scheme. At that same solved row and
the same detector (after-cell transmission x QE, both arms, the beta RF axis)
the tool records the product effective-inverse readout and each selected beta
option of the A14 selector: both arm gains, the SQL-referenced NF in dB, the
detection plane, the solve and readout times, and the difference from any
comparison data. The plan (replaced mode, gain sources, beams, RF range,
plane, tolerances, time limit) is fixed in :data:`PLAN` before anything runs.

A comparison whose condition or data is missing is reported ``UNVERIFIED``
with the missing items; a refused beta point is reported ``REFUSED`` with its
reasons. Neither counts as a pass. A collinear counterpart (``--collinear-
counterpart``) is labelled as a different condition and is never evidence for
the reference point. Results go to ``runs/`` only; nothing here changes a
default (A17) or retires a path (XJ).
"""

import argparse
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PLAN_VERSION = 1
REPO = Path(__file__).resolve().parents[2]
DATABASE = REPO / "references" / "fwm_experiments" / "database.json"

# ⟦AI⟧ Tolerances and time limit proposed by Claude Duet for A16; not a user decision.
PLAN = {
    "version": PLAN_VERSION,
    "replaced_mode": "FWM seeded NF: 'Effective inverse' (Jasperse) against 'Microscopic beta' (A14)",
    "gain_sources": {
        "effective": "product lumped atomic-medium power gains of the solved row",
        "beta": "beta own coherent power gains at the selected point (Uniform A12, Thermal A13)",
        "reference": "comparison data per point, with its own plane",
    },
    "beams": ("probe", "conjugate"),
    "rf_range_hz": [1e6],
    "detection_plane": "detector: after-cell transmission x QE per arm, flat unit response, "
                       "no electronics",
    "tolerances": {"gain_rtol": 0.10, "nf_db_atol": 0.5,
                   "limit_conjugate_gain_max": 0.01, "limit_nf_db_min": -0.05},
    "runtime_limit_s": {"solve": 120.0, "readout": 60.0},
    "verdicts": ("WITHIN_TOLERANCE", "OUTSIDE_TOLERANCE", "UNVERIFIED", "REFUSED"),
    "scope": "A16 comparison card for A4; a pass here does not switch a default.",
}


@dataclass(frozen=True)
class CheckPoint:
    point_id: str
    label: str
    preset: str
    overrides: dict = field(default_factory=dict)
    select: str = "fixed"            # "fixed", "gain_peak", "equal_measured_gain"
    expectation: str = "reference"   # "reference" or "limit"
    reference: str | None = None     # "sim_2025_fig3a" or "measured_20261013"
    missing: tuple = ()


CHECK_POINTS = (
    CheckPoint("sim_gold", "Sim Gold Reference", "Sim Gold Reference",
               reference="sim_2025_fig3a",
               missing=("exact analysis frequency of the -7.8 dB value",
                        "detection plane of the reported gains",
                        "cell temperature (model 107 °C OD-based; sensor 121 °C)",
                        "crossing angle is approximate (0.32°)")),
    CheckPoint("resonance", "Gain peak of the Sim Gold curve", "Sim Gold Reference",
               select="gain_peak",
               missing=("measured gains at this detuning", "measured noise at this detuning")),
    CheckPoint("absorption_wing", "Absorption wing (+300 MHz)", "Sim Gold Reference",
               overrides={"tpd": 300.0}, expectation="limit",
               missing=("measured gains and noise in the wing",)),
    CheckPoint("low_power", "Low pump power (1 mW)", "Sim Gold Reference",
               overrides={"pump_mw": 1.0}, expectation="limit",
               missing=("measured gains and noise at low pump power",)),
    CheckPoint("equal_gain", "Equal measured gains (2026-10-13)", "2026-10-13 experiment",
               select="equal_measured_gain", reference="measured_20261013",
               missing=("measured noise at this detuning",
                        "measured ratios use the pump-off detector reference, "
                        "not the atomic-medium plane")),
)


def sim_2025_fig3a():
    """Reported results of Sim et al. 2025 Fig. 3(a) from the literature database."""
    data = json.loads(DATABASE.read_text(encoding="utf-8"))
    paper = next(p for p in data["papers"] if p["paper_id"] == "sim_2025_scirep")
    experiment = next(e for e in paper["experiments"] if e["experiment_id"] == "fig3a_rb85_best_ids")
    results = {q["quantity"]: q for q in experiment["results"]}
    return {
        "source": "references/fwm_experiments/database.json sim_2025_scirep/fig3a_rb85_best_ids",
        "G_s": float(results["probe_output_seed_ratio"]["value"]),
        "G_c": float(results["conjugate_output_seed_ratio"]["value"]),
        "NF_dB": float(results["squeezing_measured"]["value"]),
        "plane": {"gains": "output/seed power ratio; window and detector reference unspecified",
                  "noise": "measured direct IDS; analysis frequency interval not reported"},
        "total_detection_loss_pct": float(results["total_detection_loss"]["value"]),
        # Conditions a pass would need; each missing one keeps the quantity UNVERIFIED.
        "unverifiable": {
            "G_s": "gain plane (window, detector reference) not reported",
            "G_c": "gain plane (window, detector reference) not reported",
            "NF_dB": "analysis frequency not reported; reported loss 13.5% is not the model's "
                     "after-cell transmission x QE",
        },
    }


def equal_measured_gain_point():
    """EOM point of the 2026-10-13 measurement with the closest probe and conjugate ratios.

    Only points with both ratios above 5 are eligible (a small-gain tie is not
    an equal-gain test). Ties go to the higher probe ratio.
    """
    from gabes import fwm_measured_gain

    obs = fwm_measured_gain.observations()
    probe, conjugate = obs["probe_ratio"], obs["conjugate_ratio"]
    eligible = (probe > 5) & (conjugate > 5)
    score = np.where(eligible, np.abs(np.log(probe/conjugate)), np.inf)
    i = int(np.lexsort((-probe, score))[0])
    eom = float(obs["eom_MHz"][i])
    return {"source": f"gabes.fwm_measured_gain {fwm_measured_gain.MODEL_ID}",
            "eom_MHz": eom,
            "tpd": float(fwm_measured_gain.internal_delta_mhz_from_eom(eom)),
            "G_s": float(probe[i]), "G_c": float(conjugate[i]), "NF_dB": None,
            "plane": {"gains": "output voltage over the pump-off seed reference (detector)",
                      "noise": "not measured"},
            "unverifiable": {
                "G_s": "pump-off detector reference ratio, not the atomic-medium power gain",
                "G_c": "pump-off detector reference ratio, not the atomic-medium power gain"}}


def _verdict(model, reference, tolerances):
    """Compare one model record with reference data; missing data never passes."""
    if not model.get("available"):
        return {"verdict": "REFUSED", "reasons": model.get("reasons") or [model.get("status")]}
    checks, missing = {}, []
    unverifiable = reference.get("unverifiable") or {}
    for key in ("G_s", "G_c", "NF_dB"):
        ref = reference.get(key)
        if ref is None:
            missing.append(f"{key}: no comparison data")
            continue
        if key == "NF_dB":
            diff = model[key]-ref
            check = {"model": model[key], "reference": ref, "difference_dB": diff,
                     "passed": bool(abs(diff) <= tolerances["nf_db_atol"])}
        else:
            diff = abs(model[key]-ref)/abs(ref)
            check = {"model": model[key], "reference": ref, "relative_difference": diff,
                     "passed": bool(diff <= tolerances["gain_rtol"])}
        if key in unverifiable:
            # The difference is shown; a missing condition keeps it out of the verdict.
            check["passed"] = None
            check["unverified_because"] = unverifiable[key]
            missing.append(f"{key}: {unverifiable[key]}")
        checks[key] = check
    judged = [item["passed"] for item in checks.values() if item["passed"] is not None]
    if not judged:
        return {"verdict": "UNVERIFIED", "missing": missing, "checks": checks}
    return {"verdict": "WITHIN_TOLERANCE" if all(judged) else "OUTSIDE_TOLERANCE",
            "checks": checks, "missing": missing}


def _limit_verdict(model, tolerances):
    """Absorption wing and low power: no conjugate and no sub-SQL noise expected."""
    if not model.get("available"):
        return {"verdict": "REFUSED", "reasons": model.get("reasons") or [model.get("status")]}
    checks = {
        "G_c": {"model": model["G_c"], "maximum": tolerances["limit_conjugate_gain_max"],
                "passed": bool(model["G_c"] <= tolerances["limit_conjugate_gain_max"])},
        "NF_dB": {"model": model["NF_dB"], "minimum": tolerances["limit_nf_db_min"],
                  "passed": bool(model["NF_dB"] >= tolerances["limit_nf_db_min"])},
    }
    passed = all(item["passed"] for item in checks.values())
    return {"verdict": "WITHIN_TOLERANCE" if passed else "OUTSIDE_TOLERANCE", "checks": checks,
            "expectation": "loss-only limit: conjugate gain near zero, NF not below the SQL"}


def _preset(scheme, name):
    return dict(next(p.values for p in scheme.presets() if p.name == name))


def _effective_record(selected, rf_hz):
    point = selected["noise_operating_point"]
    gains = selected["gain_operating_point"]
    return {"model": point["model"], "available": bool(point["available"]),
            "status": "AVAILABLE" if point["available"] else point.get("unavailable_reason"),
            "G_s": float(gains["G_s"]), "G_c": float(gains["G_c"]),
            "NF_dB": float(point["NF_dB"]), "gain_basis": gains["gain_basis"],
            "rf_hz": "effective inverse is RF-independent at the declared detector plane",
            "plane": "detector after after-cell transmission x QE (effective inverse)",
            "requested_rf_hz": list(rf_hz)}


def _beta_record(beta):
    record = {"model": beta["model_id"], "option": beta["option"], "available": beta["available"],
              "status": beta["status"], "reasons": beta["reasons"],
              "geometry": beta["geometry"], "exclusions": sorted(beta["exclusions"]),
              "rf_hz": beta["rf"]["detector_rf_hz"],
              "plane": beta["contract"]["detection"]["plane"]}
    if beta["available"]:
        record.update(G_s=beta["probe_power_gain"], G_c=beta["conjugate_power_gain"],
                      NF_dB=beta["NF_dB"])
    return record


def evaluate_point(scheme, point, *, options=("Uniform", "Thermal"), collinear=False,
                   plan=PLAN, compute=None):
    """Solve one check point once and compare the effective inverse and beta options."""
    from gabes.schemes.fwm import readout as R

    compute = compute or scheme.compute
    params = dict(_preset(scheme, point.preset), **point.overrides)
    if collinear:
        params["seeded_angle_deg"] = 0.0
    reference = None
    if point.reference == "sim_2025_fig3a":
        reference = sim_2025_fig3a()
    elif point.reference == "measured_20261013" or point.select == "equal_measured_gain":
        reference = equal_measured_gain_point()
        params["tpd"] = reference["tpd"]
    params["experimental_gain_calibration"] = False
    params["seeded_gain_model"] = "lumped_legacy"     # both noise options start from these gains
    started = time.perf_counter()
    raw = compute(params)
    solve_s = time.perf_counter()-started
    if point.select == "gain_peak":
        selected = R.seeded_operating_readout(raw, params)
        params["tpd"] = float(selected["gain_peak"]["two_photon_detuning_mhz"])
    started = time.perf_counter()
    effective = _effective_record(R.seeded_operating_readout(raw, params), PLAN["rf_range_hz"])
    effective["readout_s"] = time.perf_counter()-started
    models = {"effective": effective}
    for option in options:
        started = time.perf_counter()
        beta = R.microscopic_beta_readout(raw, params, option=option,
                                          rf_hz=tuple(plan["rf_range_hz"]))
        models[f"beta_{option.lower()}"] = dict(_beta_record(beta),
                                                readout_s=time.perf_counter()-started)
    tolerances = plan["tolerances"]
    comparisons = {}
    for name, model in models.items():
        if point.expectation == "limit":
            comparisons[name] = _limit_verdict(model, tolerances)
        elif reference is not None:
            comparisons[name] = _verdict(model, reference, tolerances)
        elif model.get("available"):
            comparisons[name] = {"verdict": "UNVERIFIED", "missing": ["no comparison data"]}
        else:
            comparisons[name] = {"verdict": "REFUSED",
                                 "reasons": model.get("reasons") or [model.get("status")]}
        if name != "effective" and model.get("available") and effective["available"]:
            comparisons[name]["beta_minus_effective"] = {
                "G_s": model["G_s"]-effective["G_s"], "G_c": model["G_c"]-effective["G_c"],
                "NF_dB": model["NF_dB"]-effective["NF_dB"]}
    limits = plan["runtime_limit_s"]
    timing = {"solve_s": solve_s, "solve_within_limit": solve_s <= limits["solve"],
              "readouts_within_limit": all(m["readout_s"] <= limits["readout"]
                                           for m in models.values())}
    return {"point_id": point.point_id + ("_collinear" if collinear else ""),
            "label": point.label + (" — collinear counterpart" if collinear else ""),
            "condition": ("collinear counterpart: a different condition, not evidence for "
                          "the reference point" if collinear else "reference condition"),
            "preset": point.preset, "overrides": dict(point.overrides),
            "two_photon_detuning_mhz": float(params["tpd"]),
            "pump_seed_angle_deg": float(params["seeded_angle_deg"]),
            "selection_rule": point.select, "expectation": point.expectation,
            "reference": reference,
            "missing_conditions": list(point.missing) + (
                ["the collinear counterpart is not the measured geometry"] if collinear else []),
            "models": models, "comparisons": comparisons, "timing": timing}


def run(point_ids=None, *, options=("Uniform", "Thermal"), collinear_counterpart=False,
        scheme=None, compute=None):
    """The plan, then one record per check point (and its collinear counterpart if asked)."""
    from gabes.schemes import fwm

    scheme = scheme or fwm.FWMScheme()
    wanted = [p for p in CHECK_POINTS if point_ids is None or p.point_id in point_ids]
    unknown = set(point_ids or ()) - {p.point_id for p in CHECK_POINTS}
    if unknown:
        raise ValueError(f"unknown check points: {sorted(unknown)}")
    records = []
    for point in wanted:
        records.append(evaluate_point(scheme, point, options=options, compute=compute))
        if collinear_counterpart:
            records.append(evaluate_point(scheme, point, options=options, collinear=True,
                                          compute=compute))
    counts = {}
    for record in records:
        for comparison in record["comparisons"].values():
            counts[comparison["verdict"]] = counts.get(comparison["verdict"], 0)+1
    return {"plan": PLAN, "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "points": records, "verdict_counts": counts,
            "note": "UNVERIFIED and REFUSED are not passes; no default changes here."}


def markdown(report):
    lines = ["# β validation card (A16)", "",
             f"Plan v{report['plan']['version']}: {report['plan']['replaced_mode']}. "
             f"RF {report['plan']['rf_range_hz']} Hz, plane: {report['plan']['detection_plane']}.",
             "", "| Point | Model | G_s | G_c | NF [dB] | Verdict | Missing or reason |",
             "|---|---|---|---|---|---|---|"]
    fmt = lambda value: "—" if value is None else f"{value:.4g}"
    for record in report["points"]:
        if record["reference"] is not None:
            ref = record["reference"]
            lines.append(f"| {record['label']} | reference | {fmt(ref.get('G_s'))} | "
                         f"{fmt(ref.get('G_c'))} | {fmt(ref.get('NF_dB'))} | — | "
                         f"{ref['source']} |")
        for name, model in record["models"].items():
            comparison = record["comparisons"][name]
            note = "; ".join(comparison.get("reasons") or comparison.get("missing") or [])
            lines.append(f"| {record['label']} | {name} | {fmt(model.get('G_s'))} | "
                         f"{fmt(model.get('G_c'))} | {fmt(model.get('NF_dB'))} | "
                         f"{comparison['verdict']} | {note} |")
        if record["missing_conditions"]:
            lines.append(f"| {record['label']} | missing conditions | | | | | "
                         f"{'; '.join(record['missing_conditions'])} |")
    lines += ["", "UNVERIFIED and REFUSED are not passes.", ""]
    return "\n".join(lines)


def _json_default(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (set, tuple)):
        return list(value)
    raise TypeError(type(value).__name__)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--points", nargs="+", default=None,
                        choices=[p.point_id for p in CHECK_POINTS])
    parser.add_argument("--options", nargs="+", default=["Uniform", "Thermal"],
                        choices=["Uniform", "Thermal"])
    parser.add_argument("--collinear-counterpart", action="store_true")
    parser.add_argument("--out", type=Path, default=None,
                        help="output folder (default runs/squeezing/beta_validation/<UTC stamp>)")
    args = parser.parse_args(argv)
    report = run(args.points, options=tuple(args.options),
                 collinear_counterpart=args.collinear_counterpart)
    out = args.out or (REPO / "runs" / "squeezing" / "beta_validation"
                       / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "beta_validation.json").write_text(
        json.dumps(report, indent=1, default=_json_default, allow_nan=True), encoding="utf-8")
    (out / "beta_validation.md").write_text(markdown(report), encoding="utf-8")
    print(markdown(report))
    print(f"written: {out}")
    return report


if __name__ == "__main__":
    main()
