"""A16: the gabes_lab comparison card of the effective inverse and the beta options."""
import json
import math

import numpy as np
import pytest

from gabes import fwm_measured_gain
from gabes_lab.tools import beta_validation as BV

TOL = BV.PLAN["tolerances"]


def test_plan_is_fixed_before_any_run():
    plan = BV.PLAN
    for key in ("replaced_mode", "gain_sources", "beams", "rf_range_hz", "detection_plane",
                "tolerances", "runtime_limit_s"):
        assert plan[key]
    assert plan["beams"] == ("probe", "conjugate")
    assert {p.point_id for p in BV.CHECK_POINTS} == {
        "sim_gold", "resonance", "absorption_wing", "low_power", "equal_gain"}
    assert all(p.missing for p in BV.CHECK_POINTS)


def test_reference_data_come_from_their_sources():
    sim = BV.sim_2025_fig3a()
    assert (sim["G_s"], sim["G_c"], sim["NF_dB"]) == (13.875, 13.625, -7.8)
    assert set(sim["unverifiable"]) == {"G_s", "G_c", "NF_dB"}
    equal = BV.equal_measured_gain_point()
    obs = fwm_measured_gain.observations()
    ratio = np.abs(np.log(obs["probe_ratio"]/obs["conjugate_ratio"]))
    eligible = (obs["probe_ratio"] > 5) & (obs["conjugate_ratio"] > 5)
    assert equal["G_s"] > 5 and equal["G_c"] > 5
    assert math.isclose(abs(math.log(equal["G_s"]/equal["G_c"])), ratio[eligible].min())
    assert equal["tpd"] == fwm_measured_gain.internal_delta_mhz_from_eom(equal["eom_MHz"])
    assert equal["NF_dB"] is None


def test_missing_or_unverifiable_data_never_pass():
    model = {"available": True, "G_s": 10.0, "G_c": 9.0, "NF_dB": -3.0}
    nothing = BV._verdict(model, {"G_s": None, "G_c": None, "NF_dB": None}, TOL)
    assert nothing["verdict"] == "UNVERIFIED" and len(nothing["missing"]) == 3
    blocked = BV._verdict(model, {"G_s": 10.0, "G_c": 9.0, "NF_dB": -3.0,
                                  "unverifiable": {"G_s": "plane", "G_c": "plane",
                                                   "NF_dB": "rf"}}, TOL)
    assert blocked["verdict"] == "UNVERIFIED"
    assert blocked["checks"]["G_s"]["relative_difference"] == 0.0
    assert blocked["checks"]["G_s"]["passed"] is None
    partial = BV._verdict(model, {"G_s": 10.0, "G_c": 9.0, "NF_dB": -9.0,
                                  "unverifiable": {"G_s": "plane", "G_c": "plane"}}, TOL)
    assert partial["verdict"] == "OUTSIDE_TOLERANCE"
    full = BV._verdict(model, {"G_s": 10.5, "G_c": 9.5, "NF_dB": -3.2}, TOL)
    assert full["verdict"] == "WITHIN_TOLERANCE" and not full["missing"]


def test_refused_models_are_reported_with_reasons_and_never_pass():
    refused = {"available": False, "status": "GEOMETRY_NOT_CLOSED", "reasons": ["x"]}
    assert BV._verdict(refused, {"G_s": 1.0}, TOL) == {"verdict": "REFUSED", "reasons": ["x"]}
    assert BV._limit_verdict(refused, TOL)["verdict"] == "REFUSED"
    limit = BV._limit_verdict({"available": True, "G_c": 0.02, "NF_dB": 0.0}, TOL)
    assert limit["verdict"] == "OUTSIDE_TOLERANCE"
    assert BV._limit_verdict({"available": True, "G_c": 0.0, "NF_dB": 0.0}, TOL)["verdict"] == \
        "WITHIN_TOLERANCE"


def test_unknown_points_are_rejected():
    with pytest.raises(ValueError, match="unknown check points"):
        BV.run(["nowhere"])


@pytest.fixture(scope="module")
def low_power_card():
    return BV.run(["low_power"], collinear_counterpart=True)


def test_same_solve_feeds_every_model_and_states_missing_conditions(low_power_card):
    reference, collinear = low_power_card["points"]
    assert reference["condition"] == "reference condition"
    assert collinear["condition"].startswith("collinear counterpart")
    assert "the collinear counterpart is not the measured geometry" in collinear["missing_conditions"]
    for record in (reference, collinear):
        assert set(record["models"]) == {"effective", "beta_uniform", "beta_thermal"}
        assert record["timing"]["solve_s"] > 0
        for name, model in record["models"].items():
            assert model["readout_s"] >= 0
            verdict = record["comparisons"][name]["verdict"]
            assert verdict in BV.PLAN["verdicts"]
            if not model["available"]:
                assert verdict == "REFUSED" and record["comparisons"][name]["reasons"]
    # The product default angle refuses both beta options; nothing is substituted.
    assert reference["models"]["beta_uniform"]["status"] == "UNSUPPORTED_INPUTS"
    assert reference["models"]["beta_thermal"]["status"] == "GEOMETRY_NOT_CLOSED"
    uniform = collinear["models"]["beta_uniform"]
    assert uniform["available"] and uniform["rf_hz"] == BV.PLAN["rf_range_hz"]
    assert "beta_minus_effective" in collinear["comparisons"]["beta_uniform"]


def test_card_text_and_json(low_power_card):
    text = BV.markdown(low_power_card)
    assert "UNVERIFIED and REFUSED are not passes." in text
    assert "collinear counterpart" in text
    blob = json.dumps(low_power_card, default=BV._json_default)
    assert json.loads(blob)["plan"]["version"] == BV.PLAN_VERSION
