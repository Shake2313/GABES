"""A14: the opt-in microscopic (beta) option of the noise-channel selector.

Default unchanged; the chosen model, its RF axis, geometry and exclusions are
saved with the result; a refused beta point is never replaced by another model.
"""
import json

import numpy as np
import pytest

from gabes.fwm_quantum.readout import (
    inputs_from_beta_contract, selected_point_detection, selected_point_thermal_detection)
from gabes.quantum.contracts import AnalysisFrequencyAxis
from gabes.schemes import fwm
from gabes.schemes.fwm import readout as R
from gabes_ui.export import build_export_payload
from sabes import bridge

BETA = fwm.NOISE_CHANNEL_BETA


@pytest.fixture(scope="module")
def product():
    scheme = fwm.FWMScheme()
    params = dict(scheme.defaults(), seeded_gain_model=fwm.SEEDED_GAIN_LUMPED)
    return scheme, params, scheme.compute(params)


@pytest.fixture(scope="module")
def collinear(product):
    scheme, params, _ = product
    params = dict(params, seeded_angle_deg=0.0)
    return scheme, params, scheme.compute(params)


def _detector(params):
    return R._beta_detector(params, AnalysisFrequencyAxis.from_hz(np.array(R.BETA_RF_HZ)))


def test_default_unchanged_and_selector_is_not_a_solve_input(product):
    scheme, params, raw = product
    assert params["noise_channel"] == fwm.NOISE_CHANNEL_EFFECTIVE
    assert params["beta_option"] == fwm.BETA_OPTION_UNIFORM
    keys = scheme.solve_param_keys(params)
    assert "noise_channel" not in keys and "beta_option" not in keys
    spec = next(s for s in scheme.param_schema() if s.name == "beta_option")
    assert spec.recompute is False and spec.choices == fwm.BETA_OPTIONS
    assert spec.visible_if["noise_channel"] == BETA
    plain = R.seeded_operating_readout(raw, {k: v for k, v in params.items()
                                             if k not in ("noise_channel", "beta_option")})
    default = R.seeded_operating_readout(raw, params)
    assert "microscopic_beta" not in default
    assert default["noise_operating_point"]["NF"] == plain["noise_operating_point"]["NF"]
    assert default["noise_channel_selection"]["displayed_model"] == fwm.NOISE_EXPERIMENTAL_JASPERSE


def test_unknown_options_are_rejected(product):
    scheme, params, raw = product
    with pytest.raises(ValueError, match="beta option"):
        scheme.normalize_params(dict(params, beta_option="Auto"))
    with pytest.raises(ValueError, match="beta option"):
        R.seeded_operating_readout(raw, dict(params, noise_channel=BETA, beta_option="Auto"))
    with pytest.raises(ValueError, match="beta option"):
        R.microscopic_beta_readout(raw, params, option="Auto")


@pytest.mark.parametrize("option,status", [(fwm.BETA_OPTION_UNIFORM, "UNSUPPORTED_INPUTS"),
                                           (fwm.BETA_OPTION_THERMAL, "GEOMETRY_NOT_CLOSED")])
def test_noncollinear_default_refuses_without_a_substitute(product, option, status):
    scheme, params, raw = product
    assert params["seeded_angle_deg"] != 0
    effective = scheme.observables(raw, params, include_figures=False)
    view = scheme.observables(raw, dict(params, noise_channel=BETA, beta_option=option),
                              include_figures=False)
    beta = view["microscopic_beta"]
    point = view["noise_operating_point"]
    assert beta["available"] is False and beta["status"] == status and beta["reasons"]
    assert point["available"] is False and np.isnan(point["NF"]) and np.isnan(point["input_G_s"])
    assert point["unavailable_reason"] == status and point["model"] == fwm.NOISE_MICROSCOPIC_BETA
    assert view["metrics"][0]["value"] == "unavailable"
    assert beta["geometry"]["pump_seed_angle_deg"] == params["seeded_angle_deg"]
    assert beta["geometry"]["status"] in ("unsupported", "not closed")
    assert beta["fallback_policy"] == R.BETA_FALLBACK_POLICY
    assert view["effective_noise_operating_point"]["NF"] == effective["noise_operating_point"]["NF"]
    assert view["gain_operating_point"] == effective["gain_operating_point"]


@pytest.mark.parametrize("option", fwm.BETA_OPTIONS)
def test_collinear_point_is_the_direct_beta_solve(collinear, option):
    scheme, params, raw = collinear
    selected = R.seeded_operating_readout(raw, dict(params, noise_channel=BETA, beta_option=option))
    beta = selected["microscopic_beta"]
    contract = R.microscopic_beta_contract(raw, params, R.BETA_RF_HZ)
    inputs = inputs_from_beta_contract(contract)
    if option == fwm.BETA_OPTION_UNIFORM:
        direct = selected_point_detection(inputs, _detector(params))
    else:
        direct = selected_point_thermal_detection(inputs, _detector(params),
                                                  temperature_K=float(raw["temperature_K"]))
    assert direct["available"] and beta["available"]
    point = selected["noise_operating_point"]
    assert point["NF_dB"] == direct["detection"]["quantum_db"][0] == beta["NF_dB"]
    assert point["NF"] == direct["detection"]["quantum_ratio"][0]
    assert point["input_G_s"] == direct["probe_power_gain"]
    assert point["input_G_c"] == direct["conjugate_power_gain"]
    assert point["noise_source"]["model_id"] == R.BETA_MODEL_IDS[option]
    assert beta["rf"]["detector_rf_hz"] == list(R.BETA_RF_HZ)
    assert sorted(beta["rf"]["signed_axis_rad_s"]) == pytest.approx([-2e6*np.pi, 0.0, 2e6*np.pi])
    assert beta["exclusions"] == {}
    curve = selected["displayed_noise_curve"]
    assert np.all(np.isnan(curve["NF"])) and set(curve["status"]) == {R.BETA_POINT_ONLY}
    record = selected["noise_channel_selection"]
    assert record["beta_option"] == option and record["beta_model_id"] == R.BETA_MODEL_IDS[option]


@pytest.mark.parametrize("option", fwm.BETA_OPTIONS)
@pytest.mark.parametrize("change,key", [({"jasperse_loss_pct": 5.0}, "jasperse_common_loss"),
                                        ({"seed_classical_rin_scaled": 1.0}, "seed_classical_rin")])
def test_other_unsupported_controls_refuse_each_option(collinear, option, change, key):
    scheme, params, raw = collinear
    beta = R.microscopic_beta_readout(raw, dict(params, **change), option=option)
    assert beta["available"] is False and beta["status"] == "UNSUPPORTED_INPUTS"
    assert key in beta["reasons"] and key in beta["exclusions"]
    assert "NF" not in beta


def test_phase_scan_is_excluded(collinear):
    scheme, params, raw = collinear
    view = scheme.observables(raw, dict(params, noise_channel=BETA,
                                        squeezing_view=fwm.SQUEEZING_QUADRATURE_PHASE),
                              include_figures=False)
    scan = view["quadrature_phase_scan"]
    assert scan["available"] is False and scan["status"] == fwm.NO_PHASE_COVARIANCE_BETA
    assert np.all(np.isnan(scan["noise_a_db"]))


def test_table_and_export_carry_the_saved_choice(collinear):
    scheme, params, raw = collinear
    chosen = dict(params, noise_channel=BETA, beta_option=fwm.BETA_OPTION_THERMAL)
    view = scheme.observables(raw, chosen, include_figures=False)
    text = "".join(t["markdown"] for t in view["tables"])
    assert "| Noise channel | Microscopic beta |" in text and "| β option | Thermal" in text
    payload = build_export_payload(
        scheme=scheme, raw=raw, params=chosen, view=view, plot_payloads=[],
        comparison_payload=None, cache_version=scheme.cache_version,
        readout_cache_version="beta-selector-test")
    back = json.loads(json.dumps(payload, allow_nan=False))["view"]
    beta = back["microscopic_beta"]
    assert beta["option"] == fwm.BETA_OPTION_THERMAL
    assert beta["model_id"] == R.BETA_MODEL_IDS[fwm.BETA_OPTION_THERMAL]
    assert {"rf", "geometry", "exclusions", "contract", "fallback_policy"} <= set(beta)
    assert back["noise_channel_selection"]["beta_option"] == fwm.BETA_OPTION_THERMAL
    assert back["noise_source"]["model_id"] == beta["model_id"]


def test_sabes_evidence_reports_beta_and_no_common_loss(product):
    scheme, params, raw = product
    base = bridge.run(solve=False)
    chosen = dict(base.params, noise_channel=BETA)
    view = scheme.observables(raw, chosen, include_figures=False)
    result = bridge.SabesResult(base.settings, base.chain, base.geometry, chosen, raw, view)
    noise = result.readout_evidence["noise"]
    assert noise["noise_channel"] == BETA
    assert noise["status"] == "MICROSCOPIC_BETA_UNAVAILABLE"
    assert noise["common_cell_loss_pct"] is None
    assert noise["microscopic_beta"]["option"] == fwm.BETA_OPTION_UNIFORM
    assert noise["microscopic_beta"]["fallback_policy"] == R.BETA_FALLBACK_POLICY
