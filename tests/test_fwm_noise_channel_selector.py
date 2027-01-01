"""A08: the opt-in noise-channel selector and its state through view, export and SABES."""
import json

import numpy as np
import pytest

from gabes import fwm_experiment_noise as fen
from gabes import observables
from gabes.schemes import fwm
from gabes.schemes.fwm import readout as R
from gabes_ui.export import to_json_primitive
from sabes import bridge

MATCHED = fwm.NOISE_CHANNEL_MATCHED


@pytest.fixture(scope="module")
def product():
    scheme = fwm.FWMScheme()
    params = dict(scheme.defaults(), seeded_gain_model=fwm.SEEDED_GAIN_LUMPED)
    return scheme, params, scheme.compute(params)


def test_default_is_the_effective_inverse_and_not_a_solve_input(product):
    scheme, params, raw = product
    assert params["noise_channel"] == fwm.NOISE_CHANNEL_EFFECTIVE
    assert "noise_channel" not in scheme.solve_param_keys(params)
    spec = next(s for s in scheme.param_schema() if s.name == "noise_channel")
    assert spec.recompute is False and spec.choices == fwm.NOISE_CHANNELS
    plain = R.seeded_operating_readout(raw, {k: v for k, v in params.items() if k != "noise_channel"})
    explicit = R.seeded_operating_readout(raw, params)
    assert explicit["noise_channel_selection"]["selected"] == fwm.NOISE_CHANNEL_EFFECTIVE
    assert explicit["noise_operating_point"]["NF"] == plain["noise_operating_point"]["NF"]
    assert "displayed_noise_curve" not in explicit and explicit["phase_readout_input"] is not None


def test_saved_settings_without_or_with_retired_keys_keep_their_behaviour(product):
    scheme, params, raw = product
    old = {k: v for k, v in params.items() if k != "noise_channel"}
    migrated = scheme.migrate_default_params(dict(old, noise_model="Passive L1"))
    assert "noise_model" not in migrated and "noise_channel" not in migrated
    with pytest.raises(ValueError, match="noise channel"):
        scheme.normalize_params(dict(params, noise_channel="Auto"))
    with pytest.raises(ValueError, match="noise channel"):
        R.seeded_operating_readout(raw, dict(params, noise_channel="Auto"))


def test_matched_selection_shows_only_the_matched_channel(product):
    scheme, params, raw = product
    effective = scheme.observables(raw, params, include_figures=False)
    view = scheme.observables(raw, dict(params, noise_channel=MATCHED), include_figures=False)
    point = view["noise_operating_point"]
    assert view["noise_channel_selection"]["selected"] == MATCHED
    assert view["noise_model"] == fwm.NOISE_MATCHED_CHANNEL
    assert point["available"] is False and np.isnan(point["NF"])
    assert point["unavailable_reason"] == view["matched_noise_channel"]["reason"]
    assert view["metrics"][0]["value"] == "unavailable"
    assert view["metrics"][0]["numeric_value"] is None
    # The effective estimate is kept, labelled, and not displayed as the NF.
    assert view["effective_noise_operating_point"]["NF"] == effective["noise_operating_point"]["NF"]
    assert "| Noise channel | Matched channel |" in view["tables"][0]["markdown"] + \
        view["tables"][1]["markdown"]
    # Gains do not depend on the noise selection.
    assert view["gain_operating_point"] == effective["gain_operating_point"]


def test_phase_scan_is_excluded_without_phase_covariance(product):
    scheme, params, raw = product
    phase = dict(params, squeezing_view=fwm.SQUEEZING_QUADRATURE_PHASE)
    effective = scheme.observables(raw, phase, include_figures=False)["quadrature_phase_scan"]
    matched = scheme.observables(raw, dict(phase, noise_channel=MATCHED),
                                 include_figures=False)["quadrature_phase_scan"]
    assert effective["status"] != fwm.NO_PHASE_COVARIANCE
    assert matched["available"] is False and matched["status"] == fwm.NO_PHASE_COVARIANCE
    assert np.all(np.isnan(matched["noise_a_db"])) and np.all(np.isnan(matched["noise_b_db"]))
    assert set(effective) <= set(matched)


def test_export_payload_carries_the_selection_strictly(product):
    scheme, params, raw = product
    view = scheme.observables(raw, dict(params, noise_channel=MATCHED), include_figures=False)
    payload = {key: to_json_primitive(view[key]) for key in (
        "noise_channel_selection", "matched_noise_channel", "effective_noise_operating_point",
        "noise_operating_point")}
    text = json.dumps(payload, allow_nan=False)
    back = json.loads(text)
    assert back["noise_channel_selection"]["selected"] == MATCHED
    assert back["noise_operating_point"]["noise_source"]["model_id"] == fen.PASSIVE_MODEL_ID


def test_sabes_evidence_reports_the_selected_channel_and_applies_loss_once(product):
    scheme, params, raw = product
    base = bridge.run(solve=False)
    matched_params = dict(base.params, noise_channel=MATCHED)
    view = scheme.observables(raw, matched_params, include_figures=False)
    result = bridge.SabesResult(base.settings, base.chain, base.geometry, matched_params, raw, view)
    noise = result.readout_evidence["noise"]
    assert noise["noise_channel"] == MATCHED
    assert noise["status"] == "UNAVAILABLE_AT_SELECTED_DETUNING"
    assert noise["common_cell_loss_pct"] is None
    plain_view = scheme.observables(raw, base.params, include_figures=False)
    plain = bridge.SabesResult(base.settings, base.chain, base.geometry, base.params, raw,
                               plain_view).readout_evidence["noise"]
    assert plain["noise_channel"] == fwm.NOISE_CHANNEL_EFFECTIVE
    assert plain["status"].startswith("EFFECTIVE_JASPERSE")


def test_available_matched_channel_feeds_point_metric_and_curve(product):
    """Solved row with an eligible (synthetic) drift: one value everywhere."""
    scheme, params, _ = product
    inputs = scheme._seeded_compute_inputs(dict(params))
    center = fwm.branch_center_GHz(inputs["D_GHz"], -1)
    inputs.update(scan_min=center + .009, scan_max=center + .011, coarse_points=3)
    raw = dict(fwm.compute_spectrum(**inputs))
    index = 1
    omega_p = float(raw["omega_probe_rad_s"][index])
    omega_c = float(raw["omega_conjugate_rad_s"][index])
    area_p = float(observables.gaussian_mode_area(raw["w_probe_m"]))
    snapshot = dict(raw["propagation_snapshot"])
    area_c = area_p * float(snapshot.get("conjugate_power_ratio", 1.0))
    flux = np.array([[-20. + 30j, 150. - 60j], [150. + 60j, -8. - 30j]])
    q = observables.photon_flux_mode_matrix(omega_p, omega_c, area_p, area_c)
    drift = np.array(snapshot["drift_per_m"], complex)
    drift[index] = q @ flux @ np.linalg.inv(q)
    snapshot["drift_per_m"] = drift
    raw["propagation_snapshot"] = snapshot
    tpd = float((raw["probe_axis_GHz"][index] - raw["raman_center_minus_GHz"]) * 1e3)
    p = dict(params, tpd=tpd, noise_channel=MATCHED)
    selected = R.seeded_operating_readout(raw, p)
    matched = selected["matched_noise_channel"]
    if not matched["available"]:
        pytest.skip(f"operating point is not the solved row here: {matched['reason']}")
    point = selected["noise_operating_point"]
    assert point["NF"] == matched["NF"] and point["model"] == fwm.NOISE_MATCHED_CHANNEL
    curve = selected["displayed_noise_curve"]
    assert np.all(np.isnan(curve["NF"])) and set(curve["status"]) == {R.MATCHED_POINT_ONLY}
