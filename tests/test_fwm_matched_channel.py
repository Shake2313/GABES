"""A07: only the noise channel that matches the selected gain is linked.

The effective Jasperse inverse stays the displayed NF with its own model ID;
it never fills an unavailable matched channel.
"""
import json

import numpy as np
import pytest

from gabes import fwm_experiment_noise as fen
from gabes import fwm_gain_calibration as cal
from gabes import observables
from gabes.fwm_quantum import passive_noise as pn
from gabes.schemes import fwm
from gabes.schemes.fwm import readout as R


@pytest.fixture(scope="module")
def product():
    scheme = fwm.FWMScheme()
    params = dict(scheme.defaults(), seeded_gain_model=fwm.SEEDED_GAIN_LUMPED)
    return scheme, params, scheme.compute(params)


def _json(record):
    return json.loads(json.dumps(record, allow_nan=False))


def test_default_point_has_no_matched_channel_and_keeps_its_displayed_nf(product):
    scheme, params, raw = product
    out = R.seeded_operating_readout(raw, params)
    matched = out["matched_noise_channel"]
    assert matched["available"] is False and matched["gain_source"] == fen.GAIN_SOURCE_LUMPED
    assert matched["channel_id"] == fen.PASSIVE_MODEL_ID
    # Focused readout rows keep no propagation record: no row substitute is used.
    assert matched["reason"] == "UNAVAILABLE_NO_PROPAGATION_SNAPSHOT"
    assert matched["displayed_model"] == R.NOISE_EXPERIMENTAL_JASPERSE
    assert matched["displayed_is_matched_channel"] is False and "NF" not in matched
    assert np.isfinite(out["noise_operating_point"]["NF"])
    assert _json(matched) == matched


@pytest.mark.parametrize("model", cal.MODELS)
def test_calibrated_gains_have_no_channel_and_keep_their_calibration_scope(product, model):
    scheme, params, raw = product
    p = dict(params, experimental_gain_calibration=True, gain_calibration_model=model)
    out = R.seeded_operating_readout(raw, p)
    matched = out["matched_noise_channel"]
    calibration = out["experimental_gain_calibration"]
    if not calibration["applied"]:
        assert matched["gain_source"] == fen.GAIN_SOURCE_LUMPED
        return
    assert matched["gain_source"].startswith(fen.GAIN_SOURCE_CALIBRATED)
    assert matched["reason"] == R.CHANNEL_NONE_CALIBRATED and matched["channel_id"] is None
    assert matched["calibration"]["status"] == calibration["status"]
    assert matched["calibration"]["context_changed"] == calibration["context_changed"]
    assert _json(matched) == matched
    # Calibration (and its extrapolation) stays on in the displayed NF.
    assert out["noise_operating_point"]["noise_source"]["gain_source"] == matched["gain_source"]


def test_unit_refusals_for_zeeman_withheld_and_outside_axis():
    common = dict(probe_GHz=0.0, calibration=None)
    z = R.matched_noise_channel({}, {}, gain_source=fen.GAIN_SOURCE_ZEEMAN24, inside_axis=True,
                                input_gains=(2.0, 1.0), **common)
    assert z["reason"] == R.CHANNEL_NONE_ZEEMAN24 and z["channel_id"] is None
    w = R.matched_noise_channel({}, {}, gain_source=fen.GAIN_SOURCE_ZEEMAN24, inside_axis=True,
                                input_gains=(np.nan, 1.0), **common)
    assert w["reason"] == R.CHANNEL_WITHHELD_GAIN
    o = R.matched_noise_channel({}, {}, gain_source=fen.GAIN_SOURCE_LUMPED, inside_axis=False,
                                input_gains=(2.0, 1.0), **common)
    assert o["reason"] == fen.UNAVAILABLE_OUTSIDE_GAIN_AXIS
    c = R.matched_noise_channel({}, {}, gain_source=f"{fen.GAIN_SOURCE_CALIBRATED}:x",
                                inside_axis=True, input_gains=(2.0, 1.0), **common)
    assert c["reason"] == R.CHANNEL_NONE_CALIBRATED and c["calibration"] == {}
    for record in (z, w, o, c):
        assert record["available"] is False and "NF" not in record
        assert record["fallback_policy"] == R.CHANNEL_FALLBACK_POLICY


@pytest.fixture(scope="module")
def plus_50():
    scheme = fwm.FWMScheme()
    inputs = scheme._seeded_compute_inputs(dict(scheme.defaults()))
    center = fwm.branch_center_GHz(inputs["D_GHz"], -1)
    inputs.update(scan_min=center + .049, scan_max=center + .051, coarse_points=3)
    return fwm.compute_spectrum(**inputs)


def test_solved_production_row_is_refused_as_not_passive(plus_50):
    probe = float(plus_50["probe_axis_GHz"][1])
    matched = R.matched_noise_channel(plus_50, {}, gain_source=fen.GAIN_SOURCE_LUMPED,
                                      probe_GHz=probe, inside_axis=True, input_gains=(2.0, 1.0))
    assert matched["reason"] == "NOT_PASSIVE_VACUUM"
    assert "NONRECIPROCAL_COUPLING" in matched["passive_reasons"]
    between = R.matched_noise_channel(plus_50, {}, gain_source=fen.GAIN_SOURCE_LUMPED,
                                      probe_GHz=probe + 1e-4, inside_axis=True,
                                      input_gains=(2.0, 1.0))
    assert between["reason"] == "NOT_A_SOLVED_ROW"


def test_eligible_solved_row_links_the_ordered_passive_channel(plus_50):
    raw = dict(plus_50)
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
    probe = float(raw["probe_axis_GHz"][index])
    params = {"after_cell_eff_pct": 94.5, "qe_pct": 92.0, "jasperse_loss_pct": 20.0}
    matched = R.matched_noise_channel(raw, params, gain_source=fen.GAIN_SOURCE_LUMPED,
                                      probe_GHz=probe, inside_axis=True, input_gains=(2.0, 1.0))
    direct = fen.passive_bright_seed_readout(pn.production_row_passive_noise(raw, probe), raw,
                                             params)
    assert matched["available"] and matched["channel_id"] == fen.PASSIVE_MODEL_ID
    assert matched["NF"] == float(direct["NF"][0])
    assert matched["displayed_is_matched_channel"] is False
    assert _json(matched) == matched
