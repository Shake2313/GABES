"""Whole beams beside the FWM values on output (RT09; C23, C26)."""
import json

import numpy as np
import pytest

from gabes import beam_accuracy as ba
from sabes import beam_picture as picture
from sabes import beam_route, bridge
from sabes.apparatus import default_apparatus
from sabes.beamline import SetupSettings, build_source_chain
from sabes.calibration import default_calibration
from sabes.detection import DetectionSettings
from sabes.layout.lab_sim_gold import SIM_GOLD_PHYSICAL_LAYOUT as TABLE
from sabes.presets import PAPER_PROFILE
from sabes.session_export import session_json, session_payload


@pytest.fixture(scope="module")
def run():
    result = bridge.run(solve=False)
    return result, picture.medium(result.params)


@pytest.fixture(scope="module")
def output(run):
    result, medium = run
    return picture.output_record(TABLE, result.chain, result.settings, result.params, medium_=medium)


def payload(result, **extra):
    return session_payload(result, DetectionSettings(), default_calibration(), default_apparatus(),
                           PAPER_PROFILE, **extra)


def test_the_record_stands_beside_the_old_fields(run, output):
    result, _ = run
    old, new = payload(result), payload(result, beam=output)
    assert "beam" not in old and set(new)-set(old) == {"beam"}
    for name in set(old)-{"exported_at_utc"}:
        assert new[name] == old[name], name
    assert {"amplifier", "eom", "etalons"} <= set(old)
    json.loads(session_json(result, DetectionSettings(), default_calibration(), default_apparatus(),
                            PAPER_PROFILE, beam=output))


def test_every_output_number_has_its_model_and_its_bound(output):
    made = output["calculation"]
    assert output["status"] == "calculated" and made["status"] == ba.MET
    assert made["bound"] <= made["tolerance"] == ba.OUTPUT_TOLERANCE
    assert made["model_error"] == ba.MODEL_NOT_ASSESSED and "24-level" in made["medium"]
    assert "only when 24-level atoms are selected" in output["gain_scope"]
    ratio = output["gain_whole_beam_over_plane_wave"]
    assert ratio["probe"] == pytest.approx(.776, abs=.01) and ratio["conjugate"] == pytest.approx(.766, abs=.01)
    assert output["largest_twin_share"] < output["largest_twin_share_limit"]


def test_planes_follow_each_beam_to_its_end(output):
    ends = {beam: [plane["before"] for plane in output["planes"] if plane["beam"] == beam]
            for beam in ("pump", "probe", "conjugate")}
    assert ends == dict(pump=["pbs_out"],
                        probe=["pbs_out", "dm_probe", "iris_probe", "lens_probe", "bpd"],
                        conjugate=["pbs_out", "dm_conj", "iris_conj", "lens_conj", "bpd"])
    for plane in output["planes"]:
        assert 0. < plane["power_share_of_exit"] <= 1. and plane["length_source"]
        # Behind the D-mirrors the pump axis is not an axis of the twins.
        assert ("centre_from_pump_axis_m" in plane) is (plane["before"] in ("pbs_out", "dm_probe", "dm_conj"))
    shares = [plane["power_share_of_exit"] for plane in output["planes"] if plane["beam"] == "probe"]
    assert shares == sorted(shares, reverse=True) and shares[0] == 1.


def test_the_bridge_says_what_it_leaves_out_and_sends_the_same_parameters(output):
    left = output["left_out_by_the_solver"]
    assert left["passed_to_solver"] == ("radius_m",)
    assert left["pump"]["m2"] == left["seed"]["m2"] == 1.
    assert abs(left["pump"]["inverse_curvature_per_m"]) < 1e-6
    # The values that are sent are frozen in test_sabes_beam_snapshot.py.
    for settings in (SetupSettings(), SetupSettings(cell_temp_c=100.), SetupSettings(opd_ghz=1.)):
        params = bridge.run(settings, solve=False).params
        assert not any("curvature" in name or "m2" in name for name in params)


def test_size_of_the_curvature_effect_has_the_known_sign(run):
    """C23: a converging pump raises the gain; no curvature is no effect."""
    result, medium = run
    beams, length = picture.entrance_beams(result.chain, result.params), picture.cell_length_m(result.params)

    def effect(**bends):
        return picture.curvature_effect(medium, beams, length, bends)
    assert all(abs(value) < 1e-3 for value in effect(pump=0., seed=0.).values())
    assert all(value > 1e-2 for value in effect(pump=-2.).values())
    assert all(value < -5e-3 for value in effect(pump=2.).values())
    assert picture.curvature_effect(medium, dict(pump=beams["pump"]), length, {}) == {}


def test_the_live_wavefront_is_offered_and_not_used(run, output):
    result, _ = run
    live = beam_route.wavefront_at_cell(TABLE, result.chain, result.settings)
    assert set(live) == {"pump", "seed"} == set(output["live_wavefront_at_cell_centre_per_m"])
    offered = output["curvature_effect"]["relative_change_of_gain"]
    assert set(offered) == {"probe", "conjugate"} and all(0. < abs(v) < .05 for v in offered.values())
    flat = picture.entrance_beams(result.chain, result.params)["pump"].frame
    assert flat.distance_to_waist_m[0] == pytest.approx(.5*picture.cell_length_m(result.params), rel=1e-6)


def test_amplifier_m2_changes_power_and_no_radius_at_the_cell():
    calibration = default_calibration()
    before = build_source_chain(SetupSettings(), calibration)
    after = build_source_chain(SetupSettings(), calibration.with_value(
        "ta_m2_out", 1.3*calibration.value("ta_m2_out")))
    assert after.pump_power_w != before.pump_power_w
    old, new = bridge.beam_shape_left_out(before), bridge.beam_shape_left_out(after)
    assert old == new and "fibre only" in new["amplifier_m2"]


def test_a_refused_condition_is_recorded_with_its_reason(run):
    result, medium = run
    strong = dict(result.params, probe_uw=2000.)
    out = picture.output_record(TABLE, result.chain, result.settings, strong, medium_=medium)
    assert out["status"] == "refused" and "limit 5 %" in out["reason"]
    assert "gain_whole_beam_over_plane_wave" not in out


def test_a_weaker_pump_shares_the_table(run):
    result, _ = run
    key = picture.table_key(result.params)
    assert picture.table_key(dict(result.params, pump_mw=.95*result.params["pump_mw"])) == key
    assert picture.table_key(dict(result.params, pump_waist_um=600.))[0] != key[0]
    peak = 2e-3*result.params["pump_mw"]/(np.pi*(1e-6*result.params["pump_waist_um"])**2)
    assert 3*peak <= key[1] < 6*peak
