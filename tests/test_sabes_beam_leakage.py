"""Pump on the D-mirrors, twin collection and centres as the alignment moves.

sabes-negative-opd-beam-separation, first two acceptance criteria; C28 for the pump
light far outside its beam.
"""
import math

import numpy as np
import pytest

from gabes import beam_accuracy as ba
from gabes import decibel
from gabes.beam_transport import Beam, free_space
from sabes import beam_leakage as bl
from sabes import beam_picture as picture
from sabes import bridge
from sabes.beamline import SetupSettings
from sabes.detection import DetectionSettings
from sabes.devices import PolarizingBeamSplitter
from sabes.layout.lab_sim_gold import SIM_GOLD_PHYSICAL_LAYOUT as TABLE

SETTINGS = bl.settings_at(1.0, .40)


@pytest.fixture(scope="module")
def run():
    result = bridge.run(SETTINGS, solve=False)
    return result, picture.medium(result.params)


@pytest.fixture(scope="module")
def nominal(run):
    return bl.separation_at(SETTINGS, medium_=run[1])


def test_the_angle_and_the_mirror_plane_follow_the_table():
    for angle in (.30, .40, .50):
        assert bl.settings_at(1., angle).crossing_angle_deg == pytest.approx(angle, abs=1e-12)
    result = bridge.run(SETTINGS, solve=False)
    stations = [s for s in bl.stations_behind_cell(TABLE, "probe", result.chain)]
    ends = [s.optic for s in stations]
    assert ends[:2] == ["pbs_out", "dm_probe"]
    assert bl.distance_to_mirror_m(TABLE, result.chain) == pytest.approx(
        stations[0].length_m + stations[1].length_m, rel=1e-15)


def test_a_point_names_its_detunings_and_meets_its_own_bound(nominal):
    assert nominal.opd_ghz == 1.0 and nominal.f_eom_hz == SETTINGS.eom_frequency_hz
    assert nominal.tpd_mhz == bridge.run(SETTINGS, solve=False).params["tpd"]
    assert nominal.crossing_angle_deg == pytest.approx(.40, abs=1e-9)
    assert nominal.record["representation"] == "field"
    assert nominal.met and nominal.bound <= bl.TOLERANCE
    assert "window" in nominal.record["levels"]          # C28: the window is a knob
    assert nominal.as_dict()["calculation"]["bound"] == nominal.bound


def test_the_mirrors_sit_halfway_and_take_their_twin(nominal):
    twin = nominal.distance_to_mirror_m + .5 * picture.cell_length_m(
        bridge.run(SETTINGS, solve=False).params)
    expected = twin * math.tan(math.radians(nominal.crossing_angle_deg))
    assert nominal.edge_m == pytest.approx(bl.EDGE_FRACTION * expected, rel=1e-12)
    assert nominal.centres_m["probe"][0] == pytest.approx(expected, rel=.05)
    assert nominal.centres_m["conjugate"][0] == pytest.approx(-expected, rel=.05)
    for name in bl.TWINS:
        assert .99 < nominal.collection[name] <= 1.
        assert nominal.gain[name] > 1.
    # The pump is symmetric about its axis: the same share falls on both mirrors.
    share = nominal.pump_share
    assert 0. < share["probe"] < 1e-3
    assert share["probe"] == pytest.approx(share["conjugate"], rel=nominal.bound)


def test_the_pump_share_holds_on_a_finer_independent_run(run, nominal):
    result, medium = run
    params = result.params
    length = picture.cell_length_m(params)
    medium, beams = medium.for_beams(picture.entrance_beams(result.chain, params))
    levels = nominal.record["levels"]
    widest = max(float(max(plane.frame.radius_m)) for beam in beams.values()
                 for plane in (beam, beam.through(free_space(length))))
    window = levels["window"]
    count = int(round(2 * levels["samples"] * window / 4.))
    fine = medium.propagate(beams, length, steps=2 * levels["steps"], samples=count + count % 2,
                            knots=levels["knots"], half_width_m=window * widest)
    pump = Beam.from_sampled(fine.fields["pump"], fine.grid, beams["pump"].frame.wavelength_m)
    at = pump.through(free_space(nominal.distance_to_mirror_m))
    share = at.masked(lambda x, y: x > nominal.edge_m).power_w / pump.power_w
    assert share == pytest.approx(nominal.pump_share["probe"], rel=nominal.bound)


def test_an_offset_and_a_tilt_move_the_probe_on_its_mirror(run, nominal):
    offset = bl.separation_at(SETTINGS, bl.Alignment(offset_x_m=100e-6), medium_=run[1])
    shift = offset.centres_m["probe"][0] - nominal.centres_m["probe"][0]
    assert shift == pytest.approx(100e-6, rel=.25)
    tilt = bl.separation_at(SETTINGS, bl.Alignment(tilt_x_rad=5e-4), medium_=run[1])
    lever = nominal.distance_to_mirror_m + .5 * 12.5e-3
    turn = tilt.centres_m["probe"][0] - nominal.centres_m["probe"][0]
    assert turn == pytest.approx(5e-4 * lever, rel=.25)
    # The conjugate turns the other way: phase matching mirrors the seed about the pump.
    assert tilt.centres_m["conjugate"][0] - nominal.centres_m["conjugate"][0] < 0.
    # The mirrors stay where the nominal alignment put them.
    assert offset.edge_m == tilt.edge_m == nominal.edge_m
    assert offset.met and tilt.met


def test_a_tilt_out_of_the_crossing_plane_is_not_offered():
    with pytest.raises(TypeError):
        bl.Alignment(tilt_y_rad=1e-4)
    with pytest.raises(ValueError):
        bl.Alignment(beam="probe")


def test_a_moved_pump_moves_its_light_on_the_mirrors(run, nominal):
    moved = bl.separation_at(SETTINGS, bl.Alignment(offset_x_m=200e-6, beam="pump"),
                             medium_=run[1])
    shift = moved.centres_m["pump"][0] - nominal.centres_m["pump"][0]
    assert shift == pytest.approx(200e-6, rel=.1)
    # Towards the probe mirror and away from the conjugate one.
    assert moved.pump_share["probe"] > nominal.pump_share["probe"] * (1 + 2 * nominal.bound)
    assert moved.pump_share["conjugate"] < nominal.pump_share["conjugate"]
    assert moved.edge_m == nominal.edge_m


def test_the_tail_at_the_detector_stands_beside_the_fixed_term(nominal):
    tail = bl.detector_tail(nominal)
    ratio = PolarizingBeamSplitter().extinction_ratio
    assert tail["pbs_pump_transmission"] == pytest.approx(1. / (ratio + 1.), rel=1e-15)
    assert tail["default_unchanged"] and DetectionSettings().pump_leakage_dbm == -60.0
    fixed_w = decibel.dbm_to_watt(-60.0)
    for name, arm in tail["arms"].items():
        expected = (nominal.pump_exit_w * nominal.pump_share[name]
                    * tail["pbs_pump_transmission"] * arm["transmission_after_mirror"])
        assert arm["tail_w"] == pytest.approx(expected, rel=1e-12)
        assert arm["fixed_dbm"] == -60.0
        assert arm["tail_over_fixed_db"] == pytest.approx(
            decibel.power_db(expected / fixed_w), abs=1e-12)
        assert arm["pbs_transmission_for_fixed"] * arm["pump_on_mirror_before_pbs_w"] \
            * arm["transmission_after_mirror"] == pytest.approx(fixed_w, rel=1e-12)
        assert 0. < arm["transmission_after_mirror"] <= 1.
    given = bl.detector_tail(nominal, pbs_pump_transmission=1e-2)
    assert given["pbs_source"] == "given"
    with pytest.raises(ValueError):
        bl.detector_tail(nominal, pbs_pump_transmission=0.)


def test_the_detection_default_does_not_read_the_calculation():
    import sabes.detection as detection
    assert "beam_leakage" not in open(detection.__file__, encoding="utf-8").read()
    assert DetectionSettings().pump_leakage_dbm == -60.0


def test_the_comparison_keeps_a_refused_point_with_its_detunings(monkeypatch):
    def refuse(settings, steps=None, **kwargs):
        raise ValueError("the twins are too strong here")
    monkeypatch.setattr(bl, "sensitivity", refuse)
    rows = bl.compare(opds_ghz=(-1.04,), angles_deg=(.30, .50))
    assert [row["crossing_angle_deg"] for row in rows] == [.30, .50]
    for row in rows:
        assert row["refused"] == "the twins are too strong here"
        assert row["opd_ghz"] == -1.04 and row["f_eom_hz"] == SetupSettings().eom_frequency_hz


def test_a_small_step_says_whether_the_calculation_resolves_it(monkeypatch):
    calls = []

    def fake(settings, alignment=bl.Alignment(), **kwargs):
        calls.append(alignment)
        moved = alignment != bl.Alignment()
        return bl.SeparationPoint(
            opd_ghz=1., tpd_mhz=8., f_eom_hz=3e9, crossing_angle_deg=.4, alignment=alignment,
            distance_to_mirror_m=.5, edge_m=1e-3, pump_exit_w=.5,
            pump_share=dict(probe=2e-8 if moved else 1e-8, conjugate=1.01e-8 if moved else 1e-8),
            collection=dict(probe=.99, conjugate=1.), gain=dict(probe=2., conjugate=1.),
            centres_m=dict(pump=(0., 0.), probe=(3e-3 + (1e-4 if moved else 0.), 0.),
                           conjugate=(-3e-3, 0.)),
            record=dict(bound=.05, status=ba.MET))
    monkeypatch.setattr(bl, "separation_at", fake)
    found = bl.sensitivity(SETTINGS, {"seed offset x": bl.Alignment(offset_x_m=5e-5)})
    row = found["steps"]["seed offset x"]
    assert row["pump_share_probe_db"] == pytest.approx(decibel.power_db(2.), abs=1e-12)
    assert row["pump_share_probe_resolved"] and not row["pump_share_conjugate_resolved"]
    assert row["bound"] == pytest.approx(.1) and row["met"]
    assert row["step"] == dict(beam="seed", offset_x_m=5e-5, offset_y_m=0., tilt_x_rad=0.)
    assert row["centre_shift_m"]["probe"] == pytest.approx((1e-4, 0.))
    assert calls[1] == bl.Alignment(offset_x_m=5e-5)
