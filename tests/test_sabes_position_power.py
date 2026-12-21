"""B7 R17a: power at a position is kept apart from the route's total transmission."""
import math

import pytest

from sabes import detection as D
from sabes import layout
from sabes.beamline import SetupSettings, build_source_chain
from sabes.calibration import default_calibration
from sabes.layout import parts
from sabes.layout import probe as P
from sabes.layout.lab_sim_gold import SIM_GOLD_PHYSICAL_LAYOUT as GOLD

REF = {"probe": 120e-6, "conjugate": 112e-6}   # 8 uW seed with gains 15 and 14


@pytest.fixture(scope="module")
def chain():
    return build_source_chain()


@pytest.fixture(scope="module")
def arms(chain):
    geom = D.geometry(chain, SetupSettings())
    return {arm.name: arm.optics_transmission for arm in geom.arms}


def _link(lay, a, b, beam=None):
    return next(l for l in lay.links if (l.a, l.b) == (a, b) and beam in (None, l.beam))


@pytest.mark.parametrize("branch,dm", [("probe", "dm_probe"), ("conjugate", "dm_conj")])
def test_cell_exit_pbs_and_detector_on_both_arms(chain, arms, branch, dm):
    cal = default_calibration()
    exit_ = layout.resolve_element_plane(GOLD, "cell", chain, side=layout.SIDE_CELL_EXIT,
                                         branch=branch, twin_reference_powers=REF)
    assert exit_.power.status == P.POWER_AT_POSITION
    assert exit_.power.power_w == REF[branch] and exit_.power.applied_elements == ()
    assert exit_.power.route_total_transmission == pytest.approx(arms[branch], rel=1e-15)
    after_pbs = layout.resolve_segment_plane(parts.PART2, _link(parts.PART2, "pbs_out", dm), chain,
                                             fraction=.5, twin_reference_powers=REF)
    assert after_pbs.power.applied_elements == ("pbs_out",)
    assert after_pbs.power.power_w == pytest.approx(REF[branch]*cal.value("t_pbs_out"), rel=1e-15)
    lens = "lens_probe" if branch == "probe" else "lens_conj"
    detector = layout.resolve_segment_plane(parts.PART2, _link(parts.PART2, lens, "bpd"), chain,
                                            fraction=1.0, twin_reference_powers=REF)
    assert detector.power.power_w == pytest.approx(REF[branch]*arms[branch], rel=1e-15)
    assert detector.power.applied_transmission == detector.power.route_total_transmission
    assert detector.power.leakage_w == pytest.approx(1e-9)     # -60 dBm, reported separately
    before_lens = layout.resolve_segment_plane(
        parts.PART2, _link(parts.PART2, lens, "bpd"), chain, fraction=.5, twin_reference_powers=REF)
    assert before_lens.power.leakage_w is None
    # Intermediate powers use only located optics; the fitted residual waits for the detector.
    assert before_lens.power.unlocated_factor == cal.value("loss_post_cell_residual")
    assert before_lens.power.power_w*before_lens.power.unlocated_factor*cal.value("t_bpd") == \
        pytest.approx(detector.power.power_w, rel=1e-14)


def test_total_only_leaves_intermediate_positions_undetermined(chain):
    settings = D.DetectionSettings(post_cell_transmission_override=0.9)
    mid = layout.resolve_segment_plane(parts.PART2, _link(parts.PART2, "dm_probe", "iris_probe"),
                                       chain, fraction=.5, twin_reference_powers=REF,
                                       detection=settings)
    assert mid.power.status == P.POWER_UNKNOWN_TOTAL_ONLY and mid.power.power_w is None
    end = layout.resolve_segment_plane(parts.PART2, _link(parts.PART2, "lens_probe", "bpd"),
                                       chain, fraction=1.0, twin_reference_powers=REF,
                                       detection=settings)
    assert end.power.power_w == pytest.approx(REF["probe"]*0.9)
    assert end.power.unlocated_factor is None
    exit_ = P.post_cell_position_power("probe", reference_power_w=REF["probe"], detection=settings)
    assert exit_.power_w == REF["probe"]


def test_inside_the_cell_and_stage_states(chain):
    inside = layout.resolve_segment_plane(GOLD, _link(GOLD, "cell", "cell_exit", "probe"), chain,
                                          fraction=.5, twin_reference_powers=REF)
    assert inside.power.status == P.POWER_UNAVAILABLE and inside.power.power_w is None
    at_exit = layout.resolve_segment_plane(GOLD, _link(GOLD, "cell", "cell_exit", "conjugate"), chain,
                                           fraction=1.0, twin_reference_powers=REF)
    assert at_exit.power.power_w == REF[at_exit.plane.branch_id]
    pump = layout.resolve_element_plane(GOLD, "cell", chain, side=layout.SIDE_CELL_ENTRANCE,
                                        branch="pump")
    assert pump.power.status == P.POWER_STAGE_STATE
    assert pump.power.power_w == chain.pump.total_power_w


def test_legacy_twin_states_are_labelled_as_detector_end(chain, arms):
    twin = {"probe": chain.seed.with_lines([l.scaled(15*arms["probe"]) for l in chain.seed.lines])}
    mid = layout.resolve_segment_plane(parts.PART2, _link(parts.PART2, "pbs_out", "dm_probe"),
                                       chain, fraction=.5, twin_states=twin)
    assert mid.power.status == P.POWER_ROUTE_TOTAL_APPLIED
    assert "not the power at this position" in mid.power.scope
    bare = layout.resolve_segment_plane(parts.PART2, _link(parts.PART2, "pbs_out", "dm_probe"),
                                        chain, fraction=.5)
    assert bare.power.status == P.POWER_UNAVAILABLE


def test_prefix_and_reference_checks():
    with pytest.raises(ValueError, match="prefix"):
        P.post_cell_position_power("probe", reference_power_w=1.0, passed=("dm_probe",))
    none = P.post_cell_position_power("probe", reference_power_w=None)
    assert none.status == P.POWER_UNAVAILABLE and none.power_w is None
    record = P.post_cell_position_power("conjugate", reference_power_w=1.0,
                                        passed=("pbs_out", "dm_conj")).as_dict()
    assert record["applied_elements"] == ["pbs_out", "dm_conj"]
    assert math.isfinite(record["applied_transmission"])
