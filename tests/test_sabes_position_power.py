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


def test_twin_states_are_cell_exit_states_and_planes_apply_their_optics(chain, arms):
    """DAG XP: no plane takes the route total from a pre-scaled twin state."""
    twin = {"probe": chain.seed.with_lines([l.scaled(15) for l in chain.seed.lines])}
    cal = default_calibration()
    mid = layout.resolve_segment_plane(parts.PART2, _link(parts.PART2, "pbs_out", "dm_probe"),
                                       chain, fraction=.5, twin_states=twin)
    assert mid.power.status == P.POWER_AT_POSITION
    assert mid.power.reference_power_w == twin["probe"].total_power_w
    assert mid.power.power_w == pytest.approx(twin["probe"].total_power_w * cal.value("t_pbs_out"),
                                              rel=1e-14)
    # The beam handed to instruments carries the same power as the record.
    assert mid.beam.total_power_w == pytest.approx(mid.power.power_w, rel=1e-14)
    bare = layout.resolve_segment_plane(parts.PART2, _link(parts.PART2, "pbs_out", "dm_probe"),
                                        chain, fraction=.5)
    assert bare.power.status == P.POWER_UNAVAILABLE
    assert not hasattr(P, "twin_state_power") and not hasattr(P, "POWER_ROUTE_TOTAL_APPLIED")


def test_total_only_segment_stays_unknown_and_unscaled(chain):
    twin = {"probe": chain.seed.scaled(15.0)}
    override = D.DetectionSettings(post_cell_transmission_override=.9)
    mid = layout.resolve_segment_plane(parts.PART2, _link(parts.PART2, "pbs_out", "dm_probe"),
                                       chain, fraction=.5, twin_states=twin, detection=override)
    assert mid.power.status == P.POWER_UNKNOWN_TOTAL_ONLY and mid.power.power_w is None
    assert mid.beam.total_power_w == twin["probe"].total_power_w   # not scaled by the total
    end = layout.resolve_segment_plane(parts.PART2, _link(parts.PART2, "lens_probe", "bpd"), chain,
                                       fraction=1.0, twin_states=twin, detection=override)
    assert end.power.power_w == pytest.approx(twin["probe"].total_power_w * .9, rel=1e-14)


def test_prefix_and_reference_checks():
    with pytest.raises(ValueError, match="prefix"):
        P.post_cell_position_power("probe", reference_power_w=1.0, passed=("dm_probe",))
    none = P.post_cell_position_power("probe", reference_power_w=None)
    assert none.status == P.POWER_UNAVAILABLE and none.power_w is None
    record = P.post_cell_position_power("conjugate", reference_power_w=1.0,
                                        passed=("pbs_out", "dm_conj")).as_dict()
    assert record["applied_elements"] == ["pbs_out", "dm_conj"]
    assert math.isfinite(record["applied_transmission"])


# R17b: the page supplies cell-exit powers; each plane applies the losses up to it.

def _result(chain, gains=(15.0, 14.0)):
    from types import SimpleNamespace

    geom = D.geometry(chain, SetupSettings())
    return SimpleNamespace(raw={}, gains=gains, chain=chain, geometry=geom)


def test_fifteen_fourteen_example_gives_120_and_112_uW_at_the_exit():
    from dataclasses import replace
    from types import SimpleNamespace

    from gabes_ui.sabes import page

    base = build_source_chain()
    selected = next(l for l in base.seed.lines if abs(l.offset_hz-base.seed_offset_hz) <= 1.0)
    seed = base.seed.with_lines([replace(selected, power_w=8e-6)])
    chain = SimpleNamespace(seed=seed, seed_offset_hz=base.seed_offset_hz)
    ref = page._twin_reference_powers(SimpleNamespace(raw={}, gains=(15.0, 14.0), chain=chain))
    assert ref == pytest.approx({"probe": 120e-6, "conjugate": 112e-6}, rel=1e-15)
    for branch in ("probe", "conjugate"):
        exit_ = P.post_cell_position_power(branch, reference_power_w=ref[branch])
        assert exit_.power_w == ref[branch]


def test_detector_end_is_unchanged_and_intermediate_planes_accumulate(chain):
    from gabes_ui.sabes import page

    result = _result(chain)
    twin = page._twin_states(result)
    ref = page._twin_reference_powers(result)
    cal = default_calibration()
    for branch, dm in (("probe", "dm_probe"), ("conjugate", "dm_conj")):
        lens = "lens_probe" if branch == "probe" else "lens_conj"
        end = layout.resolve_segment_plane(parts.PART2, _link(parts.PART2, lens, "bpd"), chain,
                                           fraction=1.0, twin_states=twin,
                                           twin_reference_powers=ref)
        # Detector end unchanged: the pre-XP twin state (seed x gain x arm
        # transmission) is the reference here.
        arm = next(a for a in result.geometry.arms if a.name == branch)
        before_xp = twin[branch].total_power_w * arm.optics_transmission
        assert end.power.power_w == pytest.approx(before_xp, rel=1e-14)
        assert end.beam.total_power_w == pytest.approx(before_xp, rel=1e-14)
        steps = [layout.resolve_segment_plane(parts.PART2, _link(parts.PART2, a, b), chain,
                                              fraction=.5, twin_states=twin,
                                              twin_reference_powers=ref).power.power_w
                 for a, b in (("pbs_out", dm), (dm, dm.replace("dm", "iris")))]
        assert ref[branch] > steps[0] > steps[1] > end.power.power_w
        assert steps[1]/steps[0] == pytest.approx(cal.value(f"t_{dm}"), rel=1e-14)


def test_arm_transmission_has_one_implementation(chain):
    cal = default_calibration()
    geom = D.geometry(chain, SetupSettings())
    for arm, route in zip(geom.arms, (parts.ROUTE_POST_CELL_PROBE, parts.ROUTE_POST_CELL_CONJUGATE)):
        assert arm.optics_transmission == \
            parts.transmission_of(route, cal)*cal.value("loss_post_cell_residual")
        assert arm.optics_transmission == P._route_total(arm.name, cal, D.DetectionSettings())[0]
    override = D.geometry(chain, SetupSettings(), D.DetectionSettings(post_cell_transmission_override=.9))
    assert {arm.optics_transmission for arm in override.arms} == {.9}
    assert parts.route_through(parts.ROUTE_POST_CELL_PROBE, "dm_probe") == ("pbs_out", "dm_probe")
    with pytest.raises(KeyError):
        parts.route_through(parts.ROUTE_POST_CELL_PROBE, "dm_conj")


def test_probe_panel_rows_show_here_and_detector_end():
    from types import SimpleNamespace

    from gabes_ui.sabes import page

    record = P.post_cell_position_power("probe", reference_power_w=120e-6, passed=("pbs_out",))
    rows = dict(page._power_rows(SimpleNamespace(power=record, beam=None)))
    assert rows["Power here"] == f"{120e-6*default_calibration().value('t_pbs_out')*1e3:.4g} mW"
    assert rows["Detector-end power"] == \
        f"{120e-6*record.route_total_transmission*1e3:.4g} mW"
    unknown = P.post_cell_position_power(
        "probe", reference_power_w=120e-6, passed=("pbs_out",),
        detection=D.DetectionSettings(post_cell_transmission_override=.9))
    assert dict(page._power_rows(SimpleNamespace(power=unknown, beam=None)))["Power here"] == \
        "Undetermined"


def test_instruments_refuse_an_undetermined_twin_plane():
    from types import SimpleNamespace

    from gabes_ui.sabes import page

    unknown = P.post_cell_position_power("probe", reference_power_w=1e-4, passed=("pbs_out",),
                                         detection=D.DetectionSettings(post_cell_transmission_override=.9))
    assert unknown.power_w is None
    reading = SimpleNamespace(link=SimpleNamespace(beam="probe"), power_record=unknown,
                              beam=build_source_chain().seed)
    result = SimpleNamespace(chain=build_source_chain())
    for choice in ("Power meter", "Photodiode", "Oscilloscope", "Spectrum analyser"):
        assert page._read_instrument(choice, reading, result, default_calibration(), None) is None
