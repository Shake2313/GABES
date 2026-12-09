"""Contract tests for SABES optical-route, physical-distance, and observation-plane IDs (BP1)."""
from dataclasses import replace
import json
import math

import pytest

from sabes import detection, layout
from sabes.beamline import SetupSettings, build_source_chain
from sabes.calibration import default_calibration
from sabes.instruments.optical import BeamProfiler, PowerMeter, Wavemeter
from sabes.layout import parts, table
from sabes.single_beam import cell_beam_input


@pytest.fixture(scope="module")
def chain():
    return build_source_chain()


def test_complete_link_inventory_covers_every_link_with_honest_provenance():
    inv1 = layout.link_inventory(parts.PART1)
    inv2 = layout.link_inventory(parts.PART2)
    assert len(inv1) == len(parts.PART1.links) == 37
    assert len(inv2) == len(parts.PART2.links) == 32
    # Every segment_id is unique across both parts and JSON-serializable.
    all_entries = inv1 + inv2
    assert len({e.segment_id for e in all_entries}) == len(all_entries)
    json.dumps([e.as_dict() for e in all_entries], allow_nan=False)

    valid_provs = {
        table.PROVENANCE_DESIGN,
        table.PROVENANCE_MEASURED,
        table.PROVENANCE_NOMINAL,
        layout.PROVENANCE_UNMEASURED,
    }
    for entry in all_entries:
        assert entry.provenance in valid_provs
        if entry.path_m is None:
            assert entry.provenance == layout.PROVENANCE_UNMEASURED
            assert not entry.position_measurable
        else:
            assert entry.provenance != layout.PROVENANCE_UNMEASURED
            assert entry.position_measurable

    # Check known design, measured, nominal, and unmeasured segments in PART2.
    by_pair = {(e.source_node, e.target_node): e for e in inv2}
    assert by_pair[("pump_l1", "pump_l2")].provenance == table.PROVENANCE_DESIGN
    assert by_pair[("pbs_out", "dm_probe")].provenance == table.PROVENANCE_MEASURED
    assert by_pair[("dm_probe", "iris_probe")].provenance == table.PROVENANCE_NOMINAL
    assert by_pair[("m_seed_a", "gtp_seed")].provenance == layout.PROVENANCE_UNMEASURED
    assert by_pair[("m_seed_a", "gtp_seed")].path_m is None


def test_known_distance_start_mid_end_and_schematic_relayout_invariance(chain):
    link = parts.PART2.link_between("pump_l1", "pump_l2")
    assert link.path_m == pytest.approx(0.45)
    start = layout.resolve_segment_plane(parts.PART2, link, chain, s_m=0.0)
    mid = layout.resolve_segment_plane(parts.PART2, link, chain, s_m=0.225)
    end = layout.resolve_segment_plane(parts.PART2, link, chain, s_m=0.45)

    assert start.plane.s_m == pytest.approx(0.0)
    assert start.plane.side == layout.SIDE_AFTER and start.plane.element_id == "pump_l1"
    assert mid.plane.s_m == pytest.approx(0.225)
    assert mid.plane.side == layout.SIDE_INTERIOR and mid.plane.element_id is None
    assert end.plane.s_m == pytest.approx(0.45)
    assert end.plane.side == layout.SIDE_BEFORE and end.plane.element_id == "pump_l2"
    for r in (start, mid, end):
        assert r.plane.position_status == layout.POSITION_RESOLVED
        assert r.plane.provenance == table.PROVENANCE_DESIGN
        assert r.plane.transverse_axes.right_handed
    assert start.beam.mode.radius_m != mid.beam.mode.radius_m != end.beam.mode.radius_m

    # Scaling/translating display coordinates leaves ObservationPlane IDs & s_m bit-identical.
    moved = replace(
        parts.PART2,
        nodes=tuple(replace(n, x=n.x * 2.5 + 100.0, y=n.y * 2.5 - 40.0)
                    for n in parts.PART2.nodes),
        links=tuple(replace(
            l,
            via=tuple((vx * 2.5 + 100.0, vy * 2.5 - 40.0) for vx, vy in l.via),
            a_offset=tuple(v * 2.5 for v in l.a_offset),
            b_offset=tuple(v * 2.5 for v in l.b_offset),
        ) for l in parts.PART2.links),
    )
    mid_moved = layout.resolve_segment_plane(
        moved, moved.link_between("pump_l1", "pump_l2"), chain, s_m=0.225)
    assert mid_moved.plane == mid.plane
    assert mid_moved.beam.mode.radius_m == mid.beam.mode.radius_m


def test_unmeasured_segment_never_silently_reports_zero_metres(chain):
    link = parts.PART2.link_between("m_seed_a", "gtp_seed")
    assert link.path_m is None
    res = layout.resolve_segment_plane(parts.PART2, link, chain, fraction=0.5)
    assert res.plane.s_m is None
    assert res.plane.position_status == layout.POSITION_UNDETERMINED
    assert res.plane.provenance == layout.PROVENANCE_UNMEASURED
    assert "s=undetermined" in res.plane.plane_id
    with pytest.raises(ValueError, match="unmeasured segment"):
        layout.resolve_segment_plane(parts.PART2, link, chain, s_m=0.0)


def test_before_and_after_lens_boundaries_preserve_mode_jump(chain):
    before = layout.resolve_element_plane(
        parts.PART2, "lens_probe", chain, side=layout.SIDE_BEFORE, branch=layout.BEAM_PROBE)
    after = layout.resolve_element_plane(
        parts.PART2, "lens_probe", chain, side=layout.SIDE_AFTER, branch=layout.BEAM_PROBE)
    assert before.plane.side == layout.SIDE_BEFORE
    assert before.plane.element_id == "lens_probe"
    assert before.plane.position_status == layout.POSITION_RESOLVED
    assert after.plane.side == layout.SIDE_AFTER
    assert after.plane.element_id == "lens_probe"
    assert after.plane.position_status == layout.POSITION_REFERENCE_APPROX
    assert after.plane.provenance == layout.PROVENANCE_MODEL_CONVENTION
    # Radius is continuous at the thin lens while curvature / waist jumps.
    assert before.beam.mode.radius_m == pytest.approx(after.beam.mode.radius_m, rel=1e-12)
    assert before.beam.mode.waist_m != pytest.approx(after.beam.mode.waist_m, rel=1e-3)


def test_cell_entrance_interior_exit_matches_single_beam_contract_and_frequency_split(chain):
    cal = default_calibration()
    L = float(cal.value("cell_length_mm")) * 1e-3
    entrance = layout.resolve_element_plane(
        parts.PART2, "cell", chain, side=layout.SIDE_CELL_ENTRANCE, branch=layout.BEAM_PUMP, calibration=cal)
    interior = layout.resolve_element_plane(
        parts.PART2, "cell", chain, side=layout.SIDE_CELL_INTERIOR, branch=layout.BEAM_PUMP,
        s_inside_m=0.5 * L, calibration=cal)
    exit_p = layout.resolve_element_plane(
        parts.PART2, "cell", chain, side=layout.SIDE_CELL_EXIT, branch=layout.BEAM_PUMP, calibration=cal)

    sb = cell_beam_input(chain, "pump", L)
    assert entrance.beam.mode.radius_m == pytest.approx(sb.radius_m, rel=1e-12)
    assert entrance.physical_frequency_hz == pytest.approx(sb.frequency.absolute_hz, rel=1e-15)
    assert entrance.geometry_wavelength_m == pytest.approx(sb.gaussian_geometry_wavelength_m, rel=1e-15)
    assert interior.beam.mode.radius_m == pytest.approx(sb.cell_centre_radius_m, rel=1e-12)
    assert entrance.plane.s_m == pytest.approx(0.0)
    assert interior.plane.s_m == pytest.approx(0.5 * L)
    assert exit_p.plane.s_m == pytest.approx(L)


def test_overlapping_routes_and_click_collision_policy(chain):
    # At pbs_in, seed, pump, and SQL reference links meet/overlap.
    pbs = parts.PART2.node("pbs_in")
    overlap = layout.probe_candidates_at(parts.PART2, pbs.x, pbs.y, chain)
    assert overlap.status == "overlapping_routes"
    assert overlap.overlap_count >= 2
    branches = {c.plane.branch_id for c in overlap.candidates}
    assert layout.BEAM_PUMP in branches and layout.BEAM_SEED in branches

    pick_seed = layout.probe_candidates_at(
        parts.PART2, pbs.x, pbs.y, chain, preferred_branch=layout.BEAM_SEED)
    assert pick_seed.selected.plane.branch_id == layout.BEAM_SEED
    assert pick_seed.policy == "preferred_branch"

    # Empty table returns no_beam_at_point cleanly.
    empty = layout.probe_candidates_at(
        parts.PART2, parts.PART2.width - 5, parts.PART2.height - 5, chain)
    assert empty.selected is None and empty.status == "no_beam_at_point"

    # Click collision on a clickable optic (lens_probe): inspect -> optic, beam_probe -> beam.
    lens = parts.PART2.node("lens_probe")
    assert lens.clickable
    inspect_click = layout.resolve_table_click(
        parts.PART2, lens.x, lens.y, chain, tool_mode=layout.TOOL_INSPECT)
    probe_click = layout.resolve_table_click(
        parts.PART2, lens.x, lens.y, chain, tool_mode=layout.TOOL_BEAM_PROBE)
    assert inspect_click.kind == "optic" and inspect_click.optic.id == "lens_probe"
    assert probe_click.kind == "beam" and probe_click.beam.selected is not None
    assert probe_click.nearby_optic.id == "lens_probe"


def test_existing_layout_and_virtual_instrument_callers_are_unchanged(chain):
    """Snapshot check: existing beam_at, detection.geometry, and optical instruments unchanged."""
    link = parts.PART2.link_between("pbs_out", "dm_probe")
    pts = parts.PART2.points(link)
    mx = 0.5 * (pts[0][0] + pts[-1][0])
    my = 0.5 * (pts[0][1] + pts[-1][1])
    legacy = layout.beam_at(parts.PART2, mx, my, chain)
    modern = layout.probe_candidates_at(parts.PART2, mx, my, chain).selected
    assert legacy is not None and modern is not None
    assert legacy.link == modern.link
    assert legacy.distance_along_m == pytest.approx(modern.plane.s_m, rel=1e-12)
    assert legacy.radius_m == pytest.approx(modern.beam.mode.radius_m, rel=1e-12)
    assert legacy.power_w == pytest.approx(modern.beam.total_power_w, rel=1e-12)

    # Virtual instruments produce identical readings from legacy and new plane resolution.
    for inst in (PowerMeter(), BeamProfiler(), Wavemeter()):
        r_old = inst.measure(legacy.beam)
        r_new = inst.measure(modern.beam)
        assert [(q.label, q.value, q.unit) for q in r_old.quantities] == [
            (q.label, q.value, q.unit) for q in r_new.quantities
        ]

    # Detection geometry unchanged.
    geom = detection.geometry(chain, SetupSettings())
    assert math.isfinite(geom.twin_radius_at_dmirror_m) and geom.twin_radius_at_dmirror_m > 0
