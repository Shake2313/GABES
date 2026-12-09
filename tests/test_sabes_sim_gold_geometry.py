from dataclasses import replace
import math

import pytest

from sabes.beamline import build_source_chain
from sabes.layout import beam_at
from sabes.layout.lab_sim_gold import (
    SIM_GOLD_PHYSICAL_LAYOUT,
    load_sim_gold_geometry,
)
from sabes.layout.parts import PART2, cell_to_dmirror_m, cell_to_lens_m
from sabes.layout.planes import link_inventory, resolve_segment_plane
from sabes.layout.table import GEOMETRIC_CENTERLINE, PROVENANCE_DIAGRAM_ESTIMATE


@pytest.fixture(scope="module")
def chain():
    return build_source_chain()


def _distance(branch, start, end):
    route = load_sim_gold_geometry().route(branch)
    a = next(i for i, segment in enumerate(route) if segment.a == start)
    b = next(i for i, segment in enumerate(route) if segment.b == end)
    return sum(segment.path_m for segment in route[a:b+1])


def _midpoint(layout, link):
    start, end = layout.points(link)
    return tuple((a + b) / 2.0 for a, b in zip(start, end))


def test_folded_geometry_preserves_separate_legacy_design_and_planes():
    geometry = load_sim_gold_geometry()
    layout = SIM_GOLD_PHYSICAL_LAYOUT
    assert geometry.layout_key == layout.key
    assert geometry.pitch_mm == 25.4
    assert layout.legacy_probe_layout is PART2
    assert {node.id for node in PART2.nodes} <= {node.id for node in layout.nodes}
    assert layout.node("col_seed").params == PART2.node("col_seed").params
    assert layout.node("dm_conj").transmission_key == PART2.node("dm_conj").transmission_key
    assert geometry.optic("col_seed").xy_pitch == (26., 3.)
    assert geometry.optic("seed_l1").focal_length_mm == 400.
    assert geometry.optic("pump_l2").focal_length_mm == 150.

    for branch, gap, reach in (("pump", .45409, .36481), ("seed", .54419, .55531)):
        assert _distance(branch, f"col_{branch}", f"{branch}_l1") == pytest.approx(.1524)
        assert _distance(branch, f"{branch}_l1", f"{branch}_l2") == pytest.approx(gap, abs=2e-5)
        assert _distance(branch, f"{branch}_l2", "cell_entrance") == pytest.approx(reach, abs=2e-5)
        assert _distance(branch, "cell_entrance", "cell") == pytest.approx(.00625, abs=1e-7)
    assert _distance("probe", "cell_exit", "dm_probe") == pytest.approx(.52751, abs=2e-5)
    assert _distance("conjugate", "cell_exit", "dm_conj") == pytest.approx(.64181, abs=2e-5)
    assert cell_to_dmirror_m(PART2) == pytest.approx(.5842)
    assert cell_to_lens_m(PART2) == pytest.approx(.900)
    assert PART2.link_between("pump_l1", "pump_l2").path_m == .450
    assert PART2.link_between("seed_l1", "seed_l2").path_m == .550

    for branch in ("pump", "probe", "conjugate"):
        route = geometry.route(branch)
        cell_leave = next(segment for segment in route if segment.a == "cell_exit")
        dx = cell_leave.end_xy_pitch[0] - cell_leave.start_xy_pitch[0]
        dy = cell_leave.end_xy_pitch[1] - cell_leave.start_xy_pitch[1]
        assert math.degrees(math.atan2(-dy, dx)) == pytest.approx(geometry.angle_deg(branch))
    assert geometry.angle_deg("probe") == .32
    assert geometry.angle_deg("conjugate") == -.32
    assert layout.node("dm_probe").angle == 44.84
    assert layout.node("dm_conj").angle == 45.16


def test_physical_probe_uses_recorded_length_and_bp1_metadata(chain):
    layout = SIM_GOLD_PHYSICAL_LAYOUT
    link = layout.link_between("pump_l1", "pump_l2")
    reading = beam_at(layout, *_midpoint(layout, link), chain)
    assert reading.link is link
    assert reading.distance_along_m == pytest.approx(link.path_m / 2)
    assert "existing Sim reference stage" in reading.mode_scope
    assert link.provenance == PROVENANCE_DIAGRAM_ESTIMATE
    assert link.length_kind == GEOMETRIC_CENTERLINE
    assert link.uncertainty_m == pytest.approx(.75 * .0254)

    entries = {entry.segment_id: entry for entry in link_inventory(layout)}
    resolved = resolve_segment_plane(layout, link, chain, fraction=1.)
    record = entries[resolved.plane.segment_id]
    assert record.start_plane == "pump_l1:after_lens"
    assert record.end_plane == "pump_l2:before_lens"
    assert resolved.plane.reference_plane == record.end_plane
    assert resolved.plane.uncertainty_m == link.uncertainty_m
    assert resolved.plane.s_m == pytest.approx(link.path_m)
    assert resolved.beam.mode == reading.beam.mode
    assert "length_kind" not in link_inventory(PART2)[0].as_dict()

    scaled = replace(layout, nodes=tuple(replace(node, x=2*node.x, y=2*node.y)
                                         for node in layout.nodes))
    moved = beam_at(scaled, *_midpoint(scaled, link), chain)
    assert moved.distance_along_m == pytest.approx(reading.distance_along_m)


def test_cell_half_and_legacy_continuation_do_not_double_propagate(chain):
    layout = SIM_GOLD_PHYSICAL_LAYOUT
    link = next(link for link in layout.links if link.a == "cell"
                and link.b == "cell_exit" and link.beam == "probe")
    exit_face = resolve_segment_plane(layout, link, chain, fraction=1.)
    assert exit_face.plane.s_m == pytest.approx(.00625, abs=1e-7)
    assert exit_face.plane.reference_plane == "cell:atomic_exit"
    assert exit_face.beam.mode == chain.seed.mode

    original = PART2.link_between("dm_probe", "iris_probe")
    shown = layout.link_between("dm_probe", "iris_probe")
    shown_reading = beam_at(layout, *_midpoint(layout, shown), chain)
    original_reading = beam_at(PART2, *_midpoint(PART2, original), chain)
    assert shown_reading.distance_along_m == pytest.approx(original_reading.distance_along_m)
    assert shown_reading.radius_m == pytest.approx(original_reading.radius_m)
