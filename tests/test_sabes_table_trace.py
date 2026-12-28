"""The drawn beams follow the optics: reflection, order, no walls in the way.

    python -m pytest -q tests/test_sabes_table_trace.py
"""
from dataclasses import replace
import math

import pytest

from gabes_ui.sabes import page
from sabes.layout.lab_sim_gold import (SIM_GOLD_PHYSICAL_LAYOUT as PART2_TABLE, beam_rays,
                                       load_sim_gold_geometry)
from sabes.layout.parts import PART1, PART2, cell_to_lens_m
from sabes.layout.table import Node
from sabes.layout.trace import Ray, is_mirror, links_along, trace
from sabes.presets import LAB_PROFILE, PAPER_PROFILE

TABLES = (PART1, PART2_TABLE)


def _heading(a, b):
    return math.atan2(b[1] - a[1], b[0] - a[0])


def test_ray_turns_by_the_law_of_reflection_and_reports_a_miss():
    nodes = [Node("source", "", 0, 0, kind="source"),
             Node("m_a", "", 100, 0, kind="mirror", w=30, h=6, angle=50),
             Node("end", "", 100 + 80 * math.cos(math.radians(100)),
                  80 * math.sin(math.radians(100)), kind="detector", w=30, h=30)]
    ray = Ray("probe", "source", 0, "end")
    assert [hit.id for hit in trace(nodes, ray)] == ["source", "m_a", "end"]
    link = links_along(nodes, replace(ray, fold=("m_a",)))[0]
    assert (link.a, link.b) == ("source", "end")
    assert link.via[0] == pytest.approx((100, 0))
    nodes[1] = replace(nodes[1], angle=70)
    with pytest.raises(ValueError, match="leaves the table after m_a"):
        trace(nodes, ray)


@pytest.mark.parametrize("table", TABLES, ids=lambda table: table.key)
def test_every_bend_sits_on_a_mirror_and_obeys_reflection(table):
    turning = [node for node in table.nodes
               if is_mirror(node) or node.id.startswith(("pbs", "bs_"))]
    for link in table.links:
        points = table.points(link)
        if link.guided:
            continue
        for before, corner, after in zip(points, points[1:], points[2:]):
            node = min(turning, key=lambda n: math.dist((n.x, n.y), corner))
            assert math.dist((node.x, node.y), corner) < 0.5, (link.a, link.b)
            turned = 2 * math.radians(node.angle) - _heading(before, corner)
            assert math.cos(turned - _heading(corner, after)) > 1 - 1e-6, node.id
        # Between two links the beam also turns only where an optic turns it.
        if link.beam == "reference" and table is PART2_TABLE:
            continue
        node = table.node(link.b)
        for onward in table.links:
            if (onward.a, onward.beam) != (link.b, link.beam) or onward.guided:
                continue
            into, out = _heading(*points[-2:]), _heading(*table.points(onward)[:2])
            if is_mirror(node) or math.cos(into - out) < 0.5:
                face = node.angle if is_mirror(node) else node.angle + 45
                into = 2 * math.radians(face) - into
            assert math.cos(into - out) > 1 - 1e-6, node.id


@pytest.mark.parametrize("table", TABLES, ids=lambda table: table.key)
def test_every_optic_is_on_a_beam_and_no_beam_crosses_a_foreign_optic(table):
    used = {end for link in table.links for end in (link.a, link.b)}
    bends = {corner for link in table.links for corner in link.via}
    for node in table.nodes:
        assert node.id in used or (node.x, node.y) in bends, node.id
    for link in table.links:
        for start, end in zip(table.points(link), table.points(link)[1:]):
            for node in table.nodes:
                if node.kind == "plane" or node.id in (link.a, link.b) \
                        or (node.x, node.y) in link.via or node.id.startswith("flip_"):
                    continue
                if node.id == "cell" and "cell" in link.a + link.b:
                    continue
                turn = math.radians(-node.angle)
                cx = node.x + node.face_shift * math.cos(turn)
                cy = node.y - node.face_shift * math.sin(turn)
                for step in range(201):
                    x = start[0] + (end[0] - start[0]) * step / 200 - cx
                    y = start[1] + (end[1] - start[1]) * step / 200 - cy
                    along = x * math.cos(turn) - y * math.sin(turn)
                    across = x * math.sin(turn) + y * math.cos(turn)
                    assert abs(along) > node.w / 2 or abs(across) > node.h / 2, (
                        link.beam, link.a, link.b, node.id)


def test_traced_beams_reproduce_the_dated_geometry_to_the_d_mirrors():
    geometry = load_sim_gold_geometry()
    rays = beam_rays(geometry)
    for branch in ("pump", "probe", "conjugate"):
        hits = {hit.id: hit for hit in trace(PART2_TABLE.nodes, rays[branch])}
        for segment in geometry.route(branch):
            if segment.b in ("cell", "cell_exit", "cell_entrance"):
                continue
            link = next(l for l in PART2_TABLE.links
                        if (l.beam, l.a, l.b) == (branch, segment.a, segment.b))
            end, hit = PART2_TABLE.points(link)[-1], hits[segment.b]
            # A tilted beam meets a cube on its diagonal, a hair off its centre.
            assert math.dist(end, (hit.x, hit.y)) < 2.0, (branch, segment.b)
    assert "dm_conj" in {hit.id for hit in trace(PART2_TABLE.nodes, rays["conjugate"])}


def test_sim_table_keeps_calculation_lengths_and_a_similar_drawn_path():
    for a, b in (("dm_probe", "iris_probe"), ("iris_probe", "lens_probe"),
                 ("iris_conj", "lens_conj")):
        drawn, model = PART2_TABLE.link_between(a, b), PART2.link_between(a, b)
        assert (drawn.path_m, drawn.provenance) == (model.path_m, model.provenance)
    scale = PART2_TABLE.display_grid[0] / 0.0254

    def drawn_m(suffix):
        total = 0.0
        for a, b in (("cell_exit", "pbs_out"), ("pbs_out", f"dm_{suffix}"),
                     (f"dm_{suffix}", f"iris_{suffix}"), (f"iris_{suffix}", f"lens_{suffix}")):
            beam = "probe" if suffix == "probe" else "conjugate"
            link = next(l for l in PART2_TABLE.links_for(beam) if (l.a, l.b) == (a, b))
            points = PART2_TABLE.points(link)
            total += sum(math.dist(p, q) for p, q in zip(points, points[1:]))
        return total / scale

    assert (drawn_m("probe") + drawn_m("conj")) / 2 == pytest.approx(cell_to_lens_m(), abs=0.02)


def test_only_the_sim_profile_and_table_are_on_screen():
    assert page.VISIBLE_PROFILES == (PAPER_PROFILE,)
    assert LAB_PROFILE in page.PROFILES
    assert page._table_parts() == TABLES
    assert not any("shield" in node.id for table in TABLES for node in table.nodes)
