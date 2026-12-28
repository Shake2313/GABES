"""Sim's physical table: dated geometry to the D-mirrors, traced beams after them."""

from dataclasses import dataclass, replace
from functools import lru_cache
import json
import math
from pathlib import Path

from .parts import PART2, true_size
from .table import (BEAM_CONJUGATE, BEAM_PROBE, BEAM_PUMP, BEAM_REFERENCE, BEAM_SEED,
                    GEOMETRIC_CENTERLINE, Layout, Link, Node)
from .trace import Ray, links_along


GEOMETRY_LAYOUT_KEY = "part2_sim_gold_physical"
_RECORD = Path(__file__).resolve().parent.parent / "geometry_sim_gold_20261209.json"


@dataclass(frozen=True)
class GeometryOptic:
    id: str
    xy_pitch: tuple[float, float]
    focal_length_mm: float | None
    surface_angle_screen_deg: float | None
    photo_xy_pitch: tuple[float, float] | None
    photo_pick_uncertainty_pitch: float | None


@dataclass(frozen=True)
class GeometrySegment:
    branch: str
    a: str
    b: str
    start_plane: str
    end_plane: str
    start_xy_pitch: tuple[float, float]
    end_xy_pitch: tuple[float, float]
    path_m: float
    provenance: str
    uncertainty_m: float | None


@dataclass(frozen=True)
class SimGoldGeometry:
    layout_key: str
    record_id: str
    pitch_mm: float
    cell_length_m: float
    alignments: tuple[tuple[str, float], ...]
    optics: tuple[GeometryOptic, ...]
    segments: tuple[GeometrySegment, ...]

    def optic(self, node_id):
        for optic in self.optics:
            if optic.id == node_id:
                return optic
        raise KeyError(node_id)

    def route(self, branch):
        segments = tuple(segment for segment in self.segments if segment.branch == branch)
        if not segments:
            raise KeyError(branch)
        return segments

    def angle_deg(self, branch):
        return dict(self.alignments)[branch]


@lru_cache(maxsize=1)
def load_sim_gold_geometry():
    """Read the dated transport geometry without changing the Sim solver routes."""
    with _RECORD.open(encoding="utf-8") as stream:
        record = json.load(stream)
    if record["schema_version"] != "sabes_sim_gold_geometry_v1":
        raise ValueError("unsupported Sim Gold geometry record")

    pitch = record["grid"]["pitch_mm"]
    optics = tuple(GeometryOptic(
        id=node_id,
        xy_pitch=tuple(raw["xy_pitch"]),
        focal_length_mm=raw.get("focal_length_mm"),
        surface_angle_screen_deg=raw.get("surface_angle_screen_deg"),
        photo_xy_pitch=tuple(raw["photo_xy_pitch"]) if "photo_xy_pitch" in raw else None,
        photo_pick_uncertainty_pitch=raw.get("photo_pick_uncertainty_pitch"),
    ) for node_id, raw in record["optics"].items())

    segments = []
    for branch, steps in record["routes"].items():
        previous = None
        for raw in steps:
            step = GeometrySegment(
                branch=branch,
                **{**raw, "start_xy_pitch": tuple(raw["start_xy_pitch"]),
                   "end_xy_pitch": tuple(raw["end_xy_pitch"])},
            )
            if previous is not None and (previous.b != step.a
                                         or previous.end_xy_pitch != step.start_xy_pitch):
                raise ValueError(f"noncontinuous {branch} route at {step.a}")
            if not math.isclose(step.path_m, math.dist(step.start_xy_pitch, step.end_xy_pitch)
                                * pitch / 1000.0, rel_tol=0.0, abs_tol=1e-9):
                raise ValueError(f"inconsistent {branch} length at {step.a}->{step.b}")
            segments.append(step)
            previous = step

    return SimGoldGeometry(
        layout_key=GEOMETRY_LAYOUT_KEY,
        record_id=record["record_id"],
        pitch_mm=pitch,
        cell_length_m=record["reference_conventions"]["cell_length_mm"] / 1000.0,
        alignments=tuple(record["diagram_alignment"]["angle_deg_by_branch"].items()),
        optics=optics,
        segments=tuple(segments),
    )


# Sim's table after the two D-mirrors: hole coordinates (x, y), screen angle.
# Order and folds follow the setup drawing. Spacings are approximate, chosen so
# that the mean drawn path from the cell to the two lenses is about the 0.90 m
# that the detection model uses. They supply no path length. A bench with a
# different continuation (gabes_lab.tools.sabes_setup) stays off this table.
_AFTER_D = {
    "dump": (8.9711, 13.1, 0),
    "iris_probe": (22.5, 13.5, 90),
    "iris_conj": (27.0, 14.3, 90),
    "prism_probe": (22.5, 19.62, -45),
    "prism_conj": (27.0, 18.5, -45),
    "lens_probe": (19.95, 19.62, 0),
    "lens_conj": (20.94, 18.5, 0),
    "bpd": (15.32, 19.06, 180),
    "m_sql_bypass": (-3.0, 15.0, 45),
    "hwp_sql": (15.0, 15.0, 0),
    "bs_sql": (19.6, 15.0, 0),
    "m_sql_conj": (19.6, 17.0, 45),
    "flip_sql_probe": (22.5, 15.0, 45),
    "flip_sql_conj": (27.0, 17.0, 45),
}
_LABELS = {
    "dump": dict(label_dx=34, label_dy=4, label_anchor="start"),
    "iris_probe": dict(label_dx=-24, label_dy=4, label_anchor="end"),
    "iris_conj": dict(label_dx=24, label_dy=4, label_anchor="start"),
    "lens_probe": dict(label_dy=32),
    "lens_conj": dict(label_dy=-23),
    "bpd": dict(label_dy=56),
    "hwp_sql": dict(label_dy=-26),
    "bs_sql": dict(label="SQL PBS", label_dy=-26),
    "flip_sql_probe": dict(label_dx=22, label_dy=4, label_anchor="start"),
    "flip_sql_conj": dict(label_dx=22, label_dy=4, label_anchor="start"),
    "gtp_seed": dict(label_dx=26, label_anchor="start"),
    "hwp_pump": dict(label_dy=-43),
}
_FLIPS = ("flip_sql_probe", "flip_sql_conj")
_FOLDS = ("prism_probe", "prism_conj", "m_sql_conj")


def beam_rays(geometry):
    """Every beam of the physical table, as rays from its first optic."""
    def twin(beam):
        suffix = "probe" if beam == BEAM_PROBE else "conj"
        # The recorded angle is counterclockwise; screen y points down.
        return Ray(beam, "cell", -geometry.angle_deg(beam), "bpd",
                   retracted=_FLIPS, fold=(f"prism_{suffix}",))

    return {
        "pump": Ray(BEAM_PUMP, "col_pump", 180, "dump", reflect=("pbs_in", "pbs_out")),
        "seed": Ray(BEAM_SEED, "col_seed", 180, "cell"),
        "probe": twin(BEAM_PROBE),
        "conjugate": twin(BEAM_CONJUGATE),
        "sql_probe": Ray(BEAM_REFERENCE, "pbs_in", 90, "lens_probe", fold=_FOLDS),
        "sql_conjugate": Ray(BEAM_REFERENCE, "bs_sql", 90, "lens_conj", fold=_FOLDS),
    }


def _display_layout(geometry):
    # The calibration points fix the plot transform only. Segment lengths
    # are read from the dated route record and never inferred from these pixels.
    scale = geometry.pitch_mm * 1.36
    origin = (295.0, 0.0)

    def display(xy):
        x, y = xy
        return (origin[0] + x * scale, origin[1] + y * scale)

    nodes = {}
    for optic in geometry.optics:
        x, y = display(optic.xy_pitch)
        if optic.id in ("cell_entrance", "cell_exit"):
            nodes[optic.id] = Node(optic.id, "", x, y, kind="plane", w=0, h=0)
            continue
        if optic.id == "m_seed_b":
            node = Node(optic.id, "", x, y, kind="mirror", w=22, h=6,
                        note="Second seed steering mirror; shared layout has no separate loss entry.")
        else:
            node = replace(PART2.node(optic.id), x=x, y=y, **_LABELS.get(optic.id, {}))
        if optic.surface_angle_screen_deg is not None:
            node = replace(node, angle=optic.surface_angle_screen_deg)
        if optic.id in ("dm_probe", "dm_conj"):
            # Half-inch D-mirrors sit with their straight edge between the twins,
            # so the first one lets the other beam pass.
            node = replace(
                node, w=scale / 2, h=6, face_shift=-3.0 if optic.id == "dm_probe" else 0.0,
                label="D1" if optic.id == "dm_probe" else "D2",
                note="D-mirror reflection plane from the dated grid reconstruction. "
                     "The existing Sim crossing-angle control uses its legacy 23-inch reference.")
        elif optic.id == "cell":
            node = replace(node, w=64, h=40, label_dy=-30,
                           inner_w=geometry.cell_length_m * 1e3 * 1.36)
        nodes[optic.id] = true_size(node)

    for node_id, (x, y, angle) in _AFTER_D.items():
        x, y = display((x, y))
        if node_id in ("prism_probe", "prism_conj", "m_sql_conj"):
            node = Node(node_id, "", x, y, kind="mirror", w=22, h=6,
                        note="Steering optic; its loss is not entered separately.")
        else:
            node = PART2.node(node_id)
        if node_id == "bpd":
            node = replace(node, w=116, h=78)
        nodes[node_id] = true_size(replace(node, x=x, y=y, angle=angle,
                                           **_LABELS.get(node_id, {})))

    legacy = {(link.beam, link.a, link.b): link for link in PART2.links}
    links = []
    for segment in geometry.segments:
        template = legacy.get((segment.branch, segment.a, segment.b))
        if template is not None:
            carries = template.carries
        elif segment.branch in ("probe", "conjugate"):
            carries = segment.branch
        else:
            carries = "at cell"
        ax, ay = display(segment.start_xy_pitch)
        bx, by = display(segment.end_xy_pitch)
        a, b = nodes[segment.a], nodes[segment.b]
        links.append(Link(
            segment.a, segment.b, segment.branch,
            path_m=segment.path_m, provenance=segment.provenance, carries=carries,
            note=f"{geometry.record_id}: dated plane-to-plane geometry; existing Sim solver retained",
            a_offset=(ax - a.x, ay - a.y), b_offset=(bx - b.x, by - b.y),
            length_kind=GEOMETRIC_CENTERLINE, uncertainty_m=segment.uncertainty_m,
            start_plane=segment.start_plane, end_plane=segment.end_plane,
        ))

    # The recorded segments end at the D-mirrors and the exit PBS. Everything
    # after them is traced and keeps the lengths and notes of the calculation.
    placed = tuple(nodes.values())
    for ray in beam_rays(geometry).values():
        templates = {(link.a, link.b): link for link in PART2.links_for(ray.beam)}
        links.extend(link for link in links_along(placed, ray, templates)
                     if link.a in _AFTER_D or link.b in _AFTER_D)
    return Layout(
        key=geometry.layout_key, title="Part 2 — delivery, the vapour cell, and detection",
        width=1330, height=750, nodes=placed, links=tuple(links),
        legacy_probe_layout=PART2,
        display_grid=(scale, origin[0] % scale, origin[1] % scale),
    )


SIM_GOLD_PHYSICAL_LAYOUT = _display_layout(load_sim_gold_geometry())
