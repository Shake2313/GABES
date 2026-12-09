"""Dated photo-grid transport geometry through the two D-mirror reflection planes."""

from dataclasses import dataclass, replace
from functools import lru_cache
import json
import math
from pathlib import Path

from .parts import PART2
from .table import GEOMETRIC_CENTERLINE, Layout, Link, Node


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


# Display-only placements for the legacy Sim reference continuation. These
# move its glyphs beside the folded view without importing current-lab routes.
_REFERENCE_POSITIONS = {
    "dump": (620, 492),
    "m_sql_bypass": (191.4, 535),
    "hwp_sql": (324, 535),
    "bs_sql": (482, 535),
    "flip_sql_probe": (800, 535),
    "flip_sql_conj": (800, 663),
    "iris_probe": (1073, 448),
    "iris_conj": (1230, 448),
    "lens_probe": (1073, 525),
    "lens_conj": (1230, 525),
    "bpd": (1152, 688),
}
_REFERENCE_WAYPOINTS = {
    ("bs_sql", "flip_sql_conj"): ((482, 663),),
    ("flip_sql_probe", "lens_probe"): ((875, 535), (875, 498), (1073, 498)),
    ("flip_sql_conj", "lens_conj"): ((910, 663), (910, 565), (1230, 565)),
    ("lens_probe", "bpd"): ((1073, 637),),
    ("lens_conj", "bpd"): ((1230, 735),),
}
_REFERENCE_OFFSETS = {
    ("lens_probe", "bpd"): (-55, -51),
    ("lens_conj", "bpd"): (55, 47),
}


def _display_layout(geometry):
    # The calibration points fix the plot transform only. Segment lengths
    # are read from the dated route record and never inferred from these pixels.
    scale = geometry.pitch_mm * 1.36
    origin = (295.0, 50.0)

    def display(xy):
        x, y = xy
        return (origin[0] + x * scale, origin[1] + y * scale)

    nodes = {}
    for optic in geometry.optics:
        x, y = display(optic.xy_pitch)
        if optic.id in ("cell_entrance", "cell_exit"):
            node = Node(optic.id, "", x, y, kind="plane", w=0, h=0)
        elif optic.id == "m_seed_b":
            node = Node(optic.id, "", x, y, kind="mirror", w=22, h=6,
                        angle=optic.surface_angle_screen_deg,
                        note="Second seed steering mirror; shared layout has no separate loss entry.")
        else:
            original = PART2.node(optic.id)
            changes = dict(x=x, y=y)
            if optic.id == "gtp_seed":
                changes.update(label_dx=26, label_anchor="start")
            if optic.id == "hwp_pump":
                changes.update(label_dy=-43)
            if optic.surface_angle_screen_deg is not None:
                changes["angle"] = optic.surface_angle_screen_deg
            if optic.id in ("dm_probe", "dm_conj"):
                changes.update(
                    label="D1" if optic.id == "dm_probe" else "D2",
                    note="D-mirror reflection plane from the dated grid reconstruction. "
                         "The existing Sim crossing-angle control uses its legacy 23-inch reference.",
                )
            nodes[optic.id] = replace(original, **changes)
            continue
        nodes[optic.id] = node

    for node_id, (x, y) in _REFERENCE_POSITIONS.items():
        original = PART2.node(node_id)
        if node_id == "dump":
            x = nodes["pbs_out"].x
        elif node_id in ("iris_probe", "lens_probe"):
            x = nodes["dm_probe"].x
        elif node_id in ("iris_conj", "lens_conj"):
            x = nodes["dm_conj"].x
        angle = 90 if node_id.startswith("lens_") else original.angle
        if node_id.startswith(("iris_", "lens_")):
            nodes[node_id] = replace(original, x=x, y=y, angle=angle,
                                     label_dx=20, label_dy=4, label_anchor="start")
        else:
            nodes[node_id] = replace(original, x=x, y=y, angle=angle)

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

    for link in PART2.links:
        edge = (link.a, link.b)
        if link.b != "dump" and link.beam != "reference" and link.a not in _REFERENCE_POSITIONS and link.a not in (
                "dm_probe", "dm_conj"):
            continue
        links.append(replace(
            link, via=_REFERENCE_WAYPOINTS.get(edge, ()),
            a_offset=(0.0, 0.0) if edge == ("pbs_in", "m_sql_bypass") else link.a_offset,
            b_offset=_REFERENCE_OFFSETS.get(edge, link.b_offset),
        ))
    return Layout(
        key=geometry.layout_key, title="Part 2 — delivery, the vapour cell, and detection",
        width=1340, height=805, nodes=tuple(nodes.values()), links=tuple(links),
        legacy_probe_layout=PART2,
        display_grid=(scale, origin[0] % scale, origin[1] % scale),
    )


SIM_GOLD_PHYSICAL_LAYOUT = _display_layout(load_sim_gold_geometry())
