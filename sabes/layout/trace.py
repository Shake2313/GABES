"""
Follow a beam across the drawn table and turn its path into links.

Beams on the physical tables are computed, not typed in: a ray leaves a source,
meets the nearest optic in its way, and mirrors turn it by the law of
reflection. Moving or tilting an optic moves the beam, and a beam that misses
its next optic raises an error instead of being drawn through empty space.

This is chief-ray geometry for the drawing only. Lenses pass the ray straight
through their centre, and nothing here supplies a `path_m`.
"""
from dataclasses import dataclass, replace
import math

from .table import Link

_STOPS = ("source", "detector", "fiber")
_CUBES = ("pbs", "bs_sql")


@dataclass(frozen=True)
class Ray:
    """One beam to follow, from the centre of `start` until it reaches `end`."""
    beam: str
    start: str
    heading_deg: float            # screen angle: 0 right, 90 down
    end: str
    reflect: tuple = ()           # beam splitters that turn this beam
    retracted: tuple = ()         # flip optics out of the beam
    fold: tuple = ()              # mirrors that bend a link without ending it
    stages: tuple = ()            # (optic id, source-chain stage after it)


@dataclass(frozen=True)
class Hit:
    id: str
    x: float
    y: float


def _is_cube(node):
    return node.id.startswith(_CUBES)


def is_mirror(node):
    return node.kind == "mirror" or node.id.startswith("dm_")


def _face(node, heading=0.0):
    """(tangent angle, centre, half length) of the plane where a ray meets a node."""
    if node.kind in _STOPS or node.id == "dump":        # housings face the beam
        return heading + math.pi / 2, (node.x, node.y), min(node.w, node.h) / 2
    if is_mirror(node):
        angle = math.radians(node.angle)
        return angle, (node.x + node.face_shift * math.cos(angle),
                       node.y + node.face_shift * math.sin(angle)), node.w / 2
    if _is_cube(node):
        return math.radians(node.angle + 45), (node.x, node.y), node.w / math.sqrt(2)
    if node.id == "bs_lock":
        return math.radians(node.angle), (node.x, node.y), node.w / 2
    return math.radians(node.angle + 90), (node.x, node.y), max(node.w, node.h) / 2


def _distance(node, x, y, dx, dy):
    """Distance along the ray to a node's plane, or None when the ray misses it."""
    angle, (cx, cy), half = _face(node, math.atan2(dy, dx))
    tx, ty = math.cos(angle), math.sin(angle)
    cross = dx * ty - dy * tx
    if abs(cross) < 1e-6:
        return None
    distance = ((cx - x) * ty - (cy - y) * tx) / cross
    along = (x + distance * dx - cx) * tx + (y + distance * dy - cy) * ty
    return distance if distance > 1e-6 and abs(along) <= half else None


def trace(nodes, ray):
    """The optics a ray meets, in order, each with its point of incidence."""
    by_id = {node.id: node for node in nodes}
    here = by_id[ray.start]
    x, y, heading = here.x, here.y, math.radians(ray.heading_deg)
    hits = [Hit(here.id, x, y)]
    for _ in nodes:
        dx, dy = math.cos(heading), math.sin(heading)
        ahead = [(distance, node) for node in nodes
                 if node.kind != "plane" and node.id not in ray.retracted
                 and node.id != here.id
                 and (distance := _distance(node, x, y, dx, dy)) is not None]
        if not ahead:
            raise ValueError(f"{ray.beam} beam leaves the table after {here.id}")
        distance, here = min(ahead, key=lambda item: item[0])
        if here.kind == "detector":
            distance -= here.w / 2          # stop at the housing, not inside it
        x, y = x + distance * dx, y + distance * dy
        hits.append(Hit(here.id, x, y))
        if here.id == ray.end:
            return tuple(hits)
        if here.kind in _STOPS:
            raise ValueError(f"{ray.beam} beam is blocked by {here.id}")
        if is_mirror(here) or here.id in ray.reflect:
            heading = 2 * _face(here)[0] - heading
    raise ValueError(f"{ray.beam} beam never reaches {ray.end}")


def links_along(nodes, ray, templates={}):
    """Drawn links for a traced ray. Folding mirrors become bends in a link.

    A link in `templates`, keyed by (start, end), keeps its stage, length and
    notes; only the drawn points come from the trace.
    """
    by_id = {node.id: node for node in nodes}
    stages, stage = dict(ray.stages), ""
    links, via, start = [], [], None
    for hit in trace(nodes, ray):
        if hit.id in ray.fold:
            via.append((hit.x, hit.y))
            continue
        if start is not None:
            a, b = by_id[start.id], by_id[hit.id]
            link = templates.get((a.id, b.id)) or Link(a.id, b.id, ray.beam, carries=stage)
            links.append(replace(link, via=tuple(via),
                                 a_offset=(start.x - a.x, start.y - a.y),
                                 b_offset=(hit.x - b.x, hit.y - b.y)))
        stage = stages.get(hit.id, stage)
        start, via = hit, []
    return tuple(links)
