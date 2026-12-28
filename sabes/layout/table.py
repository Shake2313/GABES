"""
The optical table as data: where things sit, and how far the light travels.

Two coordinate systems, deliberately independent.

  display   `Node.x/y/angle` and `Link.via`, in the arbitrary units of the setup
            drawings. Used to render the table. NEVER enters the physics.
  path      `Link.path_m`, the optical path length of a segment in metres, with a
            provenance tag. Used by the physics. NEVER derived from display.

They are allowed to disagree, because the setup drawings are schematics: in
part 2 the pump telescope lenses must sit `f1 + f2 = 450 mm` apart, and nothing
makes the pixel distance agree. Deriving path lengths from drawing coordinates
would quietly corrupt every beam size downstream. Keeping the two apart means a
schematic stays a schematic and the numbers stay honest.

Only segments where the beam meaningfully diverges need a real `path_m`; the
rest carry `None` and are geometry for the eye alone. That is why this does not
require surveying the table with a tape measure.
"""
from dataclasses import dataclass, field
from typing import Optional, Tuple

import math

#: Which beam a segment carries. Doubles as the drawing's colour key.
BEAM_PUMP = "pump"
BEAM_SEED = "seed"
BEAM_PROBE = "probe"
BEAM_CONJUGATE = "conjugate"
BEAM_COMMON = "common"
BEAM_REFERENCE = "reference"

#: Where a `path_m` came from. Same vocabulary as `sabes.calibration`, so the UI
#: can badge a distance the same way it badges a coefficient.
PROVENANCE_DESIGN = "design"
PROVENANCE_MEASURED = "measured"
PROVENANCE_NOMINAL = "nominal"
PROVENANCE_DIAGRAM_ESTIMATE = "diagram_estimate"
GEOMETRIC_CENTERLINE = "geometric_centerline"


@dataclass(frozen=True)
class Node:
    """One thing on the table.

    Two independent honesty flags, and they answer different questions.

    `modelled`  does the physics know what this element *does*? A half-wave
                plate rotates polarization; an optical isolator, as far as this
                model is concerned, does nothing but attenuate.
    `lumped`    is a single transmission the whole story? These and otherwise
                unmodelled components carry a compact * after their label.
                Partial loss/geometry support does not imply a detailed model.

    Loss-only elements carry `transmission_key`, the calibration coefficient for
    per-pass transmission. Devices such as the EOM and etalons use their own
    insertion-loss or peak-transmission model instead.
    """
    id: str
    label: str
    x: float
    y: float
    kind: str = "optic"              # optic | source | detector | cell | fiber
    shape: str = "rect"              # rect | circle
    w: float = 26.0
    h: float = 26.0
    angle: float = 0.0
    modelled: bool = False
    lumped: bool = False
    params: Tuple[str, ...] = ()     # settings fields this optic owns
    transmission_key: str = ""       # calibration coefficient, "" = not tracked
    note: str = ""
    label_dx: float = 0.0            # schematic label placement, never geometry
    label_dy: Optional[float] = None
    label_anchor: str = "middle"
    face_shift: float = 0.0          # drawn body slides along the mirror face (D-mirrors)
    inner_w: float = 0.0             # cell only: drawn vapour length inside the oven

    @property
    def clickable(self):
        """Anything with something to edit: a physics knob or a transmission."""
        return bool(self.params) or bool(self.transmission_key)

    @property
    def component_model_pending(self):
        """Presentation marker; independent of editable controls and losses."""
        return self.lumped or not self.modelled

    @property
    def display_label(self):
        return f"{self.label}*" if self.component_model_pending and self.label else self.label


@dataclass(frozen=True)
class Link:
    """A beam segment between two nodes.

    `carries` names the source-chain stage whose beam state travels this
    segment, which is how a point on the drawing is resolved to real physics.
    Segments downstream of the cell name a twin-beam arm instead.
    """
    a: str
    b: str
    beam: str = BEAM_COMMON
    path_m: Optional[float] = None
    provenance: str = PROVENANCE_NOMINAL
    via: Tuple[Tuple[float, float], ...] = ()
    carries: str = ""
    note: str = ""
    a_offset: Tuple[float, float] = (0.0, 0.0)  # display ports, not path lengths
    b_offset: Tuple[float, float] = (0.0, 0.0)
    length_kind: str = ""
    uncertainty_m: Optional[float] = None
    start_plane: str = ""
    end_plane: str = ""
    guided: bool = False             # light in a fibre: drawn as a cable, never traced

    def __post_init__(self):
        if self.path_m is not None and self.path_m < 0.0:
            raise ValueError(f"{self.a}->{self.b}: negative path length")
        if self.length_kind == GEOMETRIC_CENTERLINE and (
                self.path_m is None or not math.isfinite(self.path_m)
                or not self.start_plane or not self.end_plane):
            raise ValueError(f"{self.a}->{self.b}: geometric length requires two reference planes")
        if self.uncertainty_m is not None and (
                not math.isfinite(self.uncertainty_m) or self.uncertainty_m < 0.0):
            raise ValueError(f"{self.a}->{self.b}: invalid uncertainty")
        if self.provenance not in (PROVENANCE_DESIGN, PROVENANCE_MEASURED,
                                   PROVENANCE_NOMINAL, PROVENANCE_DIAGRAM_ESTIMATE):
            raise ValueError(f"{self.a}->{self.b}: bad provenance "
                             f"{self.provenance!r}")


@dataclass(frozen=True)
class Layout:
    """One drawing's worth of table: part 1 or part 2."""
    key: str
    title: str
    width: float
    height: float
    nodes: Tuple[Node, ...] = ()
    links: Tuple[Link, ...] = ()
    # Display variants can retain the recorded downstream reference-mode model.
    legacy_probe_layout: Optional["Layout"] = field(default=None, repr=False, compare=False)
    display_grid: Optional[Tuple[float, float, float]] = None  # pitch, x and y offsets

    def __post_init__(self):
        ids = [n.id for n in self.nodes]
        duplicates = {i for i in ids if ids.count(i) > 1}
        if duplicates:
            raise ValueError(f"{self.key}: duplicate node ids {sorted(duplicates)}")
        known = set(ids)
        for link in self.links:
            missing = {link.a, link.b} - known
            if missing:
                raise ValueError(
                    f"{self.key}: link {link.a}->{link.b} references unknown "
                    f"node(s) {sorted(missing)}")

    # ---- lookup ----
    def node(self, node_id) -> Node:
        for candidate in self.nodes:
            if candidate.id == node_id:
                return candidate
        raise KeyError(f"{self.key}: no node {node_id!r}")

    def clickable_nodes(self):
        return tuple(n for n in self.nodes if n.clickable)

    def transmission_nodes(self):
        """Nodes with an editable per-pass transmission, in declaration order."""
        return tuple(n for n in self.nodes if n.transmission_key)

    def transmission_along(self, *node_ids, calibration=None, default=1.0):
        """Product of the per-optic transmissions over a route.

        Replaces the one lumped loss coefficient an arm used to carry, so that
        "where did the power go" has an answer per optic instead of per arm.
        """
        total = 1.0
        for node_id in node_ids:
            key = self.node(node_id).transmission_key
            if not key:
                continue
            total *= (default if calibration is None
                      else calibration.value(key, default))
        return total

    def links_for(self, beam):
        return tuple(l for l in self.links if l.beam == beam)

    # ---- geometry ----
    def points(self, link) -> Tuple[Tuple[float, float], ...]:
        """Display polyline for a link: start, waypoints, end."""
        start = self.node(link.a)
        end = self.node(link.b)
        return (
            ((start.x + link.a_offset[0], start.y + link.a_offset[1]),)
            + tuple(link.via)
            + ((end.x + link.b_offset[0], end.y + link.b_offset[1]),)
        )

    def path_length_m(self, *node_ids, default=None):
        """Summed optical path along a chain of nodes.

        Raises rather than guessing when a segment on the requested route has no
        measured or designed length, because silently substituting zero is how a
        beam size goes wrong without anyone noticing.
        """
        total = 0.0
        for a, b in zip(node_ids, node_ids[1:]):
            link = self.link_between(a, b)
            if link.path_m is None:
                if default is None:
                    raise ValueError(
                        f"{self.key}: segment {a}->{b} has no path length; give "
                        f"it one or pass an explicit default")
                total += float(default)
            else:
                total += link.path_m
        return total

    def link_between(self, a, b) -> Link:
        for link in self.links:
            if (link.a, link.b) == (a, b) or (link.a, link.b) == (b, a):
                return link
        raise KeyError(f"{self.key}: no link between {a!r} and {b!r}")

    def unmeasured_links(self):
        """Physics-carrying segments still resting on a nominal number."""
        return tuple(l for l in self.links
                     if l.path_m is not None
                     and l.provenance == PROVENANCE_NOMINAL)


# ---------------------------------------------------------------------------
# Polyline geometry, used to resolve a click into a place on a beam
# ---------------------------------------------------------------------------


def segment_projection(point, start, end):
    """(closest point, distance, fraction along) for a point onto a segment."""
    px, py = point
    ax, ay = start
    bx, by = end
    dx, dy = bx - ax, by - ay
    span = dx * dx + dy * dy
    if span <= 0.0:
        return (ax, ay), math.hypot(px - ax, py - ay), 0.0
    t = ((px - ax) * dx + (py - ay) * dy) / span
    t = min(max(t, 0.0), 1.0)
    cx, cy = ax + t * dx, ay + t * dy
    return (cx, cy), math.hypot(px - cx, py - cy), t


def polyline_projection(point, points):
    """Closest approach of `point` to a polyline.

    Returns (closest point, distance, fraction of total display length). The
    fraction is what maps a click onto a physical distance along the segment.
    """
    if len(points) < 2:
        raise ValueError("a polyline needs at least two points")
    spans = [math.dist(points[i], points[i + 1]) for i in range(len(points) - 1)]
    total = sum(spans)
    best = None
    travelled = 0.0
    for index in range(len(points) - 1):
        closest, distance, t = segment_projection(point, points[index],
                                                  points[index + 1])
        along = travelled + t * spans[index]
        if best is None or distance < best[1]:
            best = (closest, distance, along)
        travelled += spans[index]
    closest, distance, along = best
    return closest, distance, (along / total if total > 0 else 0.0)


def polyline_length(points):
    return sum(math.dist(points[i], points[i + 1])
               for i in range(len(points) - 1))
