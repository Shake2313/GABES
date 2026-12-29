"""One route per beam: the optics it meets, the physical distances and its frame.

The drawing shows the chief ray, turned by the law of reflection. This module
adds the Gaussian frame along the same links and says where each beam comes to a
focus: -Re q behind a lens, which is f for a long Rayleigh range. Distances are
the declared path lengths of the links. A drawing coordinate is never read as a
length, so a link without a length gets no marker and says why.
"""
from dataclasses import dataclass
import math

from gabes.beam_transport import Frame, free_space, thin_lens

from .beamline import incident_collimator_beam, telescope_focals_m
from .calibration import default_calibration
from .detection import DetectionSettings
from .layout.table import BEAM_CONJUGATE, BEAM_PROBE, BEAM_PUMP, BEAM_SEED

LIVE_ORIGIN = ("current collimator beam, propagated forward through the set lenses "
               "(R18b)")
TWIN_ORIGIN = "nominal cell-centre mode; the phase that the atoms add is not included"
UNMEASURED = "the length of this link is not known"
#: A focus is drawn when the beam narrows at least this much on its link.
#: sqrt(2) is one Rayleigh range. Weaker waists are listed, not drawn.
FOCUS_CONTRAST = math.sqrt(2.)


@dataclass(frozen=True)
class RouteLink:
    """One link: the frame at its start and the lens at its end, if any."""
    link: object
    frame: Frame
    start_m: float
    lens_m: float | None = None

    def frame_at(self, distance_m):
        return self.frame.through(free_space(distance_m))[0]


@dataclass(frozen=True)
class Focus:
    """The smallest radius of a beam behind one lens."""
    beam: str
    lens: str
    a: str
    b: str
    distance_m: float               # behind the lens, -Re q
    focal_length_m: float
    radius_m: float
    rayleigh_m: float
    drawn_at: tuple | None          # (x, y) on the drawing
    reason: str                     # why it is not drawn, or ""
    origin: str


@dataclass(frozen=True)
class BeamRoute:
    layout: object
    beam: str
    links: tuple
    origin: str
    stopped: str = ""               # why the route ends before its last link

    def link(self, a, b):
        for item in self.links:
            if (item.link.a, item.link.b) == (a, b):
                return item
        raise KeyError(f"{self.beam}: no link {a} -> {b}")

    def foci(self):
        """The focus behind each lens, on whichever link it falls."""
        found = []
        for index, item in enumerate(self.links):
            if item.lens_m is None or index+1 == len(self.links):
                continue
            behind = self.links[index+1:]
            frame = behind[0].frame
            distance = float(frame.distance_to_waist_m[0])
            if distance <= 0.:
                continue
            found.append(self._focus(item, behind, frame, distance))
        return tuple(found)

    def _focus(self, item, behind, frame, distance):
        travelled, place, spot, reason = 0., behind[0], None, "it lies behind the last known link"
        for step in behind:
            place, length = step, step.link.path_m
            if length is None:
                reason = UNMEASURED
                break
            if distance <= travelled+length:
                contrast = frame.radius_m[0]/frame.waist_radius_m[0]
                if contrast < FOCUS_CONTRAST:
                    reason = "weak waist: the radius hardly changes"
                else:
                    reason = ""
                    spot = point_along(self.layout.points(step.link),
                                       (distance-travelled)/length)
                break
            if step.lens_m is not None:
                reason = f"the next lens {step.link.b} comes first"
                break
            travelled += length
        return Focus(self.beam, item.link.b, place.link.a, place.link.b, distance, item.lens_m,
                     float(frame.waist_radius_m[0]), float(frame.rayleigh_m[0]), spot, reason,
                     self.origin)


def point_along(points, fraction):
    """The point at a fraction of a drawn polyline."""
    spans = [math.dist(a, b) for a, b in zip(points, points[1:])]
    left = min(max(float(fraction), 0.), 1.)*sum(spans)
    for (a, b), span in zip(zip(points, points[1:]), spans):
        if left <= span and span > 0.:
            share = left/span
            return (a[0]+share*(b[0]-a[0]), a[1]+share*(b[1]-a[1]))
        left -= span
    return tuple(points[-1])


def _walk(layout, beam, links, mode, focals_m, origin, travelled=0.):
    """Carry the frame along consecutive links until a length is missing."""
    frame, out, stopped = Frame.from_mode(mode), [], ""
    for link in links:
        lens = focals_m.get(link.b)
        out.append(RouteLink(link, frame, travelled, lens))
        if link.path_m is None:
            stopped = f"{link.a} -> {link.b}: {UNMEASURED}"
            break
        frame = frame.through(free_space(link.path_m))[0]
        travelled += link.path_m
        if lens is not None:
            frame = frame.through(thin_lens(lens))[0]
    return BeamRoute(layout, beam, tuple(out), origin, stopped)


def _chain_of_links(layout, beam, start):
    """The links of a beam from one optic on, each starting where the last ended."""
    links = {link.a: link for link in layout.links_for(beam)}
    here, out = start, []
    while here in links and links[here] not in out:
        out.append(links[here])
        here = links[here].b
    return out


def incident_route(layout, arm, chain, settings=None):
    """Pump or seed from its collimator to the end of the drawn beam.

    Links of a drawing that leaves the way from the collimator to the first
    length open start at the first link with a length; the collimated beam hardly
    changes on that way and the record says that it was left out.
    """
    if arm not in (BEAM_PUMP, BEAM_SEED):
        raise ValueError("the incident route is the pump or the seed")
    links = _chain_of_links(layout, arm, f"col_{arm}")
    known = next((i for i, link in enumerate(links) if link.path_m is not None), len(links))
    origin = LIVE_ORIGIN if not known else LIVE_ORIGIN+f"; {known} links without length left out"
    focals = dict(zip((f"{arm}_l1", f"{arm}_l2"), telescope_focals_m(settings, arm)))
    return _walk(layout, arm, links[known:], incident_collimator_beam(chain, arm).mode, focals,
                 origin)


def wavefront_at_cell(layout, chain, settings=None):
    """{"pump": 1/R, "seed": 1/R} [1/m] at the cell centre from the live lens route.

    Only for a drawing whose links up to the cell have lengths; otherwise the beam
    is missing from the answer.
    """
    out = {}
    for arm in (BEAM_PUMP, BEAM_SEED):
        for item in incident_route(layout, arm, chain, settings).links:
            if item.link.b == "cell" and item.link.path_m is not None:
                out[arm] = float(item.frame_at(item.link.path_m).inverse_curvature_per_m[0])
    return out


def twin_route(layout, beam, chain, detection=None, calibration=None):
    """Probe or conjugate from the cell centre to its photodiode, nominal mode.

    The lengths are those of the detection model, which a display layout keeps
    in ``legacy_probe_layout``.
    """
    if beam not in (BEAM_PROBE, BEAM_CONJUGATE):
        raise ValueError("the twin route is the probe or the conjugate")
    detection = detection or DetectionSettings()
    half_cell = .5e-3*(calibration or default_calibration()).value("cell_length_mm")
    lengths = layout.legacy_probe_layout or layout
    suffix = "probe" if beam == BEAM_PROBE else "conj"
    nodes = ("pbs_out", f"dm_{suffix}", f"iris_{suffix}", f"lens_{suffix}", "bpd")
    links = [lengths.link_between(a, b) for a, b in zip(nodes, nodes[1:])]
    before = half_cell+lengths.path_length_m("cell", "pbs_out")
    focal = 1e-3*(detection.probe_lens_focal_mm if beam == BEAM_PROBE
                  else detection.conjugate_lens_focal_mm)
    return _walk(layout, beam, links, chain.seed.mode.propagated(before),
                 {f"lens_{suffix}": focal}, TWIN_ORIGIN, before)


def focus_markers(layout, chain, settings=None, detection=None, calibration=None):
    """The foci of all four beams of a table, drawn ones first in route order."""
    ids = {node.id for node in layout.nodes}
    found = []
    for arm in (BEAM_PUMP, BEAM_SEED):
        if f"col_{arm}" in ids and f"{arm}_l1" in ids:
            found.extend(incident_route(layout, arm, chain, settings).foci())
    for beam, lens in ((BEAM_PROBE, "lens_probe"), (BEAM_CONJUGATE, "lens_conj")):
        if lens in ids:
            found.extend(twin_route(layout, beam, chain, detection, calibration).foci())
    return tuple(found)


@dataclass(frozen=True)
class Station:
    """One link behind the cell and the optic at its end."""
    link: object
    length_m: float
    optic: str
    lens_m: float | None
    transmission: float
    scope: str = ""


SEED_ALONE = "isolated seed on the probe route; no FWM"


def _drawn_link(layout, beam, link):
    """The link of the shown drawing with a length for the same stretch, else ``link``.

    The folded table has its own distances from the cell to the D-mirrors. A plane
    on it lies where the drawing says, so its lengths go before the nominal ones.
    """
    starts = ("cell_exit",) if link.a == "cell" else (link.a,)
    return next((item for item in layout.links if item.beam == beam and item.b == link.b
                 and item.a in starts and item.path_m is not None), link)


def stations_behind_cell(layout, beam, chain, detection=None, calibration=None):
    """Links from the cell exit to the last known plane of one beam.

    Pump, probe and conjugate take their own way. An isolated ``seed`` takes the
    probe way as a virtual beam. Lengths are those of the shown drawing where it has
    them, otherwise those of the detection model. The lens-to-diode link has no
    measured length: it ends where the detection model puts the diode (nominal waist
    plus defocus).
    """
    from .layout.parts import transmission_of

    detection = detection or DetectionSettings()
    calibration = calibration or default_calibration()
    lengths = layout.legacy_probe_layout or layout
    own = BEAM_PROBE if beam == BEAM_SEED else beam
    first = _drawn_link(layout, own, lengths.link_between("cell", "pbs_out"))
    out = [Station(first, first.path_m, "pbs_out", None,
                   1. if beam == BEAM_PUMP else transmission_of(("pbs_out",), calibration),
                   first.provenance)]
    if beam == BEAM_PUMP:
        return tuple(out)
    for item in twin_route(layout, own, chain, detection, calibration).links:
        link = _drawn_link(layout, own, item.link)
        length, scope = link.path_m, link.provenance
        if length is None:
            length = float(item.frame.distance_to_waist_m[0])+1e-3*detection.pd_defocus_mm
            scope = "nominal post-lens waist / diode-defocus placement"
        out.append(Station(link, length, link.b, item.lens_m,
                           transmission_of((link.b,), calibration), scope))
    return tuple(out)


def carry(beam, stations, a, b, fraction=1.):
    """The exit beam at a point of link a -> b: every optic before it acts once.

    At ``fraction`` 1 the plane is in front of the optic at the end of the link.
    """
    share = min(max(float(fraction), 0.), 1.)
    for station in stations:
        name = f"{station.link.a} -> {station.link.b}"
        here = (station.link.a, station.link.b) == (a, b)
        beam = beam.behind(name, free_space(station.length_m*(share if here else 1.)))
        if here:
            return beam
        beam = beam.behind(station.optic, None if station.lens_m is None
                           else thin_lens(station.lens_m), transmission=station.transmission)
    raise KeyError(f"the link {a} -> {b} is not on this route behind the cell")
