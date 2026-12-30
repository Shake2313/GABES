"""
Resolve a point on the drawing into a real beam.

`beam_at(layout, x, y)` is the whole reason the layout exists: it is what turns a
click into physics, and it is the single input every virtual instrument takes. A
power meter, a beam profiler and a wavemeter differ only in what they do with its
result; an oscilloscope and a spectrum analyser take a photodiode's output, and
the photodiode takes this.

The mode is propagated to the probe point rather than reported at the segment's
start, so a beam profiler dropped halfway down a long arm reads the size the beam
actually has there. That is the difference between a diagram and a simulator.
"""
from dataclasses import asdict, dataclass
from typing import Optional

from gabes import decibel

from ..beamstate import BeamState
from .table import GEOMETRIC_CENTERLINE, Layout, Link, polyline_length, polyline_projection

#: How close a click must land to a beam, in display units, to count as being on
#: it. Generous on purpose: the drawn stroke is a visual encoding rather than the
#: beam's true width, so demanding pixel accuracy would just be annoying.
PICK_TOLERANCE = 14.0


# R17a: the power at a position is not the route's total transmission.
POWER_AT_POSITION = "power_at_position"
POWER_STAGE_STATE = "stage_state"
POWER_UNKNOWN_TOTAL_ONLY = "unknown_total_only"
POWER_UNAVAILABLE = "unavailable"
TWIN_REFERENCE_PLANE = "cell exit (parametric gain plane)"


@dataclass(frozen=True)
class PositionPower:
    """Power at one plane, kept apart from the route's end-to-end transmission.

    ``power_w`` is None when the position cannot be resolved (only a route total
    is known). ``applied_*`` list the known transmissions between the reference
    plane and this plane; ``route_total_transmission`` is the reference-to-
    detector product including any factor not located on an optic.
    """
    branch_id: str
    status: str
    power_w: Optional[float]
    reference_plane: str
    reference_power_w: Optional[float] = None
    applied_elements: tuple = ()
    applied_transmission: Optional[float] = None
    route_total_transmission: Optional[float] = None
    unlocated_factor: Optional[float] = None
    leakage_w: Optional[float] = None
    scope: str = ""

    def as_dict(self):
        data = asdict(self)
        data["applied_elements"] = list(self.applied_elements)
        return data


def _post_cell_route(branch):
    from .parts import ROUTE_POST_CELL_CONJUGATE, ROUTE_POST_CELL_PROBE

    return {"probe": ROUTE_POST_CELL_PROBE, "conjugate": ROUTE_POST_CELL_CONJUGATE}[branch]


def _route_total(branch, calibration, detection):
    """Reference-to-detector transmission and its unlocated part for one twin arm."""
    from ..calibration import default_calibration
    from ..detection import DetectionSettings, post_cell_arm_transmission

    return post_cell_arm_transmission(_post_cell_route(branch),
                                      calibration or default_calibration(),
                                      detection or DetectionSettings())


def post_cell_position_power(branch, *, reference_power_w, passed=(), at_detector=False,
                             calibration=None, detection=None):
    """Twin power after the optics in ``passed`` (in route order), from the cell exit.

    Known per-optic transmissions apply where the optic sits. A factor known
    only for the whole route (the fitted post-cell residual) applies at the
    detector only. When only a route total is known (a transmission override),
    intermediate positions are unknown, not scaled by the total.
    """
    from ..calibration import default_calibration
    from ..detection import DetectionSettings
    from .parts import transmission_of

    calibration = calibration or default_calibration()
    detection = detection or DetectionSettings()
    route = _post_cell_route(branch)
    passed = tuple(passed)
    if passed != route[:len(passed)]:
        raise ValueError(f"{branch}: optics {passed} are not a prefix of the route {route}")
    total, unlocated, total_only = _route_total(branch, calibration, detection)
    reference = None if reference_power_w is None else float(reference_power_w)
    leakage = (decibel.dbm_to_watt(detection.pump_leakage_dbm) if at_detector else None)
    common = dict(branch_id=branch, reference_plane=TWIN_REFERENCE_PLANE,
                  reference_power_w=reference, route_total_transmission=total,
                  unlocated_factor=unlocated, leakage_w=leakage)
    if reference is None:
        return PositionPower(status=POWER_UNAVAILABLE, power_w=None,
                             scope="no reference power at the cell exit", **common)
    if at_detector:
        elements = route
        return PositionPower(status=POWER_AT_POSITION, power_w=reference*total,
                             applied_elements=elements, applied_transmission=total,
                             scope=("detector: whole route" + (" total (override)" if total_only else
                                    ", including the unlocated post-cell factor")
                                    + "; pump leakage is reported separately"), **common)
    if total_only and passed:
        return PositionPower(status=POWER_UNKNOWN_TOTAL_ONLY, power_w=None,
                             applied_elements=(), applied_transmission=None,
                             scope="only the route total is known; the power here is undetermined",
                             **common)
    known = transmission_of(passed, calibration) if passed else 1.0
    return PositionPower(status=POWER_AT_POSITION, power_w=reference*known,
                         applied_elements=passed, applied_transmission=known,
                         scope=("cell exit" if not passed else
                                "known optics up to here; the unlocated post-cell factor "
                                "is applied at the detector only"), **common)


def stage_power(branch, state):
    """Power of a chain stage state (pump, seed, common, reference) where it is drawn."""
    return PositionPower(branch_id=branch, status=POWER_STAGE_STATE,
                         power_w=None if state is None else float(state.total_power_w),
                         reference_plane="source chain stage",
                         scope="stage power of the source chain at this route")


def cell_exit_reference(branch, twin_states=None, twin_reference_powers=None):
    """Twin power at the cell exit: the supplied reference, else the twin state's total.

    Twin states are cell-exit states (gain applied, no post-cell loss; DAG XP), so
    their total is the cell-exit reference. None when neither is known."""
    if twin_reference_powers is not None and branch in twin_reference_powers:
        return twin_reference_powers[branch]
    if twin_states and branch in twin_states and twin_states[branch] is not None:
        return float(twin_states[branch].total_power_w)
    return None


def position_state(state, record):
    """The twin state at a probed plane: the cell-exit state times the known optics
    passed up to it (DAG XP). Unchanged when the plane is the cell exit or when its
    power is undetermined (the record then says so; nothing is scaled by a total)."""
    if (state is None or record is None or record.status != POWER_AT_POSITION
            or record.applied_transmission is None or not record.applied_elements):
        return state
    return state.scaled(record.applied_transmission)


def link_power_record(link, fraction, state, *, twin_states=None, twin_reference_powers=None,
                      calibration=None, detection=None, edge_tol=1e-6):
    """Power record at a point on a drawn link, with its basis stated."""
    branch = link.beam
    if branch not in ("probe", "conjugate"):
        return stage_power(branch, state)
    reference = cell_exit_reference(branch, twin_states, twin_reference_powers)
    if reference is None:
        return PositionPower(branch_id=branch, status=POWER_UNAVAILABLE, power_w=None,
                             reference_plane="none",
                             scope="no solved twin state; the seed mode is shown without twin power")
    route = _post_cell_route(branch)
    if link.a == "cell":
        if fraction >= 1.0-edge_tol:
            return post_cell_position_power(branch, reference_power_w=reference,
                                            calibration=calibration, detection=detection)
        return PositionPower(branch_id=branch, status=POWER_UNAVAILABLE, power_w=None,
                             reference_plane=TWIN_REFERENCE_PLANE, reference_power_w=reference,
                             scope="inside the cell the twin power is still building; "
                                   "only the cell exit is resolved")
    from .parts import route_through

    if link.a == "cell_exit":
        passed = ()
    elif link.a in route:
        passed = route_through(route, link.a)
    else:
        return PositionPower(branch_id=branch, status=POWER_UNAVAILABLE, power_w=None,
                             reference_plane=TWIN_REFERENCE_PLANE, reference_power_w=reference,
                             scope=f"{link.a} is not on the {branch} post-cell route")
    at_detector = link.b == route[-1] and fraction >= 1.0-edge_tol
    return post_cell_position_power(branch, reference_power_w=reference, passed=passed,
                                    at_detector=at_detector, calibration=calibration,
                                    detection=detection)


@dataclass(frozen=True)
class ProbeReading:
    """What sits at a probed point on the table."""
    link: Link
    beam: BeamState
    distance_along_m: float
    fraction_along: float
    display_point: tuple
    pick_distance: float
    mode_scope: str = ""
    power_record: Optional[PositionPower] = None

    @property
    def beam_name(self):
        return self.link.beam

    @property
    def radius_m(self):
        return self.beam.mode.radius_m

    @property
    def power_w(self):
        return self.beam.total_power_w


#: A link's beam maps onto the source chain's path. Both arms have a stage named
#: "at cell", so keying stages by name alone silently hands back the wrong beam.
_BEAM_TO_CHAIN_PATH = {
    "pump": "pump",
    "seed": "seed",
    "common": "common",
    "reference": "reference",
}


def beam_states_by_stage(chain):
    """{(path, stage name): BeamState} for the source chain."""
    return {(stage.path, stage.name): stage.beam for stage in chain.stages}


def resolve_link_beam(chain, link, twin_states=None):
    """The BeamState travelling a link, or None if nothing is known about it.

    `twin_states` lets the caller supply probe/conjugate states once the solve
    has produced gains; without it the twins fall back to the seed as it leaves
    the cell, which is the right *mode* but not the right power. Twin states are
    cell-exit states; position_state applies the optics passed after the cell.
    """
    if link.beam in ("probe", "conjugate"):
        if twin_states and link.beam in twin_states:
            return twin_states[link.beam]
        return chain.seed
    if not link.carries:
        return None
    path = _BEAM_TO_CHAIN_PATH.get(link.beam)
    if path is None:
        return None
    states = beam_states_by_stage(chain)
    state = states.get((path, link.carries))
    if state is None:
        # Common-path stages are shared, so an arm may legitimately point at one.
        state = states.get(("common", link.carries))
    return state


def _post_cell_mode(layout, link, beam, fraction, detection, calibration):
    """Twin mode at a probe point, using the detector geometry conventions.

    Each resolved twin state starts at the nominal cell-centre mode plane.
    Propagating just the current link would repeatedly reset it there. Include
    the full preceding route, and apply the collection lens before a PD probe.
    """
    from ..calibration import default_calibration
    from ..detection import DetectionSettings

    calibration = calibration or default_calibration()
    detection = detection or DetectionSettings()
    suffix = "probe" if link.beam == "probe" else "conj"
    route = ("cell", "pbs_out", f"dm_{suffix}", f"iris_{suffix}",
             f"lens_{suffix}", "bpd")
    try:
        start_index = route.index(link.a)
    except ValueError:
        return None
    if start_index == len(route) - 1 or route[start_index + 1] != link.b:
        return None
    before = layout.path_length_m(*route[:start_index + 1])
    before += 0.5 * calibration.value("cell_length_mm") * 1e-3
    mode = beam.mode.propagated(before)
    if link.a == f"lens_{suffix}":
        focal_mm = (detection.probe_lens_focal_mm if suffix == "probe"
                    else detection.conjugate_lens_focal_mm)
        mode = mode.through_thin_lens(focal_mm * 1e-3)
        # The detector model places the diode at the post-lens waist plus its
        # explicit defocus. This distance is an optical-model convention, not
        # a surveyed path extracted from schematic coordinates.
        along_m = fraction * (-mode.z_m + detection.pd_defocus_mm * 1e-3)
        scope = "nominal post-lens waist / diode-defocus placement"
    else:
        along_m = 0.0 if link.path_m is None else link.path_m * fraction
        scope = "nominal cell-centre mode; output-end route distances"
    return beam.with_mode(mode.propagated(along_m)), along_m, scope


def beam_at(layout: Layout, x, y, chain, *, twin_states=None,
            detection=None, calibration=None,
            tolerance=PICK_TOLERANCE, twin_reference_powers=None) -> Optional[ProbeReading]:
    """Nearest beam to a display point, with its mode propagated to that point.

    Returns None when the click is not on any beam -- which is a legitimate
    answer, not an error: most of an optical table is empty.
    """
    best = None
    for link in layout.links:
        points = layout.points(link)
        closest, distance, fraction = polyline_projection((x, y), points)
        if distance > tolerance:
            continue
        if best is None or distance < best[1]:
            best = (link, distance, closest, fraction)
    if best is None:
        return None

    link, distance, closest, fraction = best
    state = resolve_link_beam(chain, link, twin_states)
    if state is None:
        return None

    physical = link.length_kind == GEOMETRIC_CENTERLINE
    post_cell = (_post_cell_mode(layout.legacy_probe_layout or layout, link, state,
                                fraction, detection, calibration)
                 if not physical and link.beam in ("probe", "conjugate") else None)
    if physical:
        along_m = link.path_m * fraction
        scope = "Diagram centreline distance; beam mode from the existing Sim reference stage"
    elif post_cell is not None:
        state, along_m, scope = post_cell
    else:
        # No physical length means no inferred propagation on the SQL bypass
        # or other unmeasured segments.
        along_m = 0.0 if link.path_m is None else link.path_m * fraction
        if along_m:
            state = state.with_mode(state.mode.propagated(along_m))
        scope = ""

    power = link_power_record(link, fraction, state, twin_states=twin_states,
                              twin_reference_powers=twin_reference_powers,
                              calibration=calibration, detection=detection)
    if link.beam in ("probe", "conjugate"):
        state = position_state(state, power)
    return ProbeReading(link=link, beam=state, distance_along_m=along_m,
                        fraction_along=fraction, display_point=closest,
                        pick_distance=distance, mode_scope=scope, power_record=power)


def optic_at(layout: Layout, x, y):
    """Node whose drawn body contains a point, preferring clickable ones."""
    hits = []
    for node in layout.nodes:
        if node.kind == "plane":
            continue
        half_w = max(node.w, 10.0) / 2.0
        half_h = max(node.h, 10.0) / 2.0
        if abs(x - node.x) <= half_w and abs(y - node.y) <= half_h:
            hits.append(node)
    if not hits:
        return None
    clickable = [n for n in hits if n.clickable]
    return (clickable or hits)[0]


def display_scale_m_per_unit(layout: Layout):
    """Metres of optical path per display unit, per link that has both.

    Diagnostic, not a conversion: a schematic has no single scale, and the spread
    this reports is exactly why display coordinates are never used as distances.
    """
    ratios = {}
    for link in layout.links:
        if link.path_m is None:
            continue
        span = polyline_length(layout.points(link))
        if span > 0:
            ratios[(link.a, link.b)] = link.path_m / span
    return ratios
