"""Common optical-route, physical-distance, and observation-plane contract (BP1).

Separates schematic drawing coordinates (`Node.x/y`, `Link.via`) from physical
beam routes and observation planes. Never estimates physical lengths from
display coordinates and never silently maps an unmeasured segment (`path_m is
None`) to `0 m`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Optional, Tuple

from ..beamstate import BeamState
from .probe import (
    PICK_TOLERANCE,
    PositionPower,
    _post_cell_mode,
    link_power_record,
    optic_at,
    position_state,
    post_cell_position_power,
    resolve_link_beam,
    stage_power,
)
from .table import (
    BEAM_COMMON,
    BEAM_CONJUGATE,
    BEAM_PROBE,
    BEAM_PUMP,
    BEAM_REFERENCE,
    BEAM_SEED,
    GEOMETRIC_CENTERLINE,
    Layout,
    Link,
    Node,
    polyline_projection,
)

PROVENANCE_UNMEASURED = "unmeasured"
PROVENANCE_MODEL_CONVENTION = "model_convention"

POSITION_RESOLVED = "resolved"
POSITION_REFERENCE_APPROX = "reference_plane_approximation"
POSITION_UNDETERMINED = "position_undetermined"

SIDE_INTERIOR = "interior"
SIDE_BEFORE = "before_element"
SIDE_AFTER = "after_element"
SIDE_CELL_ENTRANCE = "cell_entrance"
SIDE_CELL_EXIT = "cell_exit"
SIDE_CELL_INTERIOR = "cell_interior"

TOOL_INSPECT = "inspect"
TOOL_BEAM_PROBE = "beam_probe"

BRANCH_PRIORITY = (
    BEAM_PROBE,
    BEAM_CONJUGATE,
    BEAM_PUMP,
    BEAM_SEED,
    BEAM_COMMON,
    BEAM_REFERENCE,
)


@dataclass(frozen=True)
class TransverseAxes:
    """Local right-handed transverse coordinate orientation at an observation plane.

    Decoupled from schematic zoom, pan, and layout redraws.
    """
    x_axis: str = "table_horizontal_right"
    y_axis: str = "table_vertical_up"
    z_axis: str = "beam_propagation"
    right_handed: bool = True


DEFAULT_TRANSVERSE_AXES = TransverseAxes()


@dataclass(frozen=True)
class LinkInventoryEntry:
    """Complete provenance record for one Layout Link."""
    layout_key: str
    segment_id: str
    source_node: str
    target_node: str
    branch_id: str
    stage: str
    path_m: Optional[float]
    provenance: str
    position_measurable: bool
    note: str = ""
    length_kind: str = ""
    uncertainty_m: Optional[float] = None
    start_plane: str = ""
    end_plane: str = ""

    def as_dict(self):
        data = asdict(self)
        if not self.length_kind:
            for key in ("length_kind", "uncertainty_m", "start_plane", "end_plane"):
                data.pop(key)
        return data


@dataclass(frozen=True)
class ObservationPlane:
    """Canonical physical observation-plane identifier independent of schematic display."""
    layout_key: str
    branch_id: str
    segment_id: str
    stage: str
    s_m: Optional[float]
    reference_plane: str
    side: str = SIDE_INTERIOR
    element_id: Optional[str] = None
    transverse_axes: TransverseAxes = DEFAULT_TRANSVERSE_AXES
    provenance: str = PROVENANCE_UNMEASURED
    position_status: str = POSITION_UNDETERMINED
    scope: str = ""
    length_kind: str = ""
    uncertainty_m: Optional[float] = None

    @property
    def plane_id(self) -> str:
        s_tag = f"s={self.s_m:.6f}m" if self.s_m is not None else "s=undetermined"
        elem = f":{self.element_id}" if self.element_id else ""
        return f"{self.segment_id}|{self.reference_plane}|{self.side}{elem}|{s_tag}"

    def as_dict(self):
        data = asdict(self)
        data["plane_id"] = self.plane_id
        if not self.length_kind:
            data.pop("length_kind")
            data.pop("uncertainty_m")
        return data


@dataclass(frozen=True)
class PlaneResolution:
    """Resolved observation plane with propagated BeamState and frequency/geometry metadata."""
    plane: ObservationPlane
    beam: Optional[BeamState]
    link: Optional[Link]
    fraction_along: Optional[float]
    display_point: Optional[Tuple[float, float]]
    pick_distance: Optional[float]
    physical_frequency_hz: Optional[float]
    geometry_wavelength_m: Optional[float]
    power: Optional[PositionPower] = None


@dataclass(frozen=True)
class OverlapSelection:
    """Deterministic route-overlap candidate list and selection result."""
    selected: Optional[PlaneResolution]
    candidates: Tuple[PlaneResolution, ...]
    overlap_count: int
    policy: str
    status: str


@dataclass(frozen=True)
class TableClickResolution:
    """Click-collision resolution between optic editing and beam probing."""
    kind: str  # "optic" | "beam" | "empty"
    tool_mode: str
    optic: Optional[Node]
    beam: Optional[OverlapSelection]
    nearby_optic: Optional[Node]


def segment_id(layout_key: str, link: Link) -> str:
    """Stable physical segment ID independent of display coordinates."""
    return f"{layout_key}:{link.beam}:{link.a}->{link.b}"


def link_inventory(layout: Layout) -> Tuple[LinkInventoryEntry, ...]:
    """Inventory every Link with source/branch/stage, path_m, and honest provenance.

    Segments with `path_m is None` are classified as `unmeasured` rather than
    silently collapsed into `0 m` or `nominal`.
    """
    entries = []
    for link in layout.links:
        measurable = link.path_m is not None
        prov = link.provenance if measurable else PROVENANCE_UNMEASURED
        entries.append(LinkInventoryEntry(
            layout_key=layout.key,
            segment_id=segment_id(layout.key, link),
            source_node=link.a,
            target_node=link.b,
            branch_id=link.beam,
            stage=link.carries,
            path_m=link.path_m,
            provenance=prov,
            position_measurable=measurable,
            note=link.note,
            length_kind=link.length_kind,
            uncertainty_m=link.uncertainty_m,
            start_plane=link.start_plane,
            end_plane=link.end_plane,
        ))
    return tuple(entries)


def _physical_freq_and_geom_wavelength(chain, beam: Optional[BeamState]):
    freq_hz = None
    carrier = getattr(chain, "carrier_frequency", None)
    if carrier is not None and hasattr(carrier, "absolute_hz"):
        freq_hz = float(carrier.absolute_hz)
        if beam is not None and beam.lines:
            dominant = max(beam.lines, key=lambda line: line.power_w)
            freq_hz = float(carrier.shifted_hz(dominant.offset_hz).absolute_hz)
    geom_wl = float(beam.mode.wavelength_m) if beam is not None else None
    return freq_hz, geom_wl


def _boundary_from_fraction(link: Link, fraction: float, edge_tol: float = 1e-6):
    if fraction <= edge_tol:
        return SIDE_AFTER, link.a
    if fraction >= 1.0 - edge_tol:
        return SIDE_BEFORE, link.b
    return SIDE_INTERIOR, None


def resolve_segment_plane(*args, **kwargs) -> PlaneResolution:
    """Resolve one Link + position into an ObservationPlane and propagated BeamState.

    Twin beams are cell-exit states; the returned beam carries only the known
    optics passed up to the plane (DAG XP), never the route total. See
    _resolve_segment_plane for the arguments.
    """
    resolution = _resolve_segment_plane(*args, **kwargs)
    if resolution.link is not None and resolution.link.beam in (BEAM_PROBE, BEAM_CONJUGATE):
        scaled = position_state(resolution.beam, resolution.power)
        if scaled is not resolution.beam:
            resolution = replace(resolution, beam=scaled)
    return resolution


def _resolve_segment_plane(
    layout: Layout,
    link: Link,
    chain,
    *,
    s_m: Optional[float] = None,
    fraction: Optional[float] = None,
    side: Optional[str] = None,
    element_id: Optional[str] = None,
    display_point: Optional[Tuple[float, float]] = None,
    pick_distance: Optional[float] = None,
    twin_states=None,
    detection=None,
    calibration=None,
    twin_reference_powers=None,
) -> PlaneResolution:
    """Resolve one Link + position into an ObservationPlane and propagated BeamState.

    Unmeasured segments (`link.path_m is None`, outside the explicit post-lens
    focus convention) report `s_m=None` and `position_status="position_undetermined"`
    rather than silently substituting `0.0 m`.
    """
    if s_m is not None and fraction is not None:
        raise ValueError("specify at most one of s_m or fraction")
    if s_m is not None:
        if link.path_m is None:
            raise ValueError(
                f"{segment_id(layout.key, link)}: cannot place s_m={s_m} on an unmeasured segment")
        if s_m < 0.0 or s_m > link.path_m:
            raise ValueError(
                f"{segment_id(layout.key, link)}: s_m={s_m} outside [0, {link.path_m}]")
        frac = (s_m / link.path_m) if link.path_m > 0.0 else 0.0
    else:
        frac = 0.5 if fraction is None else min(max(float(fraction), 0.0), 1.0)

    if side is None:
        resolved_side, inferred_elem = _boundary_from_fraction(link, frac)
        resolved_elem = element_id if element_id is not None else inferred_elem
    else:
        resolved_side = side
        resolved_elem = element_id

    state = resolve_link_beam(chain, link, twin_states)
    seg_id = segment_id(layout.key, link)
    power = (None if state is None and link.beam not in (BEAM_PROBE, BEAM_CONJUGATE)
             else link_power_record(link, frac, state, twin_states=twin_states,
                                    twin_reference_powers=twin_reference_powers,
                                    calibration=calibration, detection=detection))

    physical = link.length_kind == GEOMETRIC_CENTERLINE
    post_cell = (
        _post_cell_mode(layout.legacy_probe_layout or layout, link, state, frac, detection, calibration)
        if not physical and state is not None and link.beam in (BEAM_PROBE, BEAM_CONJUGATE)
        else None
    )
    if post_cell is not None:
        propagated_state, along_m, scope = post_cell
        if link.path_m is None:
            # Post-lens diode-defocus model convention (lens_probe/conj -> bpd)
            plane = ObservationPlane(
                layout_key=layout.key,
                branch_id=link.beam,
                segment_id=seg_id,
                stage=link.carries,
                s_m=float(along_m),
                reference_plane="post_lens_focus_model",
                side=resolved_side,
                element_id=resolved_elem,
                provenance=PROVENANCE_MODEL_CONVENTION,
                position_status=POSITION_REFERENCE_APPROX,
                scope=scope,
            )
        else:
            plane = ObservationPlane(
                layout_key=layout.key,
                branch_id=link.beam,
                segment_id=seg_id,
                stage=link.carries,
                s_m=float(along_m),
                reference_plane="segment_start_from_cell_centre",
                side=resolved_side,
                element_id=resolved_elem,
                provenance=link.provenance,
                position_status=POSITION_RESOLVED,
                scope=scope,
            )
        freq_hz, geom_wl = _physical_freq_and_geom_wavelength(chain, propagated_state)
        return PlaneResolution(
            plane=plane,
            beam=propagated_state,
            link=link,
            fraction_along=frac,
            display_point=display_point,
            pick_distance=pick_distance,
            physical_frequency_hz=freq_hz,
            geometry_wavelength_m=geom_wl,
            power=power,
        )

    if link.path_m is not None:
        along_m = float(s_m if s_m is not None else link.path_m * frac)
        propagated_state = (
            state.with_mode(state.mode.propagated(along_m))
            if not physical and state is not None and along_m != 0.0
            else state
        )
        reference = (link.end_plane if frac >= 1.0 - 1e-6 else link.start_plane) if physical else "segment_start"
        plane = ObservationPlane(
            layout_key=layout.key,
            branch_id=link.beam,
            segment_id=seg_id,
            stage=link.carries,
            s_m=along_m,
            reference_plane=reference,
            side=resolved_side,
            element_id=resolved_elem,
            provenance=link.provenance,
            position_status=POSITION_REFERENCE_APPROX if physical else POSITION_RESOLVED,
            scope=("diagram centreline distance; existing Sim reference-stage mode"
                   if physical else "propagated along segment with declared path_m"),
            length_kind=link.length_kind,
            uncertainty_m=link.uncertainty_m,
        )
    else:
        # Unmeasured segment: do NOT silently report s_m = 0.0 m.
        propagated_state = state
        plane = ObservationPlane(
            layout_key=layout.key,
            branch_id=link.beam,
            segment_id=seg_id,
            stage=link.carries,
            s_m=None,
            reference_plane="unmeasured_segment_entry_state",
            side=resolved_side,
            element_id=resolved_elem,
            provenance=PROVENANCE_UNMEASURED,
            position_status=POSITION_UNDETERMINED,
            scope="unmeasured segment length; entry stage state returned without inferred propagation",
        )
    freq_hz, geom_wl = _physical_freq_and_geom_wavelength(chain, propagated_state)
    return PlaneResolution(
        plane=plane,
        beam=propagated_state,
        link=link,
        fraction_along=frac,
        display_point=display_point,
        pick_distance=pick_distance,
        physical_frequency_hz=freq_hz,
        geometry_wavelength_m=geom_wl,
        power=power,
    )


def resolve_element_plane(
    layout: Layout,
    element_id: str,
    chain,
    *,
    side: str = SIDE_BEFORE,
    branch: Optional[str] = None,
    s_inside_m: Optional[float] = None,
    twin_states=None,
    detection=None,
    calibration=None,
    twin_reference_powers=None,
) -> PlaneResolution:
    """Resolve an observation plane at an optic boundary or inside the vapor cell.

    For `element_id == "cell"` with `side in ("cell_entrance", "cell_exit",
    "cell_interior")`, preserves the SABES cell-centre-to-entrance (-L/2)
    contract used by `sabes.single_beam.cell_beam_input`.
    """
    layout.node(element_id)  # validates existence
    if element_id == "cell" and side in (
        SIDE_CELL_ENTRANCE, SIDE_CELL_EXIT, SIDE_CELL_INTERIOR
    ):
        from ..calibration import default_calibration

        cal = calibration or default_calibration()
        cell_length_m = float(cal.value("cell_length_mm")) * 1e-3
        arm = branch or BEAM_PUMP
        if arm not in (BEAM_PUMP, BEAM_SEED, BEAM_PROBE, BEAM_CONJUGATE):
            raise ValueError(f"unsupported cell branch {arm!r}")
        if arm in (BEAM_PUMP, BEAM_SEED):
            base_state = getattr(chain, arm)
            stage = "at cell"
        else:
            base_state = (twin_states[arm] if twin_states and arm in twin_states
                          else chain.seed)
            stage = arm
        if side == SIDE_CELL_ENTRANCE:
            s_from_entrance = 0.0
            ref_plane = "cell_entrance"
        elif side == SIDE_CELL_EXIT:
            s_from_entrance = cell_length_m
            ref_plane = "cell_exit"
        else:
            if s_inside_m is None or s_inside_m < 0.0 or s_inside_m > cell_length_m:
                raise ValueError(
                    f"cell_interior requires s_inside_m in [0, {cell_length_m}]")
            s_from_entrance = float(s_inside_m)
            ref_plane = "cell_interior"
        dz_from_centre = s_from_entrance - 0.5 * cell_length_m
        propagated = base_state.with_mode(base_state.mode.propagated(dz_from_centre))
        plane = ObservationPlane(
            layout_key=layout.key,
            branch_id=arm,
            segment_id=f"{layout.key}:{arm}:cell",
            stage=stage,
            s_m=s_from_entrance,
            reference_plane=ref_plane,
            side=side,
            element_id="cell",
            provenance=PROVENANCE_MODEL_CONVENTION,
            position_status=POSITION_REFERENCE_APPROX,
            scope="nominal cell-centre Gaussian propagated by s_from_entrance - L/2",
        )
        freq_hz, geom_wl = _physical_freq_and_geom_wavelength(chain, propagated)
        if arm in (BEAM_PUMP, BEAM_SEED):
            power = stage_power(arm, base_state)
        elif (twin_reference_powers is not None and arm in twin_reference_powers
              and side == SIDE_CELL_EXIT):
            power = post_cell_position_power(arm, reference_power_w=twin_reference_powers[arm],
                                             calibration=calibration, detection=detection)
        else:
            power = PositionPower(
                branch_id=arm, status="unavailable", power_w=None,
                reference_plane="cell exit (parametric gain plane)",
                scope=("the twin power is defined at the cell exit; at the entrance or "
                       "inside it is still building" if side != SIDE_CELL_EXIT
                       else "no reference twin power supplied"))
        return PlaneResolution(
            plane=plane,
            beam=propagated,
            link=None,
            fraction_along=(s_from_entrance / cell_length_m if cell_length_m > 0 else 0.0),
            display_point=None,
            pick_distance=0.0,
            physical_frequency_hz=freq_hz,
            geometry_wavelength_m=geom_wl,
            power=power,
        )

    if side not in (SIDE_BEFORE, SIDE_AFTER):
        raise ValueError(f"side must be {SIDE_BEFORE!r} or {SIDE_AFTER!r}, got {side!r}")

    matches = [
        link for link in layout.links
        if (link.b == element_id if side == SIDE_BEFORE else link.a == element_id)
        and (branch is None or link.beam == branch)
    ]
    if not matches:
        raise KeyError(
            f"{layout.key}: no {'incoming' if side == SIDE_BEFORE else 'outgoing'} "
            f"link for element {element_id!r}" + (f" on branch {branch!r}" if branch else ""))
    matches.sort(key=lambda l: (
        BRANCH_PRIORITY.index(l.beam) if l.beam in BRANCH_PRIORITY else len(BRANCH_PRIORITY),
        segment_id(layout.key, l),
    ))
    chosen = matches[0]
    frac = 1.0 if side == SIDE_BEFORE else 0.0
    return resolve_segment_plane(
        layout, chosen, chain,
        fraction=frac, side=side, element_id=element_id,
        twin_states=twin_states, detection=detection, calibration=calibration,
        twin_reference_powers=twin_reference_powers,
    )


def _branch_rank(branch_id: str) -> int:
    try:
        return BRANCH_PRIORITY.index(branch_id)
    except ValueError:
        return len(BRANCH_PRIORITY)


def probe_candidates_at(
    layout: Layout,
    x: float,
    y: float,
    chain,
    *,
    twin_states=None,
    detection=None,
    calibration=None,
    tolerance: float = PICK_TOLERANCE,
    preferred_branch: Optional[str] = None,
    preferred_segment_id: Optional[str] = None,
    twin_reference_powers=None,
) -> OverlapSelection:
    """Return all beam routes within `tolerance` of `(x, y)` with deterministic selection."""
    hits = []
    for link in layout.links:
        points = layout.points(link)
        closest, distance, fraction = polyline_projection((x, y), points)
        if distance > tolerance:
            continue
        res = resolve_segment_plane(
            layout, link, chain,
            fraction=fraction,
            display_point=closest,
            pick_distance=distance,
            twin_states=twin_states,
            detection=detection,
            calibration=calibration,
            twin_reference_powers=twin_reference_powers,
        )
        if res.beam is None:
            continue
        hits.append(res)

    hits.sort(key=lambda r: (
        round(r.pick_distance or 0.0, 9),
        _branch_rank(r.plane.branch_id),
        r.plane.segment_id,
    ))
    candidates = tuple(hits)
    if not candidates:
        return OverlapSelection(
            selected=None,
            candidates=(),
            overlap_count=0,
            policy="nearest_then_branch_priority",
            status="no_beam_at_point",
        )

    selected = candidates[0]
    policy = "nearest_then_branch_priority"
    if preferred_segment_id is not None:
        for cand in candidates:
            if cand.plane.segment_id == preferred_segment_id:
                selected = cand
                policy = "preferred_segment_id"
                break
    elif preferred_branch is not None:
        for cand in candidates:
            if cand.plane.branch_id == preferred_branch:
                selected = cand
                policy = "preferred_branch"
                break

    status = "single_route" if len(candidates) == 1 else "overlapping_routes"
    return OverlapSelection(
        selected=selected,
        candidates=candidates,
        overlap_count=len(candidates),
        policy=policy,
        status=status,
    )


def resolve_table_click(
    layout: Layout,
    x: float,
    y: float,
    chain,
    *,
    tool_mode: str = TOOL_INSPECT,
    twin_states=None,
    detection=None,
    calibration=None,
    tolerance: float = PICK_TOLERANCE,
    preferred_branch: Optional[str] = None,
    preferred_segment_id: Optional[str] = None,
    twin_reference_powers=None,
) -> TableClickResolution:
    """Resolve click collisions between optic editing and beam-route probing."""
    if tool_mode not in (TOOL_INSPECT, TOOL_BEAM_PROBE):
        raise ValueError(f"tool_mode must be {TOOL_INSPECT!r} or {TOOL_BEAM_PROBE!r}")
    hit_optic = optic_at(layout, x, y)
    beam_hits = probe_candidates_at(
        layout, x, y, chain,
        twin_states=twin_states, detection=detection, calibration=calibration,
        tolerance=tolerance, preferred_branch=preferred_branch,
        preferred_segment_id=preferred_segment_id,
        twin_reference_powers=twin_reference_powers,
    )
    if tool_mode == TOOL_INSPECT:
        if hit_optic is not None and hit_optic.clickable:
            return TableClickResolution(
                kind="optic", tool_mode=tool_mode, optic=hit_optic,
                beam=beam_hits if beam_hits.selected is not None else None,
                nearby_optic=hit_optic,
            )
        if beam_hits.selected is not None:
            return TableClickResolution(
                kind="beam", tool_mode=tool_mode, optic=None,
                beam=beam_hits, nearby_optic=hit_optic,
            )
        if hit_optic is not None:
            return TableClickResolution(
                kind="optic", tool_mode=tool_mode, optic=hit_optic,
                beam=None, nearby_optic=hit_optic,
            )
        return TableClickResolution(
            kind="empty", tool_mode=tool_mode, optic=None, beam=None, nearby_optic=None,
        )

    # TOOL_BEAM_PROBE: beam route takes priority even over an optic body.
    if beam_hits.selected is not None:
        return TableClickResolution(
            kind="beam", tool_mode=tool_mode, optic=None,
            beam=beam_hits, nearby_optic=hit_optic,
        )
    if hit_optic is not None:
        return TableClickResolution(
            kind="optic", tool_mode=tool_mode, optic=hit_optic,
            beam=None, nearby_optic=hit_optic,
        )
    return TableClickResolution(
        kind="empty", tool_mode=tool_mode, optic=None, beam=None, nearby_optic=None,
    )
