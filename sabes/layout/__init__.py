"""
Where things sit on the table, and how far the light travels between them.

Two coordinate systems that never mix: `display` for drawing, `path` for physics.
See `table.py` for why, and `parts.py` for the Sim et al. layouts.
"""
from .parts import LAYOUTS, PART1, PART2, cell_to_dmirror_m, cell_to_lens_m, get
from .planes import (
    LinkInventoryEntry,
    ObservationPlane,
    OverlapSelection,
    POSITION_REFERENCE_APPROX,
    POSITION_RESOLVED,
    POSITION_UNDETERMINED,
    PROVENANCE_MODEL_CONVENTION,
    PROVENANCE_UNMEASURED,
    PlaneResolution,
    SIDE_AFTER,
    SIDE_BEFORE,
    SIDE_CELL_ENTRANCE,
    SIDE_CELL_EXIT,
    SIDE_CELL_INTERIOR,
    SIDE_INTERIOR,
    TOOL_BEAM_PROBE,
    TOOL_INSPECT,
    TableClickResolution,
    TransverseAxes,
    link_inventory,
    probe_candidates_at,
    resolve_element_plane,
    resolve_segment_plane,
    resolve_table_click,
    segment_id,
)
from .probe import ProbeReading, beam_at, optic_at
from .table import (BEAM_COMMON, BEAM_CONJUGATE, BEAM_PROBE, BEAM_PUMP,
                    BEAM_REFERENCE, BEAM_SEED, Layout, Link, Node)

__all__ = [
    "Layout", "Link", "Node",
    "LAYOUTS", "PART1", "PART2", "get",
    "cell_to_dmirror_m", "cell_to_lens_m",
    "beam_at", "optic_at", "ProbeReading",
    "BEAM_COMMON", "BEAM_PUMP", "BEAM_SEED", "BEAM_PROBE", "BEAM_CONJUGATE",
    "BEAM_REFERENCE",
    "TransverseAxes", "LinkInventoryEntry", "ObservationPlane",
    "PlaneResolution", "OverlapSelection", "TableClickResolution",
    "PROVENANCE_UNMEASURED", "PROVENANCE_MODEL_CONVENTION",
    "POSITION_RESOLVED", "POSITION_REFERENCE_APPROX", "POSITION_UNDETERMINED",
    "SIDE_INTERIOR", "SIDE_BEFORE", "SIDE_AFTER",
    "SIDE_CELL_ENTRANCE", "SIDE_CELL_EXIT", "SIDE_CELL_INTERIOR",
    "TOOL_INSPECT", "TOOL_BEAM_PROBE",
    "segment_id", "link_inventory", "resolve_segment_plane",
    "resolve_element_plane", "probe_candidates_at", "resolve_table_click",
]
