"""Diagnostic Gaussian transport on the folded Sim Gold input arms.

The launch is inferred from the weak-focus hypothesis recorded in the
2026-12-09 SABES decision. Distances are geometric centerline lengths.
Mirrors and plane-parallel elements contribute no Gaussian optical power;
this model takes the entrance-to-center route as free space.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from gabes import beam_transport
from gabes.schemes.fwm.common import W_PROBE, W_PUMP

from .beamline import WAVELENGTH_M
from .beamstate import GaussianMode
from .devices import FiberCollimator
from .layout.lab_sim_gold import load_sim_gold_geometry
from .layout.planes import (
    ObservationPlane,
    POSITION_REFERENCE_APPROX,
    SIDE_AFTER,
    SIDE_BEFORE,
    SIDE_CELL_ENTRANCE,
    SIDE_CELL_INTERIOR,
    SIDE_INTERIOR,
    segment_id,
)
from .layout.table import BEAM_PROBE, BEAM_PUMP, BEAM_SEED, GEOMETRIC_CENTERLINE, Link

_WAIST_PROVENANCE = "Nominal Sim FWM 1/e² radius, imposed as a waist at cell center"
_LAUNCH_PROVENANCE = "Back-propagated from the assumed waist at cell center (2026-12-09)"


@dataclass(frozen=True)
class GaussianPlaneSample:
    """A mode at a geometric distance from the collimator exit, in metres."""

    z_m: float
    mode: GaussianMode
    plane: ObservationPlane | None = None

    @property
    def radius_m(self):
        return self.mode.radius_m

    @property
    def inverse_curvature_per_m(self):
        """Negative for convergence, zero for a planar wavefront."""
        return beam_transport.inverse_curvature_per_m(self.mode.q)

    @property
    def curvature_m(self):
        value = self.inverse_curvature_per_m
        # ABCD round-off at the imposed waist should display as planar.
        return math.inf if math.isclose(value, 0.0, abs_tol=1e-12) else 1.0 / value


@dataclass(frozen=True)
class _Segment:
    start: ObservationPlane
    end: ObservationPlane
    z_m: float
    path_m: float
    nominal_path_m: float
    mode: GaussianMode

    def sample(self, distance_m, plane=None):
        return GaussianPlaneSample(
            self.z_m + distance_m, self.mode.propagated(distance_m), plane)


@dataclass(frozen=True)
class GaussianTrace:
    arm: str
    planes: tuple[GaussianPlaneSample, ...]
    waist_m: float
    nominal_waist_m: float
    waist_uncertainty_m: float | None
    telescope_gap_m: float
    nominal_telescope_gap_m: float
    telescope_gap_uncertainty_m: float | None
    wavelength_m: float
    m2: float
    gap_provenance: str
    waist_provenance: str
    launch_provenance: str
    entrance_q_error_m: float
    _segments: tuple[_Segment, ...]

    @property
    def launch(self):
        return self.planes[0]

    @property
    def entrance(self):
        return self.planes[-2]

    @property
    def cell_centre(self):
        return self.planes[-1]

    @property
    def effective_wavelength_m(self):
        return self.launch.mode.wavelength_eff_m

    def samples(self, samples_per_segment=80):
        """Keep both sides of a lens at its z to retain the curvature jump."""
        if samples_per_segment < 2:
            raise ValueError("each segment requires at least two samples")
        return tuple(
            segment.sample(segment.path_m * i / (samples_per_segment - 1))
            for segment in self._segments
            for i in range(samples_per_segment)
        )

    def at_plane(self, plane: ObservationPlane) -> GaussianPlaneSample | None:
        """Interpolate a BP1 pick within this arm through the cell centre.

        Canvas positions on a segment displaced in a gap scenario retain
        their fraction along that segment. BP1 cell coordinates are axial
        depths; the inclined seed travels a slightly longer geometric path.
        """
        entrance = self.entrance.plane
        if (plane.layout_key, plane.branch_id) != (entrance.layout_key, entrance.branch_id):
            return None
        if plane.s_m is None or not math.isfinite(plane.s_m):
            return None
        if plane.segment_id == entrance.segment_id:
            centre = self.cell_centre.plane.s_m
            if plane.side == SIDE_CELL_ENTRANCE and plane.s_m == 0.0:
                return self.entrance
            if plane.side == SIDE_CELL_INTERIOR and 0.0 <= plane.s_m <= centre:
                segment = self._segments[-1]
                return segment.sample(segment.path_m * (plane.s_m / centre), plane)
            return None
        for segment in self._segments:
            if plane.segment_id != segment.start.segment_id:
                continue
            if not 0.0 <= plane.s_m <= segment.nominal_path_m:
                return None
            if plane.side in (SIDE_BEFORE, SIDE_AFTER):
                boundary = segment.end if plane.side == SIDE_BEFORE else segment.start
                same_boundary = math.isclose(
                    plane.s_m, boundary.s_m, abs_tol=1e-6 * segment.nominal_path_m)
                if not same_boundary or plane.element_id != boundary.element_id:
                    return None
            elif plane.side != SIDE_INTERIOR:
                return None
            return segment.sample(
                segment.path_m * (plane.s_m / segment.nominal_path_m), plane)
        return None

    def sensitivity_cases(self):
        """One-at-a-time parameter offsets, not estimated confidence intervals."""
        cases = []
        for name, centre, radius in (
            ("telescope_gap_m", self.telescope_gap_m, self.telescope_gap_uncertainty_m),
            ("waist_m", self.waist_m, self.waist_uncertainty_m),
        ):
            if radius:
                for sign, mark in ((-1, "−"), (1, "+")):
                    settings = {"waist_m": self.waist_m, "telescope_gap_m": self.telescope_gap_m}
                    settings[name] = centre + sign * radius
                    cases.append((f"{name} {mark}", trace_sim_gold_gaussian(
                        self.arm, m2=self.m2, wavelength_m=self.wavelength_m,
                        telescope_gap_uncertainty_m=0.0,
                        **settings,
                    )))
        return tuple(cases)


def _plane(layout_key, segment, *, end, changed):
    link = Link(a=segment.a, b=segment.b, beam=segment.branch)
    return ObservationPlane(
        layout_key=layout_key, branch_id=segment.branch,
        segment_id=segment_id(layout_key, link), stage="gaussian_diagnostic",
        s_m=segment.path_m if end else 0.0,
        reference_plane=segment.end_plane if end else segment.start_plane,
        side=SIDE_BEFORE if end else SIDE_AFTER,
        element_id=segment.b if end else segment.a,
        provenance="gap_scenario" if changed else segment.provenance,
        position_status=POSITION_REFERENCE_APPROX,
        length_kind=GEOMETRIC_CENTERLINE, uncertainty_m=segment.uncertainty_m,
    )


def _route(branch, telescope_gap_m):
    """The collimator-to-cell route with the second lens moved by a gap override."""
    geometry = load_sim_gold_geometry()
    first, second = f"{branch}_l1", f"{branch}_l2"
    route = geometry.route(branch)
    start = next(i for i, station in enumerate(route) if station.a == f"col_{branch}")
    stop = next(i for i, station in enumerate(route) if station.b == "cell")
    route = route[start:stop + 1]
    gap_idx = next(i for i, station in enumerate(route) if (station.a, station.b) == (first, second))
    paths = [station.path_m for station in route]
    nominal_gap = paths[gap_idx]
    gap = float(nominal_gap if telescope_gap_m is None else telescope_gap_m)
    shift = gap - nominal_gap
    paths[gap_idx] = gap
    paths[gap_idx + 1] -= shift
    if not math.isfinite(gap) or min(paths) <= 0.0:
        raise ValueError("the lens gap must keep the second lens between its neighbours")
    return geometry, route, paths, gap_idx, nominal_gap, gap


def _forward(geometry, branch, route, paths, focals, mode):
    """Shared forward q transport from the collimator exit to the cell centre.

    Returns the segments and the named planes (launch, both sides of each
    lens, cell entrance, cell centre) on one continuous z axis.
    """
    layout_key = geometry.layout_key
    segments = []
    z_m = 0.0
    for station, distance in zip(route, paths):
        changed = distance != station.path_m
        begin = _plane(layout_key, station, end=False, changed=changed)
        end = _plane(layout_key, station, end=True, changed=changed)
        segment = _Segment(begin, end, z_m, distance, station.path_m, mode)
        segments.append(segment)
        z_m += distance
        mode = mode.propagated(distance)
        if station.b in focals:
            mode = mode.through_thin_lens(focals[station.b])

    def cell_plane(side, depth_m):
        return ObservationPlane(
            layout_key=layout_key, branch_id=branch, segment_id=f"{layout_key}:{branch}:cell",
            stage="at cell", s_m=depth_m, reference_plane=side, side=side, element_id="cell",
            provenance=route[-1].provenance, position_status=POSITION_REFERENCE_APPROX,
            scope="passive free-space Gaussian with assumed waist at cell center",
        )

    cell = segments[-1]
    axial_half_m = next(station.path_m for station in geometry.route(BEAM_PUMP)
                        if station.a == "cell_entrance" and station.b == "cell")
    planes = [segments[0].sample(0.0, segments[0].start)]
    for index, station in enumerate(route):
        if station.b in focals:
            before = segments[index]
            after = segments[index + 1]
            planes.extend((before.sample(before.path_m, before.end),
                           after.sample(0.0, after.start)))
    planes.extend((
        cell.sample(0.0, cell_plane(SIDE_CELL_ENTRANCE, 0.0)),
        cell.sample(cell.path_m, cell_plane(SIDE_CELL_INTERIOR, axial_half_m)),
    ))
    return segments, planes


def trace_sim_gold_gaussian(
    arm, *, waist_m=None, telescope_gap_m=None, m2=None, wavelength_m=None,
    waist_uncertainty_m=None, telescope_gap_uncertainty_m=None,
) -> GaussianTrace:
    """Back-propagate then retrace the pump or incoming probe (BP1 seed).

    A gap override moves the second lens along the ray while retaining the
    first lens and all the other stations. The nominal diagram estimate
    supplies a gap sensitivity range; the waist uncertainty is unreported.
    All lengths are in metres and M² is the embedded-Gaussian quality factor.
    This is the fixed incident display (R18a): edits upstream of the cell do
    not change the imposed cell-centre waist.
    """
    branch = BEAM_SEED if arm in (BEAM_SEED, BEAM_PROBE) else arm
    if branch not in (BEAM_PUMP, BEAM_SEED):
        raise ValueError("arm must be 'pump', 'probe', or 'seed'")
    nominal_waist = W_PUMP if branch == BEAM_PUMP else W_PROBE
    waist = float(nominal_waist if waist_m is None else waist_m)
    wavelength = float(WAVELENGTH_M if wavelength_m is None else wavelength_m)
    quality = float(FiberCollimator.m2 if m2 is None else m2)
    if not all(math.isfinite(value) and value > 0.0 for value in (waist, wavelength, quality)):
        raise ValueError("waist, wavelength and M² must be finite and positive")
    if quality < 1.0:
        raise ValueError("M² cannot be below 1")

    geometry, route, paths, gap_idx, nominal_gap, gap = _route(branch, telescope_gap_m)
    first, second = f"{branch}_l1", f"{branch}_l2"
    focals = {lens: geometry.optic(lens).focal_length_mm * 1e-3 for lens in (first, second)}
    gap_uncertainty = (
        route[gap_idx].uncertainty_m if telescope_gap_uncertainty_m is None
        else float(telescope_gap_uncertainty_m)
    )
    waist_uncertainty = None if waist_uncertainty_m is None else float(waist_uncertainty_m)
    for label, bound, limit in (
        ("gap", gap_uncertainty, min(gap, paths[gap_idx + 1])),
        ("waist", waist_uncertainty, waist),
    ):
        if bound is not None and (not math.isfinite(bound) or not 0.0 <= bound < limit):
            raise ValueError(f"{label} uncertainty must keep both scenarios physically valid")

    centre_mode = GaussianMode(waist_m=waist, wavelength_m=wavelength, m2=quality)
    mode = centre_mode
    for segment, distance in reversed(tuple(zip(route, paths))):
        if segment.b in focals:
            mode = mode.through_thin_lens(-focals[segment.b])
        mode = mode.propagated(-distance)

    segments, planes = _forward(geometry, branch, route, paths, focals, mode)
    cell = segments[-1]
    return GaussianTrace(
        arm=BEAM_PROBE if branch == BEAM_SEED else branch, planes=tuple(planes),
        waist_m=waist, nominal_waist_m=nominal_waist,
        waist_uncertainty_m=waist_uncertainty, telescope_gap_m=gap,
        nominal_telescope_gap_m=nominal_gap, telescope_gap_uncertainty_m=gap_uncertainty,
        wavelength_m=wavelength, m2=quality,
        gap_provenance=("User gap scenario" if telescope_gap_m is not None
                        else "Folded geometry from table-hole estimates"),
        waist_provenance=("User waist scenario at cell center" if waist_m is not None
                          else _WAIST_PROVENANCE),
        launch_provenance=_LAUNCH_PROVENANCE,
        entrance_q_error_m=abs(planes[-2].mode.q - centre_mode.propagated(-cell.path_m).q),
        _segments=tuple(segments),
    )


# R18b: the same q transport driven forward by the current incident beam and
# the current lenses and distances. Nothing is imposed at the cell.
LIVE_LAUNCH_PROVENANCE = ("Current incident beam at the collimator exit, propagated forward "
                          "through the current lenses and distances (R18b)")
LIVE_WAIST_PROVENANCE = "Cell-centre mode from forward propagation; not imposed"


def propagate_sim_gold_gaussian(arm, launch_mode, *, focal_lengths_m=None, telescope_gap_m=None,
                                launch_provenance=LIVE_LAUNCH_PROVENANCE) -> GaussianTrace:
    """Forward transport of ``launch_mode`` (collimator exit) to the cell centre.

    ``focal_lengths_m`` may give ``{"l1": f1, "l2": f2}`` in metres (default:
    the folded geometry record); ``telescope_gap_m`` moves the second lens as
    in the fixed trace. Pump and seed are independent calls. The planes keep
    the fixed trace's IDs and z axis, so both can be compared plane by plane.
    """
    branch = BEAM_SEED if arm in (BEAM_SEED, BEAM_PROBE) else arm
    if branch not in (BEAM_PUMP, BEAM_SEED):
        raise ValueError("arm must be 'pump', 'probe', or 'seed'")
    if not isinstance(launch_mode, GaussianMode):
        raise TypeError("launch_mode must be a GaussianMode at the collimator exit")
    geometry, route, paths, gap_idx, nominal_gap, gap = _route(branch, telescope_gap_m)
    first, second = f"{branch}_l1", f"{branch}_l2"
    focals = {lens: geometry.optic(lens).focal_length_mm * 1e-3 for lens in (first, second)}
    for name, lens in (("l1", first), ("l2", second)):
        if focal_lengths_m and focal_lengths_m.get(name) is not None:
            value = float(focal_lengths_m[name])
            if not math.isfinite(value) or value == 0.0:
                raise ValueError("focal lengths must be finite and nonzero")
            focals[lens] = value
    launch = replace(launch_mode)
    segments, planes = _forward(geometry, branch, route, paths, focals, launch)
    cell = segments[-1]
    centre = planes[-1].mode
    return GaussianTrace(
        arm=BEAM_PROBE if branch == BEAM_SEED else branch, planes=tuple(planes),
        waist_m=centre.waist_m, nominal_waist_m=W_PUMP if branch == BEAM_PUMP else W_PROBE,
        waist_uncertainty_m=None, telescope_gap_m=gap, nominal_telescope_gap_m=nominal_gap,
        telescope_gap_uncertainty_m=None, wavelength_m=launch.wavelength_m, m2=launch.m2,
        gap_provenance=("User gap scenario" if telescope_gap_m is not None
                        else "Folded geometry from table-hole estimates"),
        waist_provenance=LIVE_WAIST_PROVENANCE, launch_provenance=launch_provenance,
        entrance_q_error_m=abs(planes[-2].mode.q - centre.propagated(-cell.path_m).q),
        _segments=tuple(segments),
    )


def live_sim_gold_gaussian(arm, chain, settings=None, *, telescope_gap_m=None) -> GaussianTrace:
    """Forward trace from the chain's current collimator beam and the set telescope lenses."""
    from .beamline import incident_collimator_beam, telescope_focals_m

    branch = BEAM_SEED if arm in (BEAM_SEED, BEAM_PROBE) else arm
    beam = incident_collimator_beam(chain, branch)
    f1, f2 = telescope_focals_m(settings, branch)
    return propagate_sim_gold_gaussian(
        branch, beam.mode, focal_lengths_m={"l1": f1, "l2": f2}, telescope_gap_m=telescope_gap_m,
        launch_provenance=f"{LIVE_LAUNCH_PROVENANCE}; source chain stage {branch}/collimator")
