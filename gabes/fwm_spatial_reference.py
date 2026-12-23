"""Spatial reference for the 85Rb D1 small-signal response at vapor boundaries.

Use comparison_setup for the four fixed comparisons. No calibration, loss,
empirical adjustment, covariance or squeezing model is applied.
"""

from dataclasses import dataclass, replace
from math import prod
from operator import index
from time import perf_counter

import numpy as np

from .fwm_spatial_beams import transverse_crossing_paths
from .fwm_spatial_chords import cylinder_inflow_paths
from .fwm_spatial_contracts import LIMITS, Setup, _scalar
from .fwm_spatial_global_solve import solve_global
from .fwm_spatial_local import Controls, FieldSolution, solve_local
from .paraxial import ParaxialGrid


@dataclass(frozen=True)
class Resolution:
    """Explicit orders. No implicit experiment-scale launch.

    local = impact, transverse speed, axial velocity, azimuth.
    entry = window radius, window azimuth, wall z, wall azimuth.
    velocity = normal speed, tangent speed, velocity azimuth.
    Speed cutoff in thermal standard deviations. The thermal cylinder
    may be smaller than the glass cell. Its axis is the laboratory z axis.
    """

    half_width_m: float
    pixels: int
    layers: int
    radius_m: float
    local: tuple[int, int, int, int]
    entry: tuple[int, int, int, int]
    velocity: tuple[int, int, int]
    speed_cut: float
    controls: Controls
    start: str = "local"

    def __post_init__(self):
        for name, size in (("local", 4), ("entry", 4), ("velocity", 3)):
            a = tuple(getattr(self, name))
            if len(a) != size:
                raise ValueError(f"{size} quadrature orders required for {name}")
            object.__setattr__(self, name, a)
        for n in (self.pixels, self.layers, *self.local, *self.entry, *self.velocity):
            if isinstance(n, (bool, np.bool_)) or index(n) < 1:
                raise ValueError("positive quadrature and grid counts required")
        for name in ("half_width_m", "radius_m", "speed_cut"):
            _scalar(getattr(self, name), name, positive=True)
        if self.pixels < 8 or self.pixels % 2:
            raise ValueError("even transverse count of at least eight required")
        if self.start not in ("local", "vacuum") or not isinstance(self.controls, Controls):
            raise ValueError("spatial Controls and local or vacuum start required")
        if self.controls.boundary_tolerance is None:
            raise ValueError("reference runs require an optical boundary check")

    @property
    def path_counts(self):
        """Paths per material call, for the local and full-chord solves."""
        a, b, c, d = self.entry
        return (prod(self.local)*self.layers if self.start == "local" else 0,
                (2*a*b+c*d)*prod(self.velocity))


@dataclass(frozen=True)
class Run:
    """Keep H as a numerical initializer and I as the reported field."""

    setup: Setup
    resolution: Resolution
    local: FieldSolution | None
    solution: FieldSolution | None
    local_seconds: float
    global_seconds: float

    @property
    def status(self):
        return "UNCONVERGED" if self.solution is None else self.solution.status

    @property
    def path_evaluations(self):
        return tuple(n*(sol.pump_calls+sol.weak_calls) if sol is not None else 0
                     for n, sol in zip(self.resolution.path_counts, (self.local, self.solution)))


def _ensembles(setup, r):
    a, b, c, d = r.entry
    u, v, w = r.velocity
    return cylinder_inflow_paths(
        setup.cell.sampled(r.radius_m), setup.temperature_k,
        n_window_radius=a, n_window_azimuth=b, n_wall_z=c, n_wall_azimuth=d,
        n_normal_speed=u, n_tangent_speed=v, n_velocity_azimuth=w, speed_cut=r.speed_cut)


def run_reference(setup, resolution):
    """Run one explicit discretization. Inspect status before using any result.

    Per-process initialization and ensemble generation are included in the
    times. With workers > 1, call from a guarded Python script. Failure of
    the local fixed point stops the run without changing initializers.
    """
    if not isinstance(setup, Setup) or not isinstance(resolution, Resolution):
        raise TypeError("spatial Setup and Resolution required")
    r = resolution
    setup.cell.sampled(r.radius_m)
    grid = ParaxialGrid.square(r.half_width_m, r.pixels)
    z = np.linspace(0., setup.cell.length_m, r.layers+1)
    local, elapsed = None, 0.
    if r.start == "local":
        start = perf_counter()
        a, b, c, d = r.local
        support = min(r.radius_m, setup.cell.radius_m-np.hypot(*setup.pump.offset_xy_m))
        slices = [transverse_crossing_paths(
            setup.pump, setup.temperature_k, z_m=mid, n_impact=a, n_speed=b, n_axial=c,
            n_azimuth=d, impact_cut=support/setup.pump.waist_m, speed_cut=r.speed_cut,
            axial_cut=r.speed_cut) for mid in .5*(z[:-1]+z[1:])]
        local = solve_local(setup, grid, z, slices, r.controls)
        elapsed = perf_counter()-start
        if not local.fixed_point_converged:
            return Run(setup, r, local, None, elapsed, 0.)
    start = perf_counter()
    sol = solve_global(setup, grid, z, _ensembles(setup, r), r.controls, initial=local)
    sol = replace(sol, diagnostics=dict(sol.diagnostics, resolution=r))
    return Run(setup, r, local, sol, elapsed, perf_counter()-start)


def refinements(setup, resolution):
    """One variable group per comparison. Inspect path_counts before use.

    Changes in aperture keep the pixel pitch fixed. A smaller thermal
    cylinder must be tested by moving the thermal boundary outwards.
    The field basis uses all grid points unless an HG order is selected.
    """
    r, c = resolution, resolution.controls

    def double(counts):
        return tuple(2*x for x in counts)

    tests = {
        "entry": replace(r, entry=double(r.entry)),
        "speed": replace(r, velocity=(*double(r.velocity[:2]), r.velocity[2])),
        "angle": replace(r, velocity=(*r.velocity[:2], 2*r.velocity[2])),
        "longitudinal": replace(r, layers=2*r.layers),
        "transverse": replace(r, pixels=2*r.pixels),
        "window": replace(r, pixels=2*r.pixels, half_width_m=2*r.half_width_m),
        "time": replace(r, controls=replace(c, steps=2*c.steps)),
        "start": replace(r, start="vacuum" if r.start == "local" else "local"),
        "relaxation": replace(r, controls=replace(c, relaxation=.5 if c.relaxation > .75 else 1.)),
    }
    if r.radius_m < setup.cell.radius_m:
        tests["radius"] = replace(r, radius_m=min(1.5*r.radius_m, setup.cell.radius_m))
    if getattr(c, "mode_order", None) is not None:
        tests["modes"] = replace(r, controls=replace(c, mode_order=c.mode_order+2))
    return tests


@dataclass(frozen=True)
class Difference:
    """Maximum over all four channels, whole-arm and collected-mode power."""

    log_gain: float
    dark_amplitude: float
    complex_transfer: float

    @property
    def stable(self):
        return (self.log_gain < LIMITS.log_gain_change
                and max(self.dark_amplitude, self.complex_transfer) < LIMITS.transfer_change)


def compare_receivers(a, b):
    """Gains below the squared fixed-point amplitude tolerance are dark.

    Use absolute amplitude change if either value is dark. Complex
    transfers are compared in units of incident mode amplitude.
    """
    log, dark = 0., 0.
    for x, y in ((a.whole_gain, b.whole_gain), (a.modal_gain, b.modal_gain)):
        if (x.shape != (2, 2) or y.shape != (2, 2) or
                not np.isfinite([x, y]).all() or np.any(x < 0) or np.any(y < 0)):
            raise ValueError("expected finite nonnegative 2 x 2 powers")
        mask = np.minimum(x, y) > LIMITS.residual**2
        log = max(log, float(np.max(abs(np.log(x[mask])-np.log(y[mask])), initial=0.)))
        change = abs(np.sqrt(x[~mask])-np.sqrt(y[~mask]))
        dark = max(dark, float(np.max(change, initial=0.)))
    if (a.transfer.shape != (2, 2) or b.transfer.shape != (2, 2)
            or not np.isfinite([a.transfer, b.transfer]).all()):
        raise ValueError("expected finite complex 2 x 2 transfer")
    return Difference(log, dark, float(np.max(abs(a.transfer-b.transfer))))


@dataclass(frozen=True)
class Assessment:
    """Numerical refinement, fixed-position energy and validity are separate."""

    status: str
    issues: tuple[str, ...]
    differences: dict[str, Difference]
    weak_limit_exceeded: bool
    budget_exceeded: bool

    @property
    def usable(self):
        return self.status == "RESOLVED"


def assess_refinements(base, variants):
    """Accept only explicit reruns of the same physical operating point.

    The 1 % positive-arm and 100 % net-conversion flags refer to the
    physical seed, even though each field column is normalized to 1 W.
    Unresolved or excessive local conversion excludes a small-signal
    prediction. A negative-detuning value outside this regime is at most
    a heuristic upper estimate, with no mathematical bound implied.
    """
    expected = refinements(base.setup, base.resolution)
    missing = set(expected)-set(variants)
    if set(variants)-set(expected):
        raise ValueError("unrecognized refinement")
    issues = []
    differences = {}
    weak = excess = unconverged = False
    current = base.solution
    for name, run in (("base", base), *variants.items()):
        if name != "base" and (run.setup != base.setup or run.resolution != expected[name]
                               or run is base or (current is not None and run.solution is current)):
            raise ValueError(f"wrong operating point or resolution for {name}")
        sol = run.solution
        if sol is not None and (sol.setup != run.setup or
                                sol.diagnostics.get("resolution") != run.resolution):
            raise ValueError("field solution does not match recorded inputs")
        if sol is not None and sol.budget is not None:
            weak |= bool(sol.budget.weak_limit_exceeded)
            excess |= bool(sol.budget.budget_exceeded)
        if run.status == "UNCONVERGED":
            unconverged = True
            issues.append(name)
            continue
        if (run.status != "REFINEMENT_REQUIRED" or sol.receiver is None or sol.budget is None
                or not np.isfinite([sol.pump_residual, sol.transmission_residual,
                                    sol.weak_residual, sol.occupancy_error]).all()):
            issues.append(name)
            continue
        if (sol.budget.positive_arms.dark_fraction > 1e-3
                or sol.budget.net.dark_fraction > 1e-3):
            issues.append(f"{name}: conversion in dark pixels")
        if current is None or current.receiver is None or current.budget is None:
            continue
        if name in ("window", "transverse") and not sol.budget.resolved_against(current.budget):
            issues.append(f"{name}: local conversion")
        change = compare_receivers(current.receiver, sol.receiver)
        if name != "base":
            differences[name] = change
            if not change.stable:
                issues.append(f"{name}: optical response")

    if unconverged:
        status = "UNCONVERGED"
    elif issues:
        status = "UNRESOLVED"
    elif missing:
        status = "REFINEMENT_REQUIRED"
    elif weak or excess:
        status = "OUTSIDE_WEAK_LIMIT"
    else:
        status = "RESOLVED"
    return Assessment(status, tuple(issues+sorted(missing)), differences, weak, excess)
