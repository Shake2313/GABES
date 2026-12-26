"""Local-axial limit of the spatial FWM backend.

The slowly varying fields for a transverse transit are sampled on one
material plane. Only the pump Doppler shift uses the axial velocity in
this limit. The same gather, residence deposit and optical solvers are used
when the sample positions follow full cell chords. No empirical gain, local
index correction or extra geometric overlap enters this calculation.
"""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from multiprocessing import get_context
from operator import index

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.sparse.linalg import LinearOperator, gmres

from . import constants, core
from .fwm_spatial_beams import beam_field, TransversePathSet, _positive_int
from .fwm_spatial_contracts import LIMITS, Setup, _scalar
from .fwm_spatial_history import ChordMesh, path_response, chord_times
from .fwm_spatial_modal_operator import build_operator, modal_nodes, modal_drives
from .fwm_spatial_modes import incident_modes, propagate_weak, readout, Receiver
from .fwm_spatial_pump import propagate_pump, PlaneStack
from .paraxial import ParaxialGrid
from .quantum.contracts import readonly_array


@dataclass(frozen=True)
class Controls:
    """Time samples are split at crossed grid faces.

    mode_order=None uses pixel interpolation and deposits. A nonnegative
    total Hermite order samples the transverse fields directly along the
    chord, splitting only at z faces. FFT propagation stays on the full grid.

    pump_map="modal" retains the original pump coupling selected by
    mode_order. "radial" fits radial_order spline coefficients per slab
    to full-grid pump drives. It requires a centred, untilted pump and
    isotropic sampling. mode_order selects the density diagnostic and
    (with weak_map="modal") the weak coupling.
    With radial pump and mode_order set, polar_pump=True interpolates
    amplitude and shortest phase between faces at fixed transverse
    position. Resolve phase advances below pi per slab in the beam.

    weak_map="radial" uses weak_radial_order splines in each of the
    harmonics -azimuthal_order through +azimuthal_order. mode_order
    still selects the original density test. drive="slab_mean" samples
    the mean in the emission plane instead of interpolating face fields.
    Both require Radau. Use cache_operator=True to assemble once.
    For cached radial maps, drive="slab_linear" adds an orthonormal
    axial slope to both drive and emission. It integrates material
    propagation within a slab in the common midplane frame. The two
    vacuum half steps are unchanged. In a local initializer all atoms
    sample the midpoint, so the slope vanishes.
    centre_step_s bounds the time step within centre_radius_m of the axis.
    A chord that sweeps through the Raman resonance rings there, and 200
    uniform steps of its flight miss that.

    chord_refinement=1 replaces the uniform flight grid with a Radau
    mesh for a centred pump based on transit, optical detunings and the
    estimated Raman sweep. Changing the beat rebuilds this pump mesh
    unless mesh_delta_rad_s fixes the predictor's two-photon detuning
    for a scan. Only the mesh uses that value. Refine at every beat.
    steps scales the sampling rates (100 is nominal). centre_step_s, if
    set, still adds centre cuts. chord_refinement=n subdivides every
    resulting interval into n equal parts, including face cuts. Compare
    n and 2*n at fixed steps. None keeps the original uniform rule.

    With cache_operator=False, the radial map stores one pump history
    per representative and replays it for the two columns on each pass.
    For N intervals this costs 1128*N + 24 bytes per history, excluding
    scratch space. Set reuse_pump_path=False to recompute instead.

    cache_operator=True builds a modal map once after pump convergence.
    This cache requires Radau and a response linear in arbitrarily many
    columns. An assembled radial map can be reused at fixed pump and
    beat, including for a new entrance profile or seed power.

    time_order sets the maximum temporal rank per arm for an assembled
    radial slab_mean or slab_linear operator. None retains direct assembly. axial_nodes
    interpolates aligned full wall-to-wall translations at that many
    sampled positions. Zero computes every representative independently.
    Neither option changes the pump iterations or density quadrature.
    Check each temporal solution against the original two-column map.
    Any defect above the residual gate is corrected with the assembled
    operator and checked again, within the same call limit.

    lagged_pump=True treats a common response in each layer implicitly.
    anderson_pump=True mixes the last six pump updates. Either option
    can be used alone. The radial map already propagates the full
    susceptibility exponentially and ignores lagged_pump. Convergence
    always uses the full, unmixed map.

    Relaxation acts on the pump iteration. Weak propagation is linear once
    the pump is fixed. An iteration limit counts full map evaluations.
    Multiple path workers use spawned processes. Guard the caller with
    if __name__ == "__main__" and use picklable response functions.
    """
    steps: int
    max_calls: int = LIMITS.iterations
    relaxation: float = 1.
    boundary_tolerance: float | None = 1e-5
    integrator: str = "sdirk2"
    workers: int = 1
    mode_order: int | None = None
    cache_operator: bool = False
    lagged_pump: bool = False
    anderson_pump: bool = False
    pump_map: str = "modal"
    radial_order: int = 8
    weak_map: str = "modal"
    weak_radial_order: int = 8
    azimuthal_order: int = 2
    drive: str = "linear"
    reuse_pump_path: bool = True
    centre_step_s: float | None = None
    centre_radius_m: float = .75e-3
    time_order: int | None = None
    axial_nodes: int = 0
    chord_refinement: int | None = None
    polar_pump: bool = False
    mesh_delta_rad_s: float | None = None

    @property
    def centre(self):
        return None if self.centre_step_s is None else (self.centre_radius_m, self.centre_step_s)

    def __post_init__(self):
        if not isinstance(self.polar_pump, bool):
            raise TypeError("polar_pump must be a bool")
        if self.polar_pump and (self.pump_map != "radial" or self.mode_order is None):
            raise ValueError("polar_pump requires radial pump and mode_order")
        if self.mesh_delta_rad_s is not None:
            _scalar(self.mesh_delta_rad_s, "mesh two-photon detuning")
            if self.chord_refinement is None:
                raise ValueError("mesh_delta_rad_s requires chord_refinement")
        if self.chord_refinement is not None:
            _positive_int(self.chord_refinement, "chord_refinement")
            if self.integrator != "radau5":
                raise ValueError("chord_refinement requires radau5")
        if isinstance(self.axial_nodes, (bool, np.bool_)) or index(self.axial_nodes) < 0:
            raise ValueError("axial_nodes must be a nonnegative integer")
        if self.time_order is None:
            if self.axial_nodes:
                raise ValueError("axial_nodes requires time_order")
        elif (isinstance(self.time_order, (bool, np.bool_)) or index(self.time_order) < 1
              or self.pump_map != "radial" or self.weak_map != "radial"
              or self.drive not in ("slab_mean", "slab_linear")
              or not self.cache_operator or self.mode_order is None):
            raise ValueError("positive time_order requires radial maps, slab_mean or slab_linear, "
                             "mode_order and cache_operator=True")
        if self.centre_step_s is not None:
            _scalar(self.centre_step_s, "centre_step_s", positive=True)
        _scalar(self.centre_radius_m, "centre_radius_m", positive=True)
        if self.weak_map not in ("modal", "radial"):
            raise ValueError("weak_map must be modal or radial")
        if self.drive not in ("linear", "slab_mean", "slab_linear"):
            raise ValueError("drive must be linear, slab_mean or slab_linear")
        if self.drive == "slab_linear" and (
                self.weak_map != "radial" or self.pump_map != "radial"
                or self.mode_order is None or not self.cache_operator):
            raise ValueError("slab_linear requires radial maps, mode_order and cache_operator=True")
        for name, minimum in (("weak_radial_order", 1), ("azimuthal_order", 0)):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or index(value) < minimum:
                raise ValueError(f"invalid {name}")
        if not isinstance(self.reuse_pump_path, bool):
            raise TypeError("reuse_pump_path must be a bool")
        if self.weak_map == "radial" or self.drive == "slab_mean":
            if self.integrator != "radau5":
                raise ValueError("radial weak fields and slab_mean require radau5")
            if self.weak_map == "modal" and self.mode_order is None:
                raise ValueError("modal slab_mean requires mode_order")
        if self.pump_map not in ("modal", "radial"):
            raise ValueError("pump_map must be modal or radial")
        if isinstance(self.radial_order, (bool, np.bool_)) or index(self.radial_order) < 1:
            raise ValueError("radial_order must be a positive integer")
        if self.mode_order is not None and (
                isinstance(self.mode_order, (bool, np.bool_)) or index(self.mode_order) < 0):
            raise ValueError("mode_order must be None or a nonnegative integer")
        if self.integrator not in ("sdirk2", "radau5"):
            raise ValueError("integrator must be sdirk2 or radau5")
        if not isinstance(self.anderson_pump, bool):
            raise TypeError("anderson_pump must be a bool")
        if not isinstance(self.lagged_pump, bool):
            raise TypeError("lagged_pump must be a bool")
        if not isinstance(self.cache_operator, bool):
            raise TypeError("cache_operator must be a bool")
        if self.cache_operator and self.weak_map == "modal" and (
                self.mode_order is None or self.integrator != "radau5"):
            raise ValueError("cache_operator requires mode_order and radau5")
        for value in (self.steps, self.max_calls, self.workers):
            if isinstance(value, (bool, np.bool_)) or index(value) < 1:
                raise ValueError("positive integer counts required")
        if self.max_calls > LIMITS.iterations:
            raise ValueError("iteration limit exceeds the contract")
        if not 0 < _scalar(self.relaxation, "relaxation") <= 1:
            raise ValueError("relaxation must be in (0,1]")
        if self.boundary_tolerance is not None and not 0 < self.boundary_tolerance < 1:
            raise ValueError("invalid boundary tolerance")


@dataclass(frozen=True)
class Conversion:
    """Fixed-position energy ratios of one material step and of the column.

    Ratios use the solved pump at each matched material plane. They are a
    diagnostic, not a model of pump depletion or a Lagrangian ray budget.
    """
    cumulative: float
    per_step: float
    entrance_referenced: float
    dark_fraction: float

    def stable_against(self, previous):
        if not np.isfinite([self.cumulative, previous.cumulative]).all():
            return False
        return (max(self.dark_fraction, previous.dark_fraction) <= 1e-3
                and abs(self.cumulative - previous.cumulative) <= .1*previous.cumulative)


@dataclass(frozen=True)
class LocalBudget:
    positive_arms: Conversion
    net: Conversion

    def resolved_against(self, previous):
        """Require both maxima to survive a transverse mesh or window change."""
        return (self.positive_arms.stable_against(previous.positive_arms)
                and self.net.stable_against(previous.net))

    @property
    def budget_exceeded(self):
        return self.net.cumulative >= LIMITS.budget_fraction

    @property
    def weak_limit_exceeded(self):
        return self.positive_arms.cumulative >= LIMITS.weak_fraction


def _positive_ratio(numerator, denominator):
    out = np.zeros_like(numerator, dtype=float)
    out[(denominator == 0) & (numerator > 0)] = np.inf
    return np.divide(numerator, denominator, out=out, where=denominator > 0)


def local_budget(pump, weak, seed_power_w):
    """Scale the incident probe column to its physical seed, ignoring diffraction."""
    _scalar(seed_power_w, "seed")
    if seed_power_w < 0:
        raise ValueError("negative seed power")
    available = pump.incident_material_intensity_w_m2
    entrance = abs(pump.field[0])**2
    work = weak.material_power_density_change_w_m2[..., 0]*seed_power_w
    if (work.shape != available.shape + (2,) or entrance.shape != available.shape[1:]
            or not np.isfinite(work).all() or not np.isfinite(available).all()
            or np.any(available < 0)):
        raise ValueError("invalid or unmatched material planes")
    dark = available <= 1e-6*available.max(axis=(1, 2), keepdims=True)

    def summary(positive):
        ratio = _positive_ratio(positive, available)
        entry = _positive_ratio(positive.sum(axis=0), entrance)
        total = float(positive.sum())
        return Conversion(float(ratio.sum(axis=0).max()), float(ratio.max()),
                          float(entry.max()), float(positive[dark].sum()/total) if total else 0.)

    return LocalBudget(summary(np.maximum(0., work).sum(axis=-1)),
                       summary(np.maximum(0., work.sum(axis=-1))))


@dataclass(frozen=True)
class _PumpRecord:
    """Inputs and diagnostics of the pump solve, before any weak response."""

    groups: tuple
    response: object
    discretization: tuple
    diagnostics: dict


def _pump_discretization(controls):
    # With radial coupling, HG order affects only weak fields. Switching
    # to pixel coupling still changes the time grid at pixel crossings.
    if controls.pump_map == "radial":
        basis = (controls.radial_order, controls.mode_order is None)
    else:
        basis = controls.mode_order
    key = (controls.pump_map, basis, controls.steps, controls.integrator,
           controls.centre, controls.chord_refinement)
    if controls.mesh_delta_rad_s is not None:
        key += ("mesh_delta_rad_s", controls.mesh_delta_rad_s)
    return key + ("polar",) if controls.polar_pump else key


@dataclass(frozen=True)
class FieldSolution:
    """Numerical iterate. Refinement and weak validity are separate checks.

    For a new delta_rad_s or seed_power_w, pass this solution as initial
    to solve_local or solve_global. A matching pump can be reused even if
    the previous weak iteration failed. In that case the new weak fields
    start in vacuum. Custom pump responses must be independent of these
    two weak controls for a given callback.

    occupancy always records the free gas in FFT pixels. occupancy_error
    uses those pixels for the grid method and the spectral overlap error
    for modal coupling. Both diagnostics remain available in modal runs.
    """
    setup: Setup
    grid: ParaxialGrid
    pump: PlaneStack
    weak: PlaneStack | None
    receiver: Receiver | None
    budget: LocalBudget | None
    pump_calls: int
    weak_calls: int
    pump_residual: float
    transmission_residual: float
    weak_residual: float
    occupancy: np.ndarray
    occupancy_error: float
    diagnostics: dict
    _pump_record: _PumpRecord | None = field(default=None, repr=False, compare=False)
    _weak_record: tuple | None = field(default=None, repr=False, compare=False)

    # Final checked drive in (slab, moment, mode, arm) order, both inputs.
    _linear_drive: np.ndarray | None = field(default=None, repr=False, compare=False)

    @property
    def assembled_weak(self):
        """Cached modal operator with drive_adjoint, or None for replay."""
        return self._weak_record[1] if self._weak_record is not None else None

    @property
    def fixed_point_converged(self):
        return (self.weak is not None
                and max(self.pump_residual, self.transmission_residual,
                        self.weak_residual) <= LIMITS.residual)

    @property
    def status(self):
        if not self.fixed_point_converged:
            return "UNCONVERGED"
        if (not self.diagnostics["state_valid"] or not self.diagnostics["edge_resolved"]
                or self.occupancy_error > LIMITS.relative_occupancy):
            return "UNRESOLVED"
        return "REFINEMENT_REQUIRED"


@dataclass(frozen=True)
class _Group:
    """A slice disk or the whole integration cylinder."""
    paths: tuple
    radius: float
    center: tuple
    measure: float
    layer: int | None
    rotations: int = 1


def _rotated(path, j, count):
    """Rotate a representative about z and distribute its occupancy once."""
    angle = 2*np.pi*j/count
    c, s = np.cos(angle), np.sin(angle)

    def turn(vector):
        x, y, z = vector
        return c*x-s*y, s*x+c*y, z

    return replace(path, position_m=turn(path.position_m), velocity_m_s=turn(path.velocity_m_s),
                   weight=path.weight/count)


def _pixel_edges(x):
    delta = x[1] - x[0]
    return np.r_[x, x[-1] + delta] - delta/2


def _sample(field, coordinates):
    """Trilinear complex envelopes on cell faces, with half-pixel outer caps."""
    if field.ndim == 3:
        return map_coordinates(field, coordinates, order=1, mode="nearest")
    values = np.empty((coordinates.shape[1], 2, 2), complex)
    for row, col in np.ndindex(2, 2):
        values[:, row, col] = _sample(field[..., row, col], coordinates)
    return values


class _Material:
    """Evaluate the complex source without dividing by the local field."""

    @classmethod
    def from_controls(cls, setup, grid, z, groups, controls, response=path_response, *,
                      mesh_setup=None):
        mesh = None
        if controls.chord_refinement is not None:
            predictor = setup if mesh_setup is None else mesh_setup
            if controls.mesh_delta_rad_s is not None:
                predictor = replace(predictor, delta_rad_s=controls.mesh_delta_rad_s)
            mesh = ChordMesh(predictor, controls.steps, controls.chord_refinement)
        return cls(setup, grid, z, groups, controls.steps, response, controls.integrator,
                   controls.mode_order, controls.pump_map, controls.radial_order,
                   controls.centre, mesh, polar_pump=controls.polar_pump)

    def __init__(self, setup, grid, z, groups, steps, response, integrator="sdirk2",
                 mode_order=None, pump_map="modal", radial_order=8, centre=None,
                 mesh=None, *, polar_pump=False):
        self.mesh = mesh
        self.linear_drive = None
        self.polar_pump = polar_pump
        self.integrator = integrator
        self.centre = centre
        self.radial = None
        if pump_map == "radial":
            from .fwm_spatial_radial import RadialBasis
            self.radial = RadialBasis(setup, grid, radial_order, physical=response is path_response)
        self.basis = None
        if mode_order is not None:
            from .fwm_spatial_basis import HermiteBasis
            self.basis = HermiteBasis(setup, grid, z, mode_order)
        self.setup, self.grid, self.z = setup, grid, z
        self.groups = tuple(groups)
        if self.radial is not None and any(any(g.center) for g in self.groups):
            raise ValueError("radial pump requires sampling centred on the cell axis")
        self.steps, self.response = steps, response
        self.edges = (_pixel_edges(grid.x_m), _pixel_edges(grid.y_m))
        self.shape = (len(z)-1,) + grid.shape
        self.origin = np.array([grid.x_m[0], grid.y_m[0], 0.])
        self.spacing = np.array([grid.x_m[1]-grid.x_m[0], grid.y_m[1]-grid.y_m[0], z[1]-z[0]])
        self.diagnostics = dict(state_valid=True, minimum_pump_eigenvalue=np.inf,
                                max_pump_trace_error=0., max_pump_hermiticity_error=0.,
                                max_response_trace_error=0., max_grating_step_rad=0.,
                                max_time_step_s=0., steps=0)
        self._source_metrics = self.diagnostics.keys() - {"state_valid"}
        self.occupancy = None
        self.pool = None
        self.workers = 1

    def _paths(self, group, grouped):
        for path in group.paths:
            if not path.weight:
                continue
            count = getattr(path, "rotations", group.rotations)
            if isinstance(count, (bool, np.bool_)) or index(count) < 1:
                raise ValueError("rotations must be a positive integer")
            if count == 1 or grouped:
                yield path, count
            else:
                for j in range(count):
                    yield _rotated(path, j, count), 1

    def _segments(self, *, pixel_check=False, grouped=False):
        modal = (self.basis is not None or grouped) and not pixel_check
        # Actual wall/window chords can exceed the FFT window. The real
        # Hermite profiles can be evaluated there without any clamping.
        extent = 2*self.setup.cell.radius_m
        edges = ((-extent, extent),)*2 if modal else self.edges
        for group in self.groups:
            layer = group.layer
            faces_z = self.z if layer is None else None
            factor = group.measure if modal else group.measure/self.grid.pixel_area_m2
            if layer is None:
                factor /= self.spacing[2]
            for path, count in self._paths(group, grouped):
                t, ids = chord_times(path, *edges, faces_z,
                                     steps=1 if pixel_check else self.steps,
                                     centre=None if pixel_check else self.centre,
                                     mesh=None if pixel_check else self.mesh)
                if not pixel_check and (ids < 0).any():
                    raise ValueError("trajectory outside grid, enlarge the optical domain")
                r = path.at(t)
                if layer is not None:
                    r[:, 2] = (self.z[layer]+self.z[layer+1])/2
                    ids = np.column_stack((np.full(len(ids), layer), ids))
                coords = r if modal else ((r-self.origin)/self.spacing).T[::-1]
                weight = (factor*path.weight/path.duration_s)*np.diff(t)
                phase_z = None if layer is None else (self.z[layer]+self.z[layer+1])/2
                item = path, t, tuple(ids.T), coords, weight, phase_z
                yield (*item, count) if grouped else item

    def _density_error(self, density):
        # Edge pixels cover only part of a disk. Their full volume still
        # enters deposition, but only interior pixels have density one.
        error = 0.
        for group in self.groups:
            x = abs(self.grid.x_m-group.center[0])+self.spacing[0]/2
            y = abs(self.grid.y_m-group.center[1])+self.spacing[1]/2
            interior = np.hypot(x[None, :], y[:, None]) <= group.radius
            values = density if group.layer is None else density[group.layer]
            if not interior.any():
                return np.inf
            error = max(error, float(np.max(abs(values[..., interior]-1.))))
        return error

    def measure_density(self):
        """Use the same residence and modal quadrature as the material step."""
        density = np.zeros(self.shape)
        modal = self.basis is not None
        for _, _, indices, _, weights, _ in self._segments(pixel_check=modal):
            if modal:
                # Parts of a complete path outside the FFT domain contribute
                # to the modal overlap only, never to the last pixel via -1.
                keep = indices[-1] >= 0
                indices = tuple(i[keep] for i in indices)
                weights = weights[keep]
            np.add.at(density, indices, weights)
        self.occupancy = readonly_array(density, real=True)
        self.occupancy_error = self._density_error(density)
        if modal:
            overlap = self.basis.empty_overlap()
            for _, _, indices, coords, weights, _ in self._segments():
                points, w = modal_nodes(coords, self.integrator)
                self.basis.add_overlap(overlap, points, indices[0][:, None], weights[:, None]*w)
            self.diagnostics.update(grid_occupancy_error=self.occupancy_error,
                                    mode_order=self.basis.order, mode_count=self.basis.count,
                                    mode_grid_error=self.basis.grid_error)
            self.occupancy_error = self.basis.overlap_error(overlap)

    def _phase_options(self, phase_z):
        return {"phase_z_m": phase_z} if self.response is path_response else {}

    def _prepare_pump(self, pump):
        if self.basis is not None and self.radial is None:
            return self.basis.project(pump)
        return pump

    def _pump_on_path(self, pump, coords):
        """For modal weak fields, keep either HG coefficients or full-grid drives.

        Gather before dispatch so the cached operator never sends the
        entire FFT stack to a worker for each chord. The field outside
        the optical window continues with zeros, never a repeated edge.
        """
        if self.radial is None and self.basis is not None:
            return pump

        def gather(xyz):
            indices = np.moveaxis((xyz-self.origin)/self.spacing, -1, 0)[::-1]
            if self.polar_pump:
                # Real and imaginary linear interpolation dims a pure phase
                # ramp by cos(delta/2) at mid-slab. Rotate each face towards
                # the sample before blending. At a node use the bright face's
                # phase, and keep zero continuation outside the FFT window.
                z = np.clip(indices[0], 0., len(pump)-1)
                lo = np.minimum(np.floor(z), len(pump)-2)
                u = z-lo
                a, b = (map_coordinates(pump, (k, *indices[1:]), order=1,
                                        mode="grid-constant") for k in (lo, lo+1))
                phase = np.where((a == 0) | (b == 0), 0., np.angle(b*a.conj()))
                return (1.-u)*a*np.exp(1j*u*phase) + u*b*np.exp(1j*(u-1.)*phase)
            return map_coordinates(pump, indices, order=1, mode="grid-constant")

        stages = None
        if self.integrator == "radau5":
            stages = gather(modal_nodes(coords, self.integrator)[0])
        return gather(coords), stages

    def _samples(self, path, t, coords, pump, weak, options):
        if self.basis is not None:
            pump = self._pump_on_path(pump, coords)
            sample = None if weak is None else lambda points: self.basis.sample(weak, points)
            args = (self.setup, path, t, *modal_drives(self.basis, pump, sample, coords))
            if self.integrator == "radau5":
                points, _ = modal_nodes(coords, self.integrator)
                pair = modal_drives(self.basis, pump, sample, points)
                options = dict(options, stage_samples=pair)
            return args, options
        args = (self.setup, path, t, _sample(pump, coords),
                None if weak is None else _sample(weak, coords))
        if self.integrator == "sdirk2":
            return args, options
        from .fwm_spatial_atom_fast import RADAU_NODES
        # Coordinates are linear, but the field need not be. Interpolate
        # the grid itself at each stage, including nodes across pixel centres.
        stages = coords[:, :-1, None] + np.diff(coords, axis=1)[..., None]*RADAU_NODES
        stages[:, :, -1] = coords[:, 1:]
        stage_coords = stages.reshape(3, -1)

        def values(field):
            a = _sample(field, stage_coords)
            return a.reshape((len(t)-1, 3) + a.shape[1:])

        pair = values(pump), None if weak is None else values(weak)
        return args, dict(options, stage_samples=pair)

    def _ordered(self, function, tasks):
        # Limit queued drives and reduce responses in trajectory order
        # even if the workers finish out of order.
        pending = deque()
        for metadata, args, kwargs in tasks:
            if self.pool is None:
                yield metadata, function(*args, **kwargs)
                continue
            pending.append((metadata, self.pool.submit(function, *args, **kwargs)))
            if len(pending) >= 2*self.workers:
                info, job = pending.popleft()
                yield info, job.result()
        while pending:
            info, job = pending.popleft()
            yield info, job.result()

    def _responses(self, pump, weak):
        def tasks():
            # A centred radial pump is common to the orbit. The raw
            # occupancy and the weak drive still see every orientation.
            grouped = self.radial is not None and self.basis is not None and weak is None
            for item in self._segments(grouped=grouped):
                path, t, indices, coords, weight, phase_z = item[:6]
                options = self._phase_options(phase_z)
                args, kwargs = self._samples(path, t, coords, pump, weak, options)
                drive = None
                if self.radial is not None and weak is None:
                    drive = (kwargs["stage_samples"][0] if self.integrator == "radau5"
                             else np.stack((args[3][:-1], args[3][1:]), axis=1))
                yield (indices, weight, coords, drive), args, kwargs

        for data, sources in self._ordered(self.response, tasks()):
            yield (*data, sources)

    def _update_diagnostics(self, d):
        self.diagnostics["state_valid"] &= bool(d["state_valid"])
        for key in self._source_metrics:
            op = min if key == "minimum_pump_eigenvalue" else max
            self.diagnostics[key] = op(self.diagnostics[key], d[key])

    def __call__(self, pump, weak=None):
        if self.occupancy is None:
            self.measure_density()
        radial = self.radial is not None and weak is None
        pump = self._prepare_pump(pump)
        if radial:
            out = self.radial.moments(self.shape[0])
        elif self.basis is None:
            out = np.zeros(self.shape + (() if weak is None else (2, 2)), complex)
        else:
            weak = None if weak is None else self.basis.project(weak)
            out = self.basis.zeros(weak is not None)
        for indices, weight, coords, drive, sources in self._responses(pump, weak):
            self._update_diagnostics(sources.diagnostics)
            if radial or self.basis is not None:
                if self.basis is None:
                    # Pixel deposition uses inverse pixel area and fractional
                    # indices. The radial moments use SI area and positions.
                    coords = coords[::-1].T*self.spacing + self.origin
                    weight = weight*self.grid.pixel_area_m2
                xyz, w = modal_nodes(coords, self.integrator)
                if self.integrator == "radau5":
                    values = sources.pump_stages if weak is None else sources.weak_stages
                    if values is None:
                        raise ValueError("Radau stage sources required for radial or modal deposition")
                else:
                    sample = sources.pump_source if weak is None else sources.weak_source
                    values = np.stack((sample[:-1], sample[1:]), axis=1)
                if radial:
                    self.radial.deposit(out, xyz, indices[0], weight[:, None]*w, drive, values)
                else:
                    self.basis.deposit(out, values, xyz, indices[0][:, None], weight[:, None]*w)
                continue
            if self.integrator == "radau5":
                mean = sources.pump_interval_mean if weak is None else sources.weak_interval_mean
                if mean is None:
                    raise ValueError("Radau interval means required")
            else:
                sample = sources.pump_source if weak is None else sources.weak_source
                mean = .5*(sample[:-1]+sample[1:])
            weights = weight if weak is None else weight[:, None, None]
            np.add.at(out, indices, mean*weights)
        if radial:
            return self.radial.estimate(out, abs(pump).max()**2, self.groups)
        return self._maxwell(out, weak=weak is not None)

    def _maxwell(self, out, *, weak):
        if self.basis is not None:
            out = self.basis.synthesize(out)
        k = 2*np.pi/self.setup.wavelengths_m
        sign_k = np.array([k[1], -k[2]])[:, None] if weak else k[0]
        return .5j*sign_k*out


class _CallLimit(Exception):
    pass


def _relative(new, old):
    """Relative L2 residual with exact dark-field branch."""
    diff = np.linalg.norm((new - old).ravel())
    scale = max(np.linalg.norm(new.ravel()), np.linalg.norm(old.ravel()))
    return float(diff / scale) if scale else 0.


def _weak_map_solve(propagate, vacuum, initial, max_calls, relaxation):
    """Solve X - (map(X)-map(0)) = map(0) on both incident columns.

    The pump is fixed, and both input columns share the atomic operator.
    Reserve calls to evaluate the actual residual after the Krylov solve.
    """
    calls = 0
    shape = vacuum.field.shape
    n = vacuum.field.size

    def apply(value):
        nonlocal calls
        if calls >= max_calls-2:
            raise _CallLimit
        result = propagate(value.reshape(shape))
        calls += 1
        return value + (vacuum.field - result.field).ravel()

    operator = LinearOperator((n, n), matvec=apply, dtype=np.complex128)
    start = relaxation*initial + (1.-relaxation)*vacuum.field
    try:
        x, _ = gmres(operator, vacuum.field.ravel(), x0=start.ravel(),
                     rtol=LIMITS.residual*.05, atol=0., restart=min(12, max_calls),
                     maxiter=max_calls)
        candidate = x.reshape(shape)
    except _CallLimit:
        candidate = start
    stack = propagate(candidate)
    calls += 1
    if np.array_equal(stack.field, candidate):
        return stack, 0., calls
    if calls == max_calls:
        return stack, np.inf, calls
    # A nonnormal map can amplify a tiny update, so test M(stack) - stack.
    check = propagate(stack.field)
    residual = max(_relative(check.field[..., j], stack.field[..., j]) for j in range(2))
    return stack, residual, calls+1


def _mix_pump(history, current, update):
    """Anderson mixing on complex fields, restricted to this solve.

    Minimize the residual over affine combinations of the stored
    updates. The entrance plane is common to every iterate. Discard
    numerically dependent directions in the small least-squares solve.
    """
    history.append(((update-current).ravel(), update.ravel()))
    if len(history) == 1:
        return update
    errors, fields = map(np.stack, zip(*history))
    d_errors = np.diff(errors, axis=0).T
    coeff = np.linalg.lstsq(d_errors, errors[-1], rcond=1.e-10)[0]
    return (fields[-1] - np.diff(fields, axis=0).T @ coeff).reshape(current.shape)


def _iterate_pump(material, entrance, controls, initial_field):
    grid = material.grid
    common = material.setup, grid, material.z
    if initial_field is None:
        pump_field = propagate_pump(*common, entrance, boundary_tolerance=None).field
    else:
        pump_field = initial_field
    pending = None
    history = deque(maxlen=6) if controls.anderson_pump else None
    for pump_calls in range(1, controls.max_calls+1):
        # One atomic evaluation per map. The full propagation defines
        # the residual before any preconditioning or mixing.
        source = material(pump_field)
        model = (dict(susceptibility=source) if material.radial is not None
                 else dict(source_per_m=source))
        pump = propagate_pump(*common, entrance, **model, boundary_tolerance=None)
        field_error = _relative(pump.field, pump_field)
        previous = np.array([grid.pixel_area_m2*np.sum(abs(pump_field[-1])**2)])
        transmission_error = _relative(pump.power_w[-1:], previous)
        small = max(field_error, transmission_error) <= LIMITS.residual
        if np.array_equal(pump.field, pump_field):
            break
        if pending is not None and (small or pump_calls == controls.max_calls):
            # The residual just computed belongs to the input of this
            # evaluation. Return its own material work and optical planes.
            pump = pending
            break
        if pump_calls == controls.max_calls:
            field_error = transmission_error = np.inf
            break
        if controls.lagged_pump and material.radial is None and not small:
            pump = propagate_pump(*common, entrance, source_per_m=source,
                                  lagged_field=pump_field, boundary_tolerance=None)
        # A mixed field has no associated power ledger. Once close,
        # take an unmixed step and recheck it against the full map.
        # Reserve the last evaluation for this check also at the cap.
        if history is not None and not small and pump_calls < controls.max_calls-1:
            update = pump.field
            if controls.relaxation != 1.:
                update = pump_field + controls.relaxation*(update-pump_field)
            pump_field = _mix_pump(history, pump_field, update)
            pending = None
        elif small or controls.relaxation == 1. or history is not None:
            pending = pump
            pump_field = pump.field
        else:
            pending = None
            pump_field = pump_field + controls.relaxation*(pump.field-pump_field)

    return pump, field_error, transmission_error, pump_calls


def _solve(setup, grid, z, groups, controls, *, initial=None,
           response=path_response, entrance=None, receiver=readout, replay=None, coarse_group=None,
           density=None, beat_setups=None):
    """Fixed-point pump followed by two incident columns on that pump.

    Internal arguments support manufactured solutions and independent tests.
    Check edge power on physical solutions, not individual Krylov vectors.
    """
    if not isinstance(controls, Controls):
        raise TypeError("Controls required")
    if entrance is None:
        entrance = (beam_field(setup.pump, grid, 0., setup.wavelengths_m[0],
                               setup.pump_power_w), incident_modes(setup, grid))
    common = (setup, grid, z)
    vacuum_w = propagate_weak(*common, entrance[1], boundary_tolerance=None)
    material = _Material.from_controls(*common, groups, controls, response)
    if density is not None:
        material.occupancy = density.occupancy
        material.occupancy_error = density.occupancy_error
        material.diagnostics.update(grid_occupancy_error=density.grid_occupancy_error,
                                    mode_grid_error=density.mode_grid_error,
                                    mode_count=material.basis.count, mode_order=controls.mode_order)
    discretization = _pump_discretization(controls)
    reuse = False
    pump_guess = weak_guess = None
    if replay is not None:
        from .fwm_spatial_replay import _coarse_operator, _interpolate, _solve_replay
        from .fwm_spatial_modal_operator import _weak_operator
    if initial is not None:
        compatible = replace(initial.setup, delta_rad_s=setup.delta_rad_s,
                             seed_power_w=setup.seed_power_w)
        same_z = np.array_equal(initial.pump.z_m, z)
        if (compatible != setup or (not same_z and replay is None)
                or not np.array_equal(initial.grid.x_m, grid.x_m)
                or not np.array_equal(initial.grid.y_m, grid.y_m)):
            raise ValueError("initial solution must match grid and setup "
                             "except for delta_rad_s and seed_power_w")
        previous = initial._pump_record
        reuse = (same_z and previous is not None and previous.response is response
                 and previous.discretization == discretization
                 # Only the optical mesh predictor depends on the beat.
                 and (material.mesh is None or controls.mesh_delta_rad_s is not None
                      or initial.setup.delta_rad_s == setup.delta_rad_s)
                 and previous.groups == material.groups
                 and np.array_equal(initial.pump.field[0], entrance[0]))
        # Keep the converged-initializer contract for a warm start. A new
        # weak problem can instead take just the independently checked pump.
        pump_only = (reuse and initial.setup != setup and initial.receiver is not None
                     and initial.pump_residual <= LIMITS.residual
                     and initial.transmission_residual <= LIMITS.residual)
        if not initial.fixed_point_converged and not pump_only:
            raise ValueError("initial solution must be converged")
        pump_guess = initial.pump.field
        if initial.fixed_point_converged:
            weak_guess = initial.weak.field
        if not same_z:
            pump_guess = _interpolate(z, initial.pump.z_m, pump_guess)
            weak_guess = _interpolate(z, initial.pump.z_m, weak_guess)

    weak = budget = measurement = weak_record = None
    weak_calls, weak_error = 0, np.inf
    pool = (nullcontext() if controls.workers == 1 else
            ProcessPoolExecutor(controls.workers, mp_context=get_context("spawn")))
    with core.blas_single_thread(), pool as executor:
        material.pool = executor
        material.workers = controls.workers
        coarse = None
        if coarse_group is not None:
            coarse = _Material.from_controls(*common, (coarse_group,), controls, response)
            coarse.pool, coarse.workers = executor, controls.workers
            if replay.warm_pump and initial is None:
                seed, err, trans, calls = _iterate_pump(coarse, entrance[0], controls, None)
                material.diagnostics.update(coarse_pump_calls=calls, coarse_pump_residual=err,
                                            coarse_transmission_residual=trans)
                if max(err, trans) <= LIMITS.residual:
                    pump_guess = seed.field
        if reuse:
            pump = initial.pump
            field_error = initial.pump_residual
            transmission_error = initial.transmission_residual
            pump_calls = 0
            if density is None:
                material.measure_density()
            material._update_diagnostics(previous.diagnostics)
        else:
            pump, field_error, transmission_error, pump_calls = _iterate_pump(
                material, entrance[0], controls, pump_guess)
        record = _PumpRecord(material.groups, response, discretization, dict(material.diagnostics))

        if beat_setups is not None:
            return _solve_beats(material, controls, beat_setups, pump, pump_calls, field_error,
                                transmission_error, record, reuse, vacuum_w, weak_guess)

        if max(field_error, transmission_error) <= LIMITS.residual:
            if controls.weak_map == "radial" or controls.drive == "slab_mean":
                # Only a change of weak entrance or seed power leaves
                # both the pump and the entire atomic operator unchanged.
                key = _weak_key(setup, controls)
                cached = initial._weak_record if reuse and controls.cache_operator else None
                if replay is not None:
                    operator = _weak_operator(material, pump.field, replace(
                        controls, reuse_pump_path=False), bounded=True)
                    material.diagnostics["operator_reused"] = False
                elif cached is not None and cached[0] == key:
                    _, operator, checks = weak_record = cached
                    material.diagnostics.update(checks, operator_reused=True, operator_paths=0,
                                                weak_passes=0, operator_columns=0,
                                                operator_build_s=0., weak_path_seconds=0.,
                                                weak_factorizations_per_pass=0)
                else:
                    operator = build_operator(material, pump.field, controls=controls)
                    material.diagnostics["operator_reused"] = False
                    if controls.cache_operator:
                        weak_record = (key, operator, dict(material.diagnostics))
            else:
                operator = build_operator(material, pump.field) if controls.cache_operator else None

            def weak_map(field):
                source = operator(field) if operator is not None else material(pump.field, field)
                return propagate_weak(*common, entrance[1], source_per_m=source,
                                      boundary_tolerance=None)

            if replay is not None:
                preconditioner = _coarse_operator(coarse, pump, controls, material.diagnostics)
                weak, weak_error, weak_calls = _solve_replay(
                    operator, vacuum_w, weak_guess, controls, preconditioner,
                    replay.radius_m, material.diagnostics)
            elif controls.time_order is not None or controls.drive == "slab_linear":
                from .fwm_spatial_temporal import solve_temporal
                if (material.diagnostics["operator_reused"] and initial.fixed_point_converged
                        and np.array_equal(initial.weak.field[0], entrance[1])):
                    weak, weak_error = initial.weak, initial.weak_residual
                    material.linear_drive = initial._linear_drive
                    material._update_diagnostics(initial.diagnostics)
                    material.diagnostics.update(integrated_paths=0, axial_families=0,
                                                direct_checks=0, defect_corrections=0)
                else:
                    weak, weak_error, weak_calls = solve_temporal(
                        material, pump.field, controls, operator, vacuum_w)
            else:
                guess = vacuum_w.field if weak_guess is None else weak_guess
                weak, weak_error, weak_calls = _weak_map_solve(
                    weak_map, vacuum_w, guess, controls.max_calls, controls.relaxation)
            budget = local_budget(pump, weak, setup.seed_power_w)
            measurement = receiver(setup, grid, weak.field[-1])

    return _finish(material, controls, pump, weak, measurement, budget, pump_calls, weak_calls,
                   field_error, transmission_error, weak_error, reuse, record, weak_record)


def _weak_key(setup, controls):
    return (setup.delta_rad_s, controls.weak_map, controls.mode_order,
            controls.weak_radial_order, controls.azimuthal_order, controls.drive,
            controls.time_order, controls.axial_nodes)


def _finish(material, controls, pump, weak, measurement, budget, pump_calls, weak_calls,
            field_error, transmission_error, weak_error, reuse, record, weak_record):
    setup, grid = material.setup, material.grid
    edge = max(pump.max_boundary_power_fraction,
               weak.max_boundary_power_fraction if weak is not None else 0.)
    diagnostics = material.diagnostics
    diagnostics["pump_reused"] = reuse
    diagnostics["pump_map"] = controls.pump_map
    diagnostics["radial_order"] = controls.radial_order if material.radial is not None else None
    diagnostics["lagged_pump"] = controls.lagged_pump and material.radial is None
    diagnostics["anderson_pump"] = controls.anderson_pump
    diagnostics["workers"] = controls.workers
    diagnostics["cache_operator"] = controls.cache_operator
    diagnostics["integrator"] = controls.integrator
    diagnostics["edge_fraction"] = edge
    diagnostics["edge_resolved"] = (controls.boundary_tolerance is not None and
                                    edge <= controls.boundary_tolerance)
    return FieldSolution(setup, grid, pump, weak, measurement, budget, pump_calls, weak_calls,
                         field_error, transmission_error, weak_error, material.occupancy,
                         material.occupancy_error, diagnostics, record, weak_record,
                         material.linear_drive)


def _solve_beats(material, controls, setups, pump, pump_calls, field_error, transmission_error,
                 record, reuse, vacuum, weak_guess):
    """Fork only the beat-dependent fields after one checked pump iteration."""
    from copy import copy
    from .fwm_spatial_modal_operator import _weak_operator
    from .fwm_spatial_temporal import solve_temporal_batch

    mats, vacua = [], []
    for i, setup in enumerate(setups):
        mat = copy(material)
        mat.setup = setup
        mat.diagnostics = material.diagnostics.copy()
        if i:
            # Pump-only phases do not enter the dynamics. Each beat's
            # weak pass measures its own maximum over all orientations.
            mat.diagnostics["max_grating_step_rad"] = 0.
        mats.append(mat)
        vacua.append(vacuum if not i else propagate_weak(
            setup, mat.grid, mat.z, incident_modes(setup, mat.grid), boundary_tolerance=None))

    if max(field_error, transmission_error) <= LIMITS.residual:
        ops = _weak_operator(mats[0], pump.field, controls, batch=mats)
        records = []
        for mat, op in zip(mats, ops):
            mat.diagnostics["operator_reused"] = False
            records.append((_weak_key(mat.setup, controls), op, mat.diagnostics.copy()))
        if controls.time_order is not None or controls.drive == "slab_linear":
            solved = solve_temporal_batch(mats, pump.field, controls, ops, vacua)
        else:
            solved = []
            for op, vac in zip(ops, vacua):
                def propagate(field):
                    return propagate_weak(op.setup, op.grid, material.z, vac.field[0],
                                          source_per_m=op(field), boundary_tolerance=None)
                guess = vac.field if weak_guess is None else weak_guess
                solved.append(_weak_map_solve(propagate, vac, guess, controls.max_calls,
                                              controls.relaxation))
    else:
        records = [None]*len(mats)
        solved = [(None, np.inf, 0)]*len(mats)
    results = []
    for i, (mat, weak_record, (weak, error, calls)) in enumerate(zip(mats, records, solved)):
        measurement = budget = None
        if weak is not None:
            budget = local_budget(pump, weak, mat.setup.seed_power_w)
            measurement = readout(mat.setup, mat.grid, weak.field[-1])
        mat.diagnostics.update(beat_count=len(mats), beat_index=i)
        results.append(_finish(mat, controls, pump, weak, measurement, budget,
                               0 if i else pump_calls, calls, field_error, transmission_error,
                               error, reuse or i > 0, record, weak_record))
    return tuple(results)


def _slice_groups(setup, grid, z_m, slices):
    if not isinstance(setup, Setup) or not isinstance(grid, ParaxialGrid):
        raise TypeError("spatial Setup and ParaxialGrid required")
    z = readonly_array(z_m, real=True)
    slices = tuple(slices)
    if z.ndim != 1 or len(z) < 2 or len(slices) != len(z)-1:
        raise ValueError("one transverse ensemble per axial segment required")
    groups = []
    for i, s in enumerate(slices):
        if not isinstance(s, TransversePathSet) or not s.paths:
            raise ValueError("a nonempty transverse ensemble is required")
        if (abs(s.z_m - .5*(z[i]+z[i+1])) > 1e-12*setup.cell.length_m
                or s.temperature_k != setup.temperature_k or s.mass_kg != constants.MASS_85RB):
            raise ValueError("trajectory plane or Maxwell distribution disagrees with setup")
        if np.hypot(*s.center_xy_m) + s.support_radius_m > setup.cell.radius_m:
            raise ValueError("transverse ensemble extends outside the glass wall")
        groups.append(_Group(s.paths, s.support_radius_m, s.center_xy_m,
                             s.support_area_m2, i, getattr(s, "rotations", 1)))
    return z, groups


@dataclass(frozen=True)
class DensityCheck:
    """Free-gas quadrature only. A pass cannot certify the optical response."""
    occupancy: np.ndarray
    occupancy_error: float
    grid_occupancy_error: float
    mode_grid_error: float | None

    @property
    def resolved(self):
        return self.occupancy_error <= LIMITS.relative_occupancy


def density_preflight(setup, grid, z_m, paths, controls):
    """Check a sequence of transverse slices or one CylinderPathSet.

    No optical or atomic equation is solved. The grid method checks the
    interior pixel density. The modal method checks every retained mode
    against the free-space identity, for every layer and all three beams.
    """
    from .fwm_spatial_chords import CylinderPathSet

    if not isinstance(controls, Controls) or not isinstance(grid, ParaxialGrid):
        raise TypeError("Controls and ParaxialGrid required")
    if not isinstance(setup, Setup):
        raise TypeError("Setup required")
    z = readonly_array(z_m, real=True)
    if (z.ndim != 1 or len(z) < 2 or z[0] != 0. or z[-1] != setup.cell.length_m
            or not np.allclose(np.diff(z), z[-1]/(len(z)-1), rtol=1e-10, atol=0)):
        raise ValueError("uniform z planes from zero to cell length required")
    if isinstance(paths, CylinderPathSet):
        from .fwm_spatial_global_solve import _cell_group
        groups = (_cell_group(setup, paths),)
    else:
        z, groups = _slice_groups(setup, grid, z, paths)
    with core.blas_single_thread():
        material = _Material.from_controls(setup, grid, z, groups, controls)
        material.measure_density()
    info = material.diagnostics
    return DensityCheck(material.occupancy, material.occupancy_error,
                        info.get("grid_occupancy_error", material.occupancy_error),
                        info.get("mode_grid_error"))


def solve_local(setup, grid, z_m, slices, controls, *, response=path_response, initial=None):
    """One TransversePathSet per segment at its midpoint, no axial transport.

    Clamp both grating phases and envelopes to the slice. The axial
    velocity enters only through the pump Doppler shift. Full chords
    restore the omitted axial two-photon Doppler contribution. Custom
    response callbacks define their own synthetic phase convention
    for controlled tests. Select the integration method in Controls.
    See FieldSolution for pump reuse across seed powers or delta_rad_s.
    A single grid never certifies precision.
    """
    z, groups = _slice_groups(setup, grid, z_m, slices)
    return _solve(setup, grid, z, groups, controls, response=response, initial=initial)
