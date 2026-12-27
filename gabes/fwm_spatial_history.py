"""Spatial phase and SI polarization along a moving Zeeman24 trajectory.

In a local slice the beam envelopes and weak grating phases share a fixed
z. In a finite cell both follow the 3D chord. In both cases the Doppler
shift of the pump uses the full atomic velocity exactly once.
"""

from dataclasses import dataclass
from operator import index

import numpy as np

from . import constants, core, hyperfine, observables
from .fwm_spatial_atom import evolve_atom
from .fwm_spatial_beams import TransversePathSet, _positive_int
from .fwm_spatial_contracts import Path, Setup, _scalar
from .quantum.contracts import readonly_array


# A Gaussian of power pi/2 W and radius 1 m has unit axial intensity.
_RABI_PER_FIELD = constants.rabi_freq(np.pi/2, 1.)


@dataclass(frozen=True)
class Sources:
    """Material sources in sqrt(W/m²) before the signed i*k/2 factors.

    Single-path arrays retain the time axis, with no occupancy multiplier.
    Slice averages remove that axis. The complex weak source uses Nambu
    rows (probe, conjugate*) and the supplied input columns.
    Optional Radau means have one value per time interval, before
    multiplication by its duration and the path occupancy factor. The
    optional Radau stages are demodulated but unweighted, with shape
    (intervals, 3) for the pump and (intervals, 3, 2, ncol) for weak fields.
    Apply any varying receiver weights at these positions before averaging.
    """

    pump_source: np.ndarray
    weak_source: np.ndarray | None
    diagnostics: dict
    pump_interval_mean: np.ndarray | None = None
    weak_interval_mean: np.ndarray | None = None
    pump_stages: np.ndarray | None = None
    weak_stages: np.ndarray | None = None
    pump_path: object | None = None


def _grating(setup, path, times, phase_z_m):
    r = path.at(times)
    if phase_z_m is not None:
        r[..., 2] = phase_z_m
    return setup.grating_phases(r)[..., None]


def _source_scale(setup):
    return observables.chi_phys(
        1./_RABI_PER_FIELD, hyperfine.number_density(setup.temperature_k),
        dipole=constants.DIPOLE_D1, line_strength=1./3.)


class _StageResponse:
    """Physical Radau stage sources for successive beats on one fixed chord.

    The internal assembly already supplies stage samples. Keep the corrected
    pump states and their endpoint checks in the worker only for this chord.
    Each call starts both weak histories from zero and checks its own solve.
    """

    def __init__(self, setup, path, t, stages):
        from . import fwm_spatial_atom as atom, fwm_spatial_atom_fast as fast

        self.plan = fast._plans(setup.temperature_k, setup.emission_mode)
        blocks, _, order, *_ = self.plan
        self.entry = atom._entry_state(blocks, setup.entry_f3_fraction)[order]
        self.deff = np.array([setup.detuning_rad_s-setup.wavevectors_rad_m[0]@path.velocity_m_s])
        self.dt = np.diff(t)[None]
        self.pump = np.require(stages[None]*_RABI_PER_FIELD, complex, ["C", "W"])
        self.states = np.empty((1, len(t)-1, 3*len(order)))
        self.error = np.zeros(1)
        self.positions = path.at(fast.stage_times(t))
        self.scale = _source_scale(setup)
        self.checks = None

    def __call__(self, setup, drive):
        from . import fwm_spatial_atom_fast as fast

        blocks, projection, _, ps, ws, src, read, pol = self.plan
        phases = setup.grating_phases(self.positions)[..., None]
        weak = np.ascontiguousarray((drive*phases*_RABI_PER_FIELD)[None])
        if not np.isfinite(weak).all():
            raise ValueError("nonfinite stage fields")
        steps = self.dt.shape[1]
        rho = np.empty((1, steps+1, len(self.entry)))
        polarization = np.zeros_like(self.pump)
        output = np.zeros_like(weak)
        error = np.zeros(1)
        none = np.empty((0, 0), bool)
        fast._march(self.entry, ps, ws, src, read, pol, self.dt, self.deff,
                    np.array([setup.beat_rad_s]), self.pump, weak, rho, polarization,
                    output, error, self.states, self.error, self.checks is not None,
                    none, none, 0, steps)
        if self.checks is None:
            self.checks = fast._history(blocks, projection, rho[0], polarization[0], None,
                                        self.dt[0], error[0], "supplied").diagnostics
        if not np.isfinite(output).all():
            raise ArithmeticError("nonfinite trajectory response")
        checks = dict(self.checks, max_radau_solve_residual=float(np.sqrt(error[0])))
        return self.scale*(output[0]*phases.conj()), checks


def path_response(setup, path, time_s, pump_field, weak_field=None, *,
                  phase_z_m=None, stage_samples=None, return_pump_path=False, pump_path=None,
                  weak_window=None):
    """Return unweighted chi times field at each supplied sample.

    Pump and optional weak envelopes must span the full flight in shapes
    (n,) and (n,2,ncol). Weak rows are A_s and A_c*, both already missing
    their respective plane carriers. This procedure also works at a field
    node with nonzero transported polarization. No division by local field.
    With phase_z_m specified, omit axial grating motion and hence the
    axial Raman Doppler shift. The pump still sees the physical v_z.

    The default uses the SDIRK reference. Providing stage_samples selects
    Radau with envelopes (pump, weak) at stage_times(time_s). Shapes are
    (n-1,3) and (n-1,3,2,ncol), with weak=None for a pump-only flight.
    SDIRK requires ncol=2. Radau supports any positive ncol. Supply
    bare envelopes, as at endpoints. The same path sets the grating phases
    at each drive and readout before interval averaging. Radau can retain
    or replay its pump stages for a new set of weak columns on this chord.
    For screened iterations only, weak_window selects Radau intervals
    [first, stop) for both weak drive and readout, retaining the full pump.
    """
    if not isinstance(setup, Setup) or not isinstance(path, Path):
        raise TypeError("a spatial Setup and Path are required")
    t = readonly_array(time_s, real=True)
    if t.ndim != 1 or len(t) < 2 or t[0] != 0. or t[-1] != path.duration_s:
        raise ValueError("samples must span the whole path from entry to exit")
    pump = readonly_array(pump_field)
    weak = None if weak_field is None else readonly_array(weak_field)
    if pump.shape != t.shape:
        raise ValueError("expected pump (n,) samples")
    if weak is not None:
        if weak.ndim != 3 or weak.shape[:2] != (len(t), 2) or weak.shape[2] < 1:
            raise ValueError("expected weak (n,2,ncol) samples with ncol > 0")
        if stage_samples is None and weak.shape[2] != 2:
            raise ValueError("SDIRK requires exactly two weak input columns")

    k = setup.wavevectors_rad_m
    deff = setup.detuning_rad_s - k[0] @ path.velocity_m_s
    phase_velocity = np.array(path.velocity_m_s)
    if phase_z_m is not None:
        phase_z_m = _scalar(phase_z_m, "slice z")
        phase_velocity[2] = 0.
    if weak is not None:
        phases = _grating(setup, path, t, phase_z_m)
        weak = weak * phases * _RABI_PER_FIELD
    args = (setup.temperature_k, deff, setup.beat_rad_s, t, pump * _RABI_PER_FIELD, weak)
    if stage_samples is None:
        if weak_window is not None:
            raise ValueError("weak windows require Radau stages")
        if return_pump_path or pump_path is not None:
            raise ValueError("pump paths require Radau stages")
        hist = evolve_atom(*args, entry_f3_fraction=setup.entry_f3_fraction,
                           emission_mode=setup.emission_mode)
    else:
        from . import fwm_spatial_atom_fast as radau
        p, w = stage_samples
        if p is None or (w is None) != (weak is None):
            raise ValueError("stage fields must match the supplied endpoint fields")
        stage_t = radau.stage_times(t)
        p = readonly_array(p)
        if p.shape != stage_t.shape:
            raise ValueError("expected (n-1,3) pump stage samples")
        if w is not None:
            w = readonly_array(w)
            if w.shape != (*stage_t.shape, 2, weak.shape[-1]):
                raise ValueError("expected (n-1,3,2,ncol) weak stages matching endpoints")
            stage_phases = _grating(setup, path, stage_t, phase_z_m)
            w = w * stage_phases * _RABI_PER_FIELD
        hist = radau.evolve_atom(*args, stage_samples=(p * _RABI_PER_FIELD, w),
                                 entry_f3_fraction=setup.entry_f3_fraction,
                                 emission_mode=setup.emission_mode,
                                 return_pump_path=return_pump_path, pump_path=pump_path,
                                 weak_window=weak_window)

    # chi_phys is a real prefactor. C returns the conjugate-star row
    # directly. Undo the plane grating at the current readout position.
    coefficient = _source_scale(setup)
    source = None if weak is None else coefficient * hist.weak_polarization * phases.conj()
    diagnostics = dict(hist.diagnostics)
    diagnostics["max_grating_step_rad"] = float(
        np.max(abs((k[1:]-k[0]) @ phase_velocity)) * diagnostics["max_time_step_s"])
    mean_pump = mean_weak = None
    pump_stages = weak_stages = None
    if stage_samples is not None:
        pump_stages = coefficient * hist.stage_pump_polarization
        mean_pump = coefficient * (hist.stage_pump_polarization @ radau.RADAU_WEIGHTS)
        if weak is not None:
            demodulated = hist.stage_weak_polarization * stage_phases.conj()
            weak_stages = coefficient * demodulated
            mean_weak = coefficient * np.einsum("j,ijab->iab", radau.RADAU_WEIGHTS, demodulated)
    return Sources(coefficient * hist.pump_polarization, source, diagnostics,
                   mean_pump, mean_weak, pump_stages, weak_stages,
                   hist.pump_path if return_pump_path else None)


def transverse_mean(setup, crossings, steps, sample_fields):
    """Volume-average the complex sources in a local disk for diagnostics.

    sample_fields(xyz) receives (steps+1,3) positions at the slice z and
    returns (pump, weak) as for path_response. The average includes the
    whole-chord time mean exactly once per occupancy weight. No adjustment
    is made for missing probability. This is not a spatial propagation
    operator. The latter needs local deposition before advancing each field.
    """
    if not isinstance(crossings, TransversePathSet) or not len(crossings.paths):
        raise ValueError("a nonempty transverse path set is required")
    if crossings.temperature_k != setup.temperature_k or crossings.mass_kg != constants.MASS_85RB:
        raise ValueError("thermal velocity measure must match 85Rb and the setup temperature")
    if isinstance(steps, (bool, np.bool_)) or index(steps) < 1:
        raise ValueError("positive integer step count required")
    mean_pump = 0j
    mean_weak = None
    stats = {}
    unit_age = np.linspace(0., 1., steps+1)
    with core.blas_single_thread():
        for i, path in enumerate(crossings.paths):
            t = unit_age * path.duration_s
            xyz = path.at(t)
            xyz[:, 2] = crossings.z_m
            pump, weak = sample_fields(xyz)
            hist = path_response(setup, path, t, pump, weak, phase_z_m=crossings.z_m)
            if not i:
                stats = dict(hist.diagnostics)
                if weak is not None:
                    mean_weak = np.zeros((2, 2), complex)
            elif (mean_weak is None) != (weak is None):
                raise ValueError("inconsistent weak field sampling")
            mean_pump += path.weight * np.trapezoid(hist.pump_source, unit_age)
            if mean_weak is not None:
                mean_weak += path.weight * np.trapezoid(hist.weak_source, unit_age, axis=0)
            for key, value in hist.diagnostics.items():
                if key.startswith("max_"):
                    stats[key] = max(stats[key], value)
                elif key == "minimum_pump_eigenvalue":
                    stats[key] = min(stats[key], value)
            stats["state_valid"] &= hist.diagnostics["state_valid"]
    stats.update(path_count=len(crossings.paths), occupancy=crossings.total_weight)
    return Sources(np.asarray(mean_pump), mean_weak, stats)


def _edges(edges):
    x = readonly_array(edges, real=True)
    if x.ndim != 1 or len(x) < 2 or np.any(np.diff(x) <= 0):
        raise ValueError("increasing pixel or voxel edges required")
    return x


def _centre_ticks(path, radius, step):
    """Even samples no further apart than step while the chord is within radius of the axis."""
    x, v = np.array(path.position_m[:2]), np.array(path.velocity_m_s[:2])
    a, b, c = v @ v, x @ v, x @ x - radius**2
    root = b*b - a*c
    if a == 0.:
        lo, hi = (0., path.duration_s) if c < 0. else (0., 0.)
    elif root <= 0.:
        return np.empty(0)
    else:
        lo, hi = max(0., (-b-root**.5)/a), min(path.duration_s, (-b+root**.5)/a)
    if hi <= lo:
        return np.empty(0)
    return np.linspace(lo, hi, int(np.ceil((hi-lo)/step))+1)


class ChordMesh:
    """Fixed Radau mesh predictor for a centred Gaussian pump.

    Use only the nominal waist envelope, never a fitted field or absolute
    z. All rotations and whole-slab translations see the same predictor.
    Rates control sampling, not the Hamiltonian. Compare both sources and
    gain at doubled refinement to measure the remaining time error.
    The panel widths, sampling factors and start-up cuts are numerical
    heuristics for the Kim beams. They do not imply a local error bound.
    """

    def __init__(self, setup, steps, refinement):
        if any(setup.pump.offset_xy_m):
            raise ValueError("chord mesh requires a centred pump")
        self.refinement = _positive_int(refinement, "chord_refinement")
        self.waist = setup.pump.waist_m
        self.weak = min(setup.probe.waist_m, setup.conjugate.waist_m)
        self.peak = constants.rabi_freq(setup.pump_power_w, self.waist)
        self.delta = setup.delta_rad_s
        self.scale = _positive_int(steps, "steps")/100.
        k = setup.wavevectors_rad_m
        self.kp = k[0, 2]
        self.grating = np.max(abs(k[1:]-k[0]), axis=0)
        self.lines = np.array([setup.detuning_rad_s + (g == 3)*constants.OMEGA_HF
                               + (e == 2)*constants.OMEGA_EXCITED_HF
                               for g, e in hyperfine.TRANSITIONS])
        # Signed line strengths for the difference of ground shifts, in
        # units of the reference dipole squared (d0^2/3).
        self.strengths = np.array([(3. if g == 3 else -3.)
                                   * hyperfine.uniform_manifold_dipole_fraction(g, e)
                                   for g, e in hyperfine.TRANSITIONS])

    def ticks(self, path):
        vx, vy, vz = path.velocity_m_s
        speed = np.hypot(vx, vy)
        flight = path.duration_s
        # Panel midpoints resolve variation of the monitor itself. One
        # panel suffices for a purely axial or very short window crossing.
        panels = max(1, int(np.ceil(speed*flight/min(self.waist/6., self.weak/2.))))
        dt = flight/panels
        mid = (np.arange(panels)+.5)*dt
        x, y = path.position_m[:2]
        r2 = (x+vx*mid)**2 + (y+vy*mid)**2
        omega = self.peak*np.exp(-r2/self.waist**2)
        det = self.lines - self.kp*vz
        gamma = constants.GAMMA
        # Saturate the far-detuned Omega^2/(4 Delta) scale near a line.
        # Both the shift and the grating bound are angular frequencies.
        power = omega[:, None]**2
        shift = (.25*power*det/(det**2 + .5*power + gamma**2)) @ self.strengths
        grating = self.grating[0]*speed + self.grating[2]*abs(vz)
        width = gamma + grating + .25*abs(shift)
        raman = width/np.hypot(width, self.delta + shift)
        nearest = np.min(abs(det))
        optical = omega/np.hypot(omega, np.hypot(gamma, nearest))

        # Far wings need only transit resolution. Resolve optical pumping
        # near a Doppler-shifted line and tighten around the Raman sweep.
        drive = np.exp(-r2/(3*self.weak)**2)
        transit = speed/self.waist
        rate = np.maximum(5.*transit, .5*gamma*optical**2)
        rate = np.maximum(rate, drive*np.maximum(grating, gamma*(.4+.6*raman)))
        # A detuning ramp accumulates phase quadratically with time.
        # The inverse sweep time scales as sqrt(|d shift / dt|). Use the
        # waist crossing scale even at the turning point of the shift.
        # Beyond the crossing, cap the shift at its resonant magnitude.
        sweep = np.sqrt(2.*transit*np.minimum(abs(shift), abs(self.delta)))
        rate = np.maximum(rate, 7.*sweep*raman*drive)
        counts = np.maximum(1, np.ceil(self.scale*dt*rate).astype(np.intp))
        ends = np.cumsum(counts)
        start = np.repeat(ends-counts, counts)
        ticks = (np.repeat(np.arange(panels), counts)
                 + (np.arange(ends[-1])-start)/np.repeat(counts, counts))*dt
        # A window can inject an unpumped atom directly into light. Do
        # not spend the whole wing budget on that initial transient.
        if self.peak:
            ticks = np.append(ticks, 2./gamma/self.scale)
            # Near a pump line, a weak abrupt entry also launches a fast
            # excited hyperfine transient. Resolve its first few cycles.
            entry = self.peak*np.exp(-(x*x+y*y)/self.waist**2)
            if nearest < 3.*gamma and entry < gamma:
                # The negative eigenvalue left behind is proportional to
                # the step anywhere in this stretch, not only at its start.
                startup = .125/(constants.OMEGA_EXCITED_HF*max(1., self.scale))
                ticks = np.append(ticks, np.arange(1, 257)*startup)
        return ticks


def _ticks(path, axes, steps, centre=None, mesh=None):
    flight = path.duration_s
    ticks = [np.linspace(0., flight, steps+1) if mesh is None else mesh.ticks(path)]
    if centre is not None:
        ticks.append(_centre_ticks(path, *centre))
    for edges, start, speed in zip(axes, path.position_m, path.velocity_m_s):
        if speed != 0.:
            # Only divide for faces within the actual displacement.
            finish = start + speed*flight
            lo, hi = sorted((start, finish))
            faces = edges[(edges > lo) & (edges < hi)]
            ticks.append((faces-start)/speed)
    tol = 64*np.finfo(float).eps*flight
    t = np.sort(np.concatenate(ticks))
    t = t[(t > tol) & (t < flight-tol)]
    t = np.r_[0., t[np.diff(t, prepend=0.) > tol], flight]

    if mesh is not None and mesh.refinement > 1:
        # Split *after* merging face hits, including short window pieces.
        n = mesh.refinement
        t = np.r_[(t[:-1, None] + np.diff(t)[:, None]*(np.arange(n)/n)).ravel(), flight]
    mid = .5*(t[:-1]+t[1:])
    ids = np.empty((len(mid), len(axes)), dtype=np.intp)
    inside = np.ones(len(mid), bool)
    for d, (edges, start, speed) in enumerate(zip(axes, path.position_m, path.velocity_m_s)):
        coord = start + speed*mid
        inside &= (coord >= edges[0]) & (coord <= edges[-1])
        ids[:, -1-d] = np.minimum(np.searchsorted(edges, coord, side="right")-1, len(edges)-2)
    ids[~inside] = -1
    return t, ids


def chord_times(path, x_edges_m, y_edges_m, z_edges_m=None, *, steps=1, centre=None, mesh=None):
    """Union of time samples and face hits on the full path.

    Return ticks from zero through duration, plus integer rows (iy,ix)
    or (iz,iy,ix) for each interval midpoint. Rows outside are ALL -1,
    so mask them before indexing. On a parallel face choose the higher
    index and include the final outer edge. Merge roundoff-coincident hits.
    centre=(radius_m, step_s) adds samples at most step_s apart within that
    distance of the cell axis, where the weak beams drive the atom.
    A ChordMesh replaces the uniform ticks and refines the final union.
    """
    if not isinstance(path, Path):
        raise TypeError("a spatial Path is required")
    if isinstance(steps, (bool, np.bool_)) or index(steps) < 1:
        raise ValueError("positive integer step count required")
    axes = (_edges(x_edges_m), _edges(y_edges_m))
    if z_edges_m is not None:
        axes += (_edges(z_edges_m),)
    return _ticks(path, axes, steps, centre, mesh)


def transverse_occupancy(crossings, x_edges_m, y_edges_m):
    """Free-gas density in rectangular pixels fully inside the sampled disk.

    For a gas with no fields the local pump state equals this density times
    the entry state. Face splitting is independent of the ODE time step.
    """
    x, y = _edges(x_edges_m), _edges(y_edges_m)
    cx, cy = crossings.center_xy_m
    if np.hypot(max(abs(x-cx)), max(abs(y-cy))) > crossings.support_radius_m:
        raise ValueError("pixel corners outside transverse support")
    area = np.outer(np.diff(y), np.diff(x))
    occ = np.zeros_like(area)
    for path in crossings.paths:
        t, ids = _ticks(path, (x, y), 1)
        keep = ids[:, 0] >= 0
        fraction = np.diff(t)[keep] / path.duration_s
        np.add.at(occ, tuple(ids[keep].T), path.weight*fraction)
    return crossings.support_area_m2 * occ / area
