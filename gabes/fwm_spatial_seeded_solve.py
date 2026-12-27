"""Mean field and noise spectrum of a whole cell with a finite seed.

An option next to :mod:`gabes.fwm_spatial_noise_solve`, whose weak seed stays the
default: ``noise_spectrum(solution, W)`` here is that function until
``finite_seed=True``. The pump, chords and weak basis are those of a converged
gain solution. Three steps follow.

1. *Mean field.* The seed of ``seed_power_w`` belongs to the mean state of every
   atom. Its slab means solve ``m = L_in + L D(m)`` with ``D`` the nonlinear
   deposit of the chords. The weak operator of the gain at the carrier is the
   preconditioner, so the weak solution is the start.
2. *Receivers.* The seed links the field at ``+W`` to the conjugate field at
   ``-W``. A receiver has four rows ``(a_s(W), a_c^dagger(-W), a_s^dagger(-W),
   a_c(W))`` with commutator signs ``(+, -, -, +)``. ``mu = L^dagger (u + D'^dagger
   mu)`` is solved by GMRES with the same preconditioner. One backward march per
   chord gives ``D'^dagger mu`` for all receivers and frequencies, without
   assembling an operator.
3. *Noise.* The same march with the final ``mu`` gives both orderings of the
   Langevin force. Drive and emission share all samples, so the commutator closes
   on every mesh.

The noise holds the vacuum of both arms, the Langevin force of the seeded atoms,
their Poisson arrivals and the saturation of the gain, for the given seed power.

**The pump is given**: it feels neither the seed nor the fluctuations and has no
noise of its own. :class:`PumpCheck` measures what that leaves out of the mean
field, averaged over the cell.
"""

from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, replace
from multiprocessing import get_context

import numpy as np

from . import constants, core, hyperfine
from . import fwm_spatial_noise_solve as weak
from .fwm_spatial_history import _RABI_PER_FIELD, path_response
from .fwm_spatial_local import FieldSolution, _Material, _pump_discretization
from .fwm_spatial_modal_operator import _orbit_samples, build_operator, modal_nodes
from .fwm_spatial_noise import WeakPlanes, _fixed_point, _no_kicks, photon_coupling
from .fwm_spatial_pump import _weak_half
from .fwm_spatial_seeded import _DAGGER, mean_couplings
from .fwm_spatial_seeded_fast import seeded_chord, zeeman_plan
from .quantum.contracts import readonly_array

_SIGNS = np.array([1., -1., -1., 1.])
_RULE = np.array(weak.fast.RADAU_WEIGHTS)
PUMP_TOLERANCE = .02                                   # in ln G, the tolerance of the gain
RINGS = 12
_PUMP_CHECK_TOLERANCE = 1e-3                          # of the receivers of the exit power


@dataclass(frozen=True)
class PumpCheck:
    """What the given pump leaves out of the mean field, averaged over the cell.

    ``polarization`` (slab) is the change of the pump polarization by the seed
    relative to the pump's own, both projected on the pump. ``amplitude`` (slab)
    is the relative complex change of the pump at each slab that follows from it,
    averaged over the pump intensity. ``ln_gain`` (slab, arm) is its first-order
    effect on ln G of both arms through the measured response of the exit power to
    the pump in each slab and ring. ``power_to_arms_w`` is what both arms gained,
    ``power_w`` the pump power at the entrance.
    """

    polarization: np.ndarray
    amplitude: np.ndarray
    ln_gain: np.ndarray
    power_to_arms_w: float
    power_w: float

    @property
    def effect(self):
        """Estimated change of ln G of both arms."""
        return self.ln_gain.sum(axis=0)

    @property
    def negligible(self):
        """Within the tolerance of the gain, also when the slabs cancel."""
        return bool(np.max(abs(self.effect)) <= PUMP_TOLERANCE)


@dataclass(frozen=True)
class SeededMean:
    """Mean field of one seed power. ``gain`` and ``weak_gain`` are (probe, conjugate) power ratios.

    In slab_linear, the mode axis of slab_means holds the constant modes
    followed by the slope modes in each slab.
    """

    seed_power_w: float
    slab_means: np.ndarray                             # (slab, mode, arm), sqrt of photon flux
    exit_field: np.ndarray
    gain: tuple
    weak_gain: tuple
    residual: float
    iterations: int

    @property
    def saturation(self):
        """Relative change of both gains by the finite seed."""
        return tuple(a/b-1 for a, b in zip(self.gain, self.weak_gain))


@dataclass(frozen=True)
class SeededSpectrum(weak.NoiseSpectrum):
    """A :class:`NoiseSpectrum` that holds for ``mean.seed_power_w`` only.

    ``commutator_error`` lists ``[X_+, X_+^dagger]``, ``[X_-, X_-^dagger]`` and
    ``[X_+, X_-^dagger]`` for the two halves of the detected current. ``passes``
    counts the marches over all chords.
    """

    mean: SeededMean | None = None
    pump_check: PumpCheck | None = None
    passes: int = 0

    @property
    def resolved(self):
        return self.status == "RESOLVED" and self.pump_check.negligible


# --- One chord ------------------------------------------------------------------

def _functions(setup, points):
    """``g`` times the grating phase, (point, copy, arm)."""
    return setup.grating_phases(points)*photon_coupling(2*np.pi/setup.wavelengths_m[1:])


def _chord_pass(setup, pairs, offsets, basis, second_harmonic, mean, mus, pump_field, segment, check):
    """Deposit of the mean field and adjoint response and noise of the receivers.

    ``mean`` (slab, mode, arm) holds slab means in square root of photon flux and
    ``mus`` (receiver, slab, mode, row) the receivers with ``offsets`` their
    analysis frequencies and ``pairs`` the setups at both sidebands.
    """
    path, t, ids, coords, weights, _, copies = segment
    points, samples, layers = _orbit_samples(basis, coords, modal_nodes(coords, "radau5")[0], ids[0], copies)
    points, samples, layers = points[1:], samples[1:], layers[1:]
    steps, slabs, count = len(t)-1, len(mean), 0 if mus is None else len(mus)
    dz = basis.z_m[1]-basis.z_m[0]
    density = hyperfine.number_density(setup.temperature_k)*dz
    rate = density*weights[0]/(t[1]-t[0])/copies
    rule = (np.diff(t)[:, None]*_RULE).ravel()
    pump = pump_field*_RABI_PER_FIELD
    take = [(k, np.flatnonzero(layers == k)) for k in np.unique(layers)]

    base = _functions(setup, points)
    f = np.einsum("nkam,nma->nka", samples, mean[layers], optimize=True)*base
    seed = np.moveaxis(mean_couplings(f), 1, 2)                  # (point, port, copy)
    if check:                                                    # one more copy without the seed
        seed = np.concatenate((seed, np.zeros((*seed.shape[:2], 1))), axis=2)
    detectors = None
    if count:
        both = [np.concatenate((_functions(plus, points), _functions(minus, points).conj()), axis=2)
                for plus, minus in pairs]
        detectors = np.zeros((len(points), 4, seed.shape[2], count), complex)
        for r, mu in enumerate(mus):
            seen = np.empty((*points.shape[:2], 4), complex)
            seen[..., :2] = np.einsum("nkam,nma->nka", samples, mu[layers][..., :2], optimize=True)
            seen[..., 2:] = np.einsum("nkam,nma->nka", samples.conj(), mu[layers][..., 2:], optimize=True)
            detectors[:, :, :copies, r] = (seen*both[r]*_SIGNS).conj().swapaxes(1, 2)

    def stages(a):
        return a.reshape(steps, 3, *a.shape[1:])
    chord = seeded_chord(
        zeeman_plan(setup.temperature_k, setup.entry_f3_fraction, second_harmonic,
                    setup.emission_mode),
        setup.detuning_rad_s-setup.wavevectors_rad_m[0]@path.velocity_m_s, setup.beat_rad_s, t, pump,
        stages(seed), None if detectors is None else stages(detectors), offsets or 0.)

    deposit = np.zeros((slabs, basis.count, 2), complex)
    dipoles = chord.dipoles[..., :copies].reshape(-1, 4, copies)[:, :2].swapaxes(1, 2)*base.conj()*rule[:, None, None]
    for k, ix in take:
        deposit[k] = -1j*rate*np.einsum("nkam,nka->ma", samples[ix].conj(), dipoles[ix], optimize=True)*[1., -1.]
    out = {"deposit": deposit}
    if count:
        out["adjoint"] = adjoint = np.zeros((count, slabs, basis.count, 4), complex)
        moved, ordered = (a.reshape(-1, 4, seed.shape[2], count)[:, :, :copies]
                          for a in (chord.commuted, chord.ordered))
        for r in range(count):
            felt = moved[..., r][:, _DAGGER].swapaxes(1, 2)*both[r]
            for k, ix in take:
                adjoint[r, k, :, :2] = np.einsum("nkam,nka->ma", samples[ix], felt[ix, :, :2], optimize=True)
                adjoint[r, k, :, 2:] = np.einsum("nkam,nka->ma", samples[ix].conj(), felt[ix, :, 2:], optimize=True)
        adjoint[:] = -rate*adjoint.conj()
        dagger = detectors[:, _DAGGER, :copies].conj()
        greater = rate*np.einsum("npkr,npks->rs", ordered, dagger, optimize=True)
        response = rate*np.einsum("npkr,npks->rs", moved, dagger, optimize=True)
        greater, response = greater+greater.conj().T, response+response.conj().T
        out["noise"] = np.stack((greater, greater-response))
    if check:
        # Each stage of a chord counts with its share of the gas, in slabs and rings about the pump.
        ring = np.hypot(points[:, 0, 0], points[:, 0, 1])*RINGS/(2.5*setup.pump.waist_m)
        ring = np.minimum(ring.astype(int), RINGS-1)
        cell = layers*RINGS+ring
        half = pump.ravel()/2
        p = chord.pump_dipoles.reshape(-1, seed.shape[2])
        own, change = p[:, -1], p[:, :copies].mean(axis=1)-p[:, -1]
        share = rate*copies*rule
        columns = [share*half.conj()*change, share*half.conj()*own, share*abs(half)**2]
        x, y = np.moveaxis(chord.pumped.reshape(-1, 2, seed.shape[2], count)[:, :, :copies].sum(axis=2), 1, 0)
        a, b = pump.ravel().real[:, None], pump.ravel().imag[:, None]
        columns += [*(-1j*rate*(a*x+b*y)).T, *(-1j*rate*(a*y-b*x)).T]
        out["pump"] = np.stack([np.bincount(cell, c.real, slabs*RINGS)+1j*np.bincount(cell, c.imag, slabs*RINGS)
                                for c in columns]).reshape(len(columns), slabs, RINGS)
    return out


# --- Linear algebra -------------------------------------------------------------

def _gmres(apply, start, tolerance, limit=60):
    """Solve ``x-apply(x, rows) = start`` for all rows, which share every call of ``apply``.

    ``tolerance`` has one value per row. A row that has converged leaves the calls.
    """
    norm = np.linalg.norm(start, axis=1)
    out, active = np.zeros_like(start), np.flatnonzero(norm > 0)
    basis = np.zeros((limit+1, *start.shape), complex)
    basis[0, active] = start[active]/norm[active, None]
    h = np.zeros((len(start), limit+1, limit), complex)
    for k in range(limit):
        w = basis[k, active]-apply(basis[k, active], active)
        for _ in range(2):
            for j in range(k+1):
                c = np.einsum("rn,rn->r", basis[j, active].conj(), w)
                h[active, j, k] += c
                w = w-c[:, None]*basis[j, active]
        size = np.linalg.norm(w, axis=1)
        h[active, k+1, k] = size
        basis[k+1, active] = w/np.where(size > 1e-300, size, 1.)[:, None]
        left = []
        for r in active:
            right = np.zeros(k+2, complex)
            right[0] = norm[r]
            y = np.linalg.lstsq(h[r, :k+2, :k+1], right, rcond=None)[0]
            if np.linalg.norm(right-h[r, :k+2, :k+1]@y) <= tolerance[r]*norm[r]:
                out[r] = y@basis[:k+1, r]
            else:
                left.append(r)
        active = np.array(left, int)
        if not left:
            return out
    raise ArithmeticError("the seeded receivers did not converge")


def _anderson(residual, start, tolerance, limit=60, depth=6):
    """Find ``residual(x) = 0`` with ``x+residual(x)`` a contraction close to the solution."""
    x, xs, rs = start, [], []
    for k in range(limit):
        r, payload = residual(x)
        size = np.linalg.norm(r)/np.linalg.norm(x)
        if size <= tolerance:
            return x, payload, size, k+1
        xs, rs = (xs+[x])[-depth:], (rs+[r])[-depth:]
        step = x+r
        if len(rs) > 1:
            dr = np.stack([rs[-1]-a for a in rs[:-1]], axis=1)
            dx = np.stack([xs[-1]-a for a in xs[:-1]], axis=1)
            # The deposit is not complex linear, so the coefficients are real.
            c = np.linalg.lstsq(np.concatenate((dr.real, dr.imag)), np.r_[r.real, r.imag], rcond=1e-12)[0]
            step = step-(dx+dr)@c
        x = step
    raise ArithmeticError("the seeded mean field did not converge")


class _Cell:
    """Planes, chords and the weak operator of one gain solution."""

    def __init__(self, solution, controls, executor, second_harmonic):
        self.setup, self.grid, self.z = solution.setup, solution.grid, solution.pump.z_m
        self.second_harmonic = second_harmonic
        record = solution._pump_record
        material = _Material.from_controls(self.setup, self.grid, self.z, record.groups,
                                           controls, record.response)
        material.pool, material.workers = executor, controls.workers
        self.material = material
        operator = build_operator(material, solution.pump.field, controls=replace(controls, cache_operator=True))
        basis, matrix = operator.basis, operator.matrix
        self.modes = np.stack([weak._plane_profiles(basis, self.grid, arm) for arm in (1, 2)], axis=-1)
        self.linear_moment = operator.linear_moment
        self.sampler = basis.for_paths(linear=self.linear_moment) if hasattr(basis, "for_paths") else basis
        self.shape = len(self.z)-1, self.sampler.count
        k = 2*np.pi/self.setup.wavelengths_m[1:]
        row = np.tile(.5*(self.z[1]-self.z[0])*np.sqrt(k)*[1., -1.], len(matrix)//2)
        column = np.tile(np.sqrt(k), len(matrix)//2)
        self.weak_drive = lambda x: 1j*row*(matrix@(column*x))
        self.weak_adjoint = lambda x, m=matrix.conj().T: -1j*column*(m@(row*x))
        self.planes = self.planes_at(self.setup)
        self.dark = np.zeros((*self.grid.shape, 2), complex)
        self.segments = list(material._segments(grouped=True))
        pump = material._prepare_pump(solution.pump.field)
        self.pump_stages = []
        for segment in self.segments:
            drives = material._pump_on_path(pump, segment[3])
            self.pump_stages.append(drives[1] if isinstance(drives, tuple) else
                                    material.basis.sample(drives, modal_nodes(segment[3], "radau5")[0]))
        self.passes = 0

    def planes_at(self, setup):
        half = _weak_half(setup, self.grid, self.z[1]-self.z[0])[..., 0]
        return WeakPlanes(half, len(self.z)-1, modes=self.modes, linear_moment=self.linear_moment)

    def chords(self, mean, pairs=(), offsets=(), mus=None, check=False):
        """One pass over all chords, a list of results in chord order."""
        self.passes += 1

        def tasks():
            for segment, stages in zip(self.segments, self.pump_stages):
                yield (), (self.setup, pairs, offsets, self.sampler, self.second_harmonic, mean, mus,
                           stages, segment, check), {}
        with core.blas_single_thread():
            return [x for _, x in self.material._ordered(_chord_pass, tasks())]

    # The preconditioner: the weak medium at the carrier for the upper pair, its conjugate for the lower.
    def weak_means(self, start):
        return _fixed_point(lambda x: self.planes.forward(self.dark, self.weak_drive(x))[0], start, 1e-12)

    def weak_receiver(self, start):
        upper, lower = np.split(start, 2)
        def one(b):
            if not np.any(b):
                return b
            return _fixed_point(lambda x: self.planes.backward(self.dark, self.weak_adjoint(x))[0], b, 1e-12)
        return np.concatenate((one(upper), one(lower.conj()).conj()))

    def weak_backward(self, mu):
        upper, lower = np.split(mu, 2)
        return np.concatenate((self.planes.backward(self.dark, self.weak_adjoint(upper))[0],
                               self.planes.backward(self.dark, self.weak_adjoint(lower.conj()))[0].conj()))


def _backward(planes, u, kicks):
    """Both pairs of rows; the lower one propagates with the conjugate of its planes at ``-W``."""
    upper = planes[0].backward(u[..., :2], kicks[..., :2].ravel())
    lower = planes[1].backward(u[..., 2:].conj(), kicks[..., 2:].conj().ravel())
    return (np.concatenate((upper[0], lower[0].conj())),
            np.concatenate((upper[1], lower[1].conj()), axis=-1))


def _rows(mu, shape):
    """Flat (upper, lower) to (slab, mode, row)."""
    return np.concatenate([x.reshape(*shape, 2) for x in np.split(mu, 2)], axis=-1)


def _mean_field(cell, entrance, power, tolerance):
    """The nonlinear slab means for ``entrance`` in square root of photon flux."""
    start, _ = cell.planes.forward(entrance, _no_kicks(cell.planes))
    first = cell.weak_means(start)
    none = np.linalg.norm(first) == 0

    def deposit(x):
        parts = [p["deposit"] for p in cell.chords(x.reshape(*cell.shape, 2))]
        return np.sum(parts, axis=0).ravel()

    def residual(x):
        d = deposit(x)
        full = cell.planes.forward(entrance, d)[0]
        return cell.weak_means(full-cell.planes.forward(cell.dark, cell.weak_drive(x))[0])-x, d
    if none:
        raise ValueError("a seed at the entrance required")
    x, d, size, count = _anderson(residual, first, tolerance)
    exit_field = cell.planes.forward(entrance, d)[1]
    weak_exit = cell.planes.forward(entrance, cell.weak_drive(first))[1]
    wavelengths = cell.setup.wavelengths_m[1:]
    gains = [tuple(np.sum(abs(a)**2, axis=(0, 1))/np.sum(abs(entrance)**2)*wavelengths[0]/wavelengths)
             for a in (exit_field, weak_exit)]
    return SeededMean(power, x.reshape(*cell.shape, 2), exit_field, *gains, float(size), count)


def _pump_response(parts, flux):
    """``d ln G`` of both arms per relative change of the pump, its (real, imaginary) part.

    Shape (2, arm, slab, ring). The receivers of the exit power are the last two.
    """
    total = np.sum([p["pump"][3:] for p in parts], axis=0)
    return total.reshape(2, -1, *total.shape[1:])[:, -2:].real/flux[:, None, None]


def _pump_check(cell, mean, parts, flux):
    """Sum the slabs and rings of ``_chord_pass`` and carry the pump change along z."""
    change, own, norm = np.sum([p["pump"][:3] for p in parts], axis=0)
    k = 2*np.pi/cell.setup.wavelengths_m[0]
    dz = cell.z[1]-cell.z[0]
    scale = -1j*photon_coupling(k)**2*hyperfine.number_density(cell.setup.temperature_k)*dz
    kick = scale*np.divide(change, norm, out=np.zeros_like(change), where=norm.real > 0)
    amplitude = np.cumsum(kick, axis=0)-kick/2
    real, imag = _pump_response(parts, flux)
    effect = np.sum(real*amplitude.real+imag*amplitude.imag, axis=2).T
    weight = norm.real/np.maximum(norm.real.sum(axis=1, keepdims=True), 1e-300)
    own = np.where(abs(own.sum(axis=1)) > 0, own.sum(axis=1), np.nan)
    setup = cell.setup
    to_arms = mean.seed_power_w*(sum(mean.gain)-1)
    return PumpCheck(abs(change.sum(axis=1)/own), np.sum(amplitude*weight, axis=1), effect,
                     float(to_arms), setup.pump_power_w)


# --- The option -----------------------------------------------------------------

def seeded_spectrum(solution, analysis_rad_s, controls=None, *, seed_power_w=None, second_harmonic=False,
                    efficiency=1., balance=1., arm_response=None, added=0., seed_excess=0., status=None,
                    tolerance=1e-8, mean_tolerance=1e-8):
    """``S(W)`` with the seed of ``seed_power_w`` (that of the setup by default) in the mean state.

    The detection arguments are those of
    :func:`gabes.fwm_spatial_noise_solve.noise_spectrum`. ``second_harmonic`` keeps
    the even operators at twice the beat, a check that costs more. All chords are
    summed. ``sampling_error`` is the scatter of the atomic noise over the chords at
    a fixed mean field and fixed receivers.
    """
    run = solution
    solution = getattr(run, "solution", run)
    if not isinstance(solution, FieldSolution) or solution.weak is None:
        raise ValueError("a gain solution with weak fields is required")
    if controls is None:
        resolution = solution.diagnostics.get("resolution")
        if resolution is None:
            raise ValueError("controls of the gain solution required")
        controls = resolution.controls
    record, info = solution._pump_record, solution.diagnostics
    if record.discretization != _pump_discretization(controls) or (
            info.get("weak_map"), info.get("drive")) != (controls.weak_map, controls.drive):
        raise ValueError("controls differ from those of the gain solution")
    if controls.drive not in ("slab_mean", "slab_linear"):
        raise ValueError("the noise receiver requires slab_mean or slab_linear")
    if record.response is not path_response:
        raise ValueError("a finite seed needs the atoms of the gain, not a custom response")
    w = np.atleast_1d(readonly_array(analysis_rad_s, real=True))
    if w.ndim != 1 or not len(w):
        raise ValueError("one axis of analysis frequencies required")
    added, seed_excess = weak._amplitudes(added, len(w)), weak._amplitudes(seed_excess, len(w))
    setup, grid = solution.setup, solution.grid
    power = setup.seed_power_w if seed_power_w is None else float(seed_power_w)
    if not np.isfinite(power) or power <= 0:
        raise ValueError("a positive seed power required")
    eta = np.broadcast_to(np.asarray(efficiency, float), grid.shape+(2,))
    if not np.isfinite(eta).all() or eta.min() < 0 or eta.max() > 1:
        raise ValueError("efficiencies must lie between 0 and 1")
    h = np.ones((len(w), 2)) if arm_response is None else np.asarray(arm_response, complex)
    if h.shape != (len(w), 2) or not np.isfinite(h).all():
        raise ValueError("arm_response (frequency, 2) required")

    # Square root of photon flux per pixel.
    wavelengths = setup.wavelengths_m[1:]
    per_watt = wavelengths*(1/(2*np.pi*constants.HBAR*constants.C_LIGHT))
    entrance = solution.weak.field[0][..., 0]*np.sqrt(per_watt*grid.pixel_area_m2*power)
    pool = (nullcontext() if controls.workers == 1 else
            ProcessPoolExecutor(controls.workers, mp_context=get_context("spawn")))
    with core.blas_single_thread(), pool as executor:
        cell = _Cell(solution, controls, executor, bool(second_harmonic))
        mean = _mean_field(cell, entrance, power, mean_tolerance)
        bright = mean.exit_field
        current = bright*[1., -float(balance)]
        shot = np.array([np.sum(eta*abs(current*r)**2) for r in h])
        if np.any(shot <= 0):
            raise ValueError("no detected signal light; shot-noise units are undefined")
        # Two receivers per frequency, the halves of the current, then the exit power of both arms.
        exits, offsets, pairs, planes = [], [], [], []
        for x, r in [*zip(w, h), (0., None)]:
            sides = [replace(setup, delta_rad_s=setup.delta_rad_s+s*x) for s in (1, -1)]
            u = np.zeros((2, *grid.shape, 4), complex)
            if r is None:
                for arm in range(2):
                    u[arm, ..., arm], u[arm, ..., 2+arm] = bright[..., arm], bright[..., arm].conj()
            else:
                u[0, ..., :2], u[1, ..., 2:] = eta*current*r.conj(), eta*current.conj()*r.conj()
            free = [cell.planes_at(s) for s in sides]
            for one in u:
                exits.append(one)
                offsets.append(x)
                pairs.append(tuple(sides))
                planes.append(free)
        silent, none = np.zeros((*grid.shape, 4), complex), np.zeros((*cell.shape, 4), complex)
        start = np.array([cell.weak_receiver(_backward(p, u, none)[0]) for p, u in zip(planes, exits)])

        def adjoint(mus, rows, **options):
            parts = cell.chords(mean.slab_means, tuple(pairs[r] for r in rows), tuple(offsets[r] for r in rows),
                                np.array([_rows(mu, cell.shape) for mu in mus]), **options)
            return np.sum([p["adjoint"] for p in parts], axis=0), parts

        def difference(mus, rows):
            kicks, _ = adjoint(mus, rows)
            return np.array([cell.weak_receiver(_backward(planes[r], silent, d)[0]-cell.weak_backward(mu))
                             for r, d, mu in zip(rows, kicks, mus)])
        mus = _gmres(difference, start, [tolerance]*(2*len(w))+[max(tolerance, _PUMP_CHECK_TOLERANCE)]*2)
        kicks, parts = adjoint(mus, range(len(mus)), check=True)
        inputs = np.array([_backward(p, u, d)[1] for p, u, d in zip(planes, exits, kicks)])
        flux = np.sum(abs(bright)**2, axis=(0, 1))
        check = _pump_check(cell, mean, parts, flux)

    noise = np.array([p["noise"] for p in parts])      # (chord, ordering, receiver, receiver)
    closed = np.sum(noise[:, 0]-noise[:, 1], axis=0)
    times = np.ones(len(parts), int)
    out = {name: np.empty(len(w)) for name in ("ratio", "sampling", "vacuum", "atomic", "seed", "loss")}
    errors = np.empty((len(w), 3))
    for i in range(len(w)):
        a = slice(2*i, 2*i+2)
        entry, leave = inputs[a].reshape(2, -1, 4), np.array(exits[a]).reshape(2, -1, 4)
        size = np.sum(abs(leave)**2)/2
        broken = (np.einsum("rnj,j,snj->rs", entry.conj(), _SIGNS, entry)+closed[a, a]
                  - np.einsum("rnj,j,snj->rs", leave.conj(), _SIGNS, leave))/size
        errors[i] = broken[0, 0].real, broken[1, 1].real, abs(broken[0, 1])
        joint = entry.sum(axis=0)
        force, sigma = weak._estimate(noise[:, 0, a, a].sum(axis=(1, 2)).real*len(parts), times)
        out["vacuum"][i] = np.sum(abs(joint[:, [0, 3]])**2)/shot[i]
        out["atomic"][i], out["sampling"][i] = force/shot[i], sigma/shot[i]
        mode = entrance.reshape(-1, 2)
        overlap = np.sum(joint[:, :2].conj()*mode)+np.sum(joint[:, 2:].conj()*mode.conj())
        out["seed"][i] = seed_excess[i]*abs(overlap)**2/(4*np.vdot(mode, mode).real*shot[i])
        out["loss"][i] = 1-np.sum(abs(leave)**2)/2/shot[i]
    out["ratio"] = out["vacuum"]+out["atomic"]+out["seed"]+out["loss"]+added
    status = solution.status if status is None else status
    if status not in ("UNCONVERGED", "UNRESOLVED") and np.any(abs(errors) > weak.COMMUTATOR_TOLERANCE):
        status = "UNRESOLVED"
    statement = f"finite seed of {power*1e6:g} uW, pump given"
    if not check.negligible:
        statement += "; the pump changes ln G by more than its tolerance"
    return SeededSpectrum(w, out["ratio"], out["sampling"], out["vacuum"], out["atomic"], out["seed"],
                          out["loss"], added, errors, np.zeros_like(errors), mean.gain, status,
                          len(parts), len(parts), statement, mean, check, cell.passes)


def noise_spectrum(solution, analysis_rad_s, controls=None, *, finite_seed=False, **options):
    """The weak-seed spectrum, or with ``finite_seed`` that of :func:`seeded_spectrum`."""
    function = seeded_spectrum if finite_seed else weak.noise_spectrum
    return function(solution, analysis_rad_s, controls, **options)


def run_noise(setup, resolution, analysis_rad_s, *, finite_seed=False, **options):
    """Solve the gain with one explicit discretization, then its noise."""
    from .fwm_spatial_reference import run_reference
    run = run_reference(setup, resolution)
    if run.solution is None or run.solution.weak is None:
        return run, None
    return run, noise_spectrum(run, analysis_rad_s, finite_seed=finite_seed, **options)
