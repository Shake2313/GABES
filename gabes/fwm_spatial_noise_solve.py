"""Noise spectrum of one detector for a converged spatial FWM solution.

:func:`noise_spectrum` takes the pump, the chords and the weak basis of a gain
solution and evaluates the readout law of :mod:`gabes.detection`,

    S(W) = 1 + 2 u^dagger C u / I0 + eps,

for an intensity-difference detector that collects both weak arms. The mean
output field is the gain solution at the carrier. At each sideband ``+-W``

1. the weak operator ``P`` is assembled on all chords with the same pump,
2. one backward solve on the optical planes gives ``mu = G_out^dagger u`` and
   the entrance receiver ``T^dagger u``, where the vacuum and the seed enter,
3. every chord is integrated once for each sideband with ``mu`` as its only
   receiver: ``<X X^dagger>`` and ``<X^dagger X>`` of its Langevin force.

The rotated copies of a chord share the pump path and the weak factorization but
have their own receivers, since the tilted beams tell them apart. Emission and
drive use the same samples of the same functions, so the output commutator
closes on every mesh with a direct operator. With ``drive="slab_linear"``,
the drive and receiver both include the slope. Temporal compression needs
an independent check against the direct result.

The seed is weak here. The atoms respond to first order in it and their noise is
that of the pump-driven atom. ``S`` then does not depend on the seed power.
Changes of the atomic noise and of the gain by the seed itself
(:func:`gabes.fwm_spatial_noise.seed_noise`) are left out, and so is pump noise.
"""

from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import lru_cache
from multiprocessing import get_context

import numpy as np

from . import core, hyperfine
from . import fwm_spatial_atom_fast as fast
from .fwm_spatial_atom import _entry_state
from .fwm_spatial_contracts import DEFAULT_EMISSION
from .fwm_spatial_history import _RABI_PER_FIELD, path_response
from .fwm_spatial_local import FieldSolution, _Material, _pump_discretization
from .fwm_spatial_modal_operator import _orbit_samples, build_operator, modal_nodes
from .fwm_spatial_noise import ChordAtom, WeakPlanes, detector_receiver, photon_coupling
from .fwm_spatial_pump import _weak_half
from .quantum.contracts import readonly_array

STATEMENT = "weak seed"
COMMUTATOR_TOLERANCE = 1e-6


@dataclass(frozen=True)
class NoiseSpectrum:
    """``S`` and its parts against ``analysis_rad_s``, in units of ``I0``.

    ``ratio = vacuum+atomic+seed+loss+added``: the vacuum of both arms at the cell
    entrance, the Langevin force of the atoms, classical amplitude noise of the
    seed, the vacuum of the detection loss and ``eps``.

    ``sampling_error`` is one standard error of the sum over chords at fixed gain
    solution, see :func:`noise_spectrum`. ``commutator_error`` (frequency, +W and
    -W) is the violation of ``[X, X^dagger] = u^dagger J u`` relative to
    ``|u|^2`` and ``commutator_sampling_error`` its standard error, zero when all
    chords are summed. ``gain`` is (probe, conjugate) power per seed power.

    ``status`` is that of the gain solution, or UNRESOLVED when the commutator
    does not close. ``statement`` names the approximation of every value.
    """

    analysis_rad_s: np.ndarray
    ratio: np.ndarray
    sampling_error: np.ndarray
    vacuum: np.ndarray
    atomic: np.ndarray
    seed: np.ndarray
    loss: np.ndarray
    added: np.ndarray
    commutator_error: np.ndarray
    commutator_sampling_error: np.ndarray
    gain: tuple
    status: str
    chords: int
    chords_used: int
    statement: str = STATEMENT

    @property
    def resolved(self):
        return self.status == "RESOLVED"


@lru_cache(maxsize=4)
def _source_tables(temperature_k, emission_mode=DEFAULT_EMISSION):
    """The gain's commutator source and ``A_b^dagger rho`` as two more drive rows."""
    plans = fast._plans(temperature_k, emission_mode)
    blocks, order = plans[0], plans[2]
    left = ChordAtom.zeeman24(temperature_k, emission_mode=emission_mode).left[
        :, fast._order(blocks.weak)][:, :, order]
    arm, row, column = np.nonzero(left)
    extra = arm+2, row, column, left[arm, row, column]
    table = tuple(np.ascontiguousarray(np.concatenate(pair)) for pair in zip(plans[5], extra))
    return plans, table


def compiled_kernels(setups, path, time_s, pump_stages, receivers):
    """``R`` and ``G`` of one atom for each receiver alone, shape (sideband, receiver).

    The definitions are those of :func:`gabes.fwm_spatial_noise.chord_kernels`,
    diagonal elements only. ``receivers`` has shape (sideband, steps, 3, port,
    receiver). All sidebands share the corrected pump path and each has one
    factorization per step for all its receivers.
    """
    setup, dt = setups[0], np.diff(time_s)
    (blocks, _, order, ps, ws, _, readout, pol), sources = _source_tables(
        setup.temperature_k, setup.emission_mode)
    initial = _entry_state(blocks, setup.entry_f3_fraction)[order]
    detuning = setup.detuning_rad_s-setup.wavevectors_rad_m[0]@path.velocity_m_s
    pump = np.require(pump_stages[None]*_RABI_PER_FIELD, complex, ["C", "W"])
    steps, count = len(dt), receivers.shape[-1]
    states, pump_error = np.empty((1, steps, 3*len(initial))), np.zeros(1)
    none = np.empty((0, 0), bool)
    out = np.empty((2, len(setups), count), complex)
    for i, (one, f) in enumerate(zip(setups, receivers)):
        weak = np.zeros((1, steps, 3, 4, 2*count), complex)
        weak[0, :, :, :2, :count] = f
        weak[0, :, :, 2:, count:] = f
        response = np.zeros((1, steps, 3, 2, 2*count), complex)
        error = np.zeros(1)
        fast._march(initial, ps, ws, sources, readout, pol, dt[None], np.array([detuning]),
                    np.array([one.beat_rad_s]), pump, weak, np.empty((1, steps+1, len(initial))),
                    np.zeros_like(pump), response, error, states, pump_error, i > 0, none, none,
                    0, steps)
        y = response[0].reshape(steps, 3, 2, 2, count)
        out[:, i] = np.einsum("n,q,nqpc,nqpoc->oc", dt, fast.RADAU_WEIGHTS, f.conj(), y)
    out[0] *= 2j                                  # the gain drives with -i/2 times the commutator
    if not np.isfinite(out).all():
        raise ArithmeticError("nonfinite chord kernels")
    return out


def _chord_receivers(setups, basis, mus, segment):
    """``g s mu`` with the grating phase along all copies, (sideband, steps, 3, port, copy)."""
    _, t, ids, coords, _, _, copies = segment
    points, samples, layers = _orbit_samples(basis, coords, modal_nodes(coords, "radau5")[0], ids[0], copies)
    points, samples, layers = points[1:], samples[1:], layers[1:]
    out = np.empty((len(setups), len(t)-1, 3, 2, copies), complex)
    for i, (setup, mu) in enumerate(zip(setups, mus)):
        scale = photon_coupling(2*np.pi/setup.wavelengths_m[1:])*[1., -1.]
        f = np.einsum("nkam,nma->nak", samples, mu.reshape(len(basis.z_m)-1, basis.count, 2)[layers], optimize=True)
        f *= (setup.grating_phases(points)*scale).swapaxes(1, 2)
        out[i] = f.reshape(-1, 3, 2, copies)
    return out


def _chord_noise(kernels, setups, basis, mus, pump_stages, segment):
    """``<X X^dagger>`` and ``<X^dagger X>`` of all copies of one chord, shape (2, sideband).

    ``segment`` weights are area and residence in one slab over its thickness.
    """
    path, t, _, _, weights, _, copies = segment
    with core.blas_single_thread():
        f = _chord_receivers(setups, basis, mus, segment)
        response, greater = kernels(setups, path, t, pump_stages, f)
    dz = basis.z_m[1]-basis.z_m[0]
    rate = hyperfine.number_density(setups[0].temperature_k)*dz*weights[0]/(t[1]-t[0])/copies
    g = 2*rate*np.sum(greater, axis=1).real
    return np.stack((g, g-2*rate*np.sum(response, axis=1).real))


def _draw(basis, setups, mus, segments, samples, seed):
    """Chords with replacement: half by the detector's view of them, half evenly.

    The gain ensemble already favours the resonant velocities, which the view of
    the detector alone would miss.
    """
    size = np.empty(len(segments))
    for i, segment in enumerate(segments):
        f = _chord_receivers(setups, basis, mus, segment)
        size[i] = np.einsum("n,q,snqpk->", segment[4], fast.RADAU_WEIGHTS, abs(f)**2)*segment[0].duration_s
    p = .5*size/size.sum()+.5/len(size)
    index, times = np.unique(np.random.default_rng(seed).choice(len(p), samples, p=p), return_counts=True)
    return index, times, p[index]


def _estimate(values, times, controls=None, totals=None):
    """Mean of repeated draws and its standard error, with known control totals.

    ``values`` (draws) are contributions over their probability and ``times`` how
    often each was drawn. A linear fit on ``controls`` (draws, k), whose exact sums
    are ``totals``, removes the scatter that the gain operator already knows. The
    residuals are corrected for their leverage, since single chords can dominate
    the fit.
    """
    n = times.sum()
    design = np.ones((len(values), 1))
    if controls is not None and n > 10*(controls.shape[1]+1):
        design = np.column_stack((design, controls-totals))
    size = np.linalg.norm(design, axis=0)
    design = design/np.where(size > 0, size, 1.)
    inverse = np.linalg.pinv((design*times[:, None]).T@design, rcond=1e-12, hermitian=True)
    fit = inverse@(design.T@(times*values))
    leverage = np.einsum("ij,jk,ik->i", design, inverse, design)
    residual = (values-design@fit)/np.maximum(1.-leverage, 1e-3)
    spread = inverse@((design*(times*residual**2)[:, None]).T@design)@inverse
    return fit[0]/size[0], np.sqrt(max(spread[0, 0], 0.))/size[0]


def _amplitudes(value, count):
    a = np.broadcast_to(np.asarray(value, float), count)
    if not np.isfinite(a).all() or np.any(a < 0):
        raise ValueError("finite nonnegative noise required at every frequency")
    return a


def _gain_inputs(run, controls):
    """Both receivers must use the gain solution's mesh and material discretization."""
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
    return solution, controls


def _modal_drive_pair(matrix, setup, dz):
    """Apply i R A C and its adjoint -i C A^dagger R in photon-flux coordinates.

    The diagonal factors are real. Only the row factor carries the conjugate
    arm sign and the slab length. Form the adjoint once per modal operator.
    """
    k = 2*np.pi/setup.wavelengths_m[1:]
    row = np.tile(.5*dz*np.sqrt(k)*[1., -1.], len(matrix)//2)
    column = np.tile(np.sqrt(k), len(matrix)//2)
    adjoint = matrix.conj().T

    def drive(x):
        return 1j*row*(matrix@(column*x))

    def drive_adjoint(x):
        return -1j*column*(adjoint@(row*x))

    return drive, drive_adjoint


def _detector_response(grid, w, efficiency, arm_response):
    """Efficiencies per pixel and complex arm responses per RF sample."""
    eta = np.broadcast_to(np.asarray(efficiency, float), grid.shape+(2,))
    if not np.isfinite(eta).all() or eta.min() < 0 or eta.max() > 1:
        raise ValueError("efficiencies must lie between 0 and 1")
    h = np.ones((len(w), 2)) if arm_response is None else np.asarray(arm_response, complex)
    if h.shape != (len(w), 2) or not np.isfinite(h).all():
        raise ValueError("arm_response (frequency, 2) required")
    return eta, h


def _pixel_current(bright, balance, eta, h):
    """Balanced optical weights before loss and the signal shot reference.

    Sum eta times the squared field per pixel, in the caller's flux units.
    The weak and finite-seed receivers apply their own sideband conjugations.
    """
    current = bright*[1., -float(balance)]
    shot = np.array([np.sum(eta*abs(current*r)**2) for r in h])
    if np.any(shot <= 0):
        raise ValueError("no detected signal light; shot-noise units are undefined")
    return current, shot


def noise_spectrum(solution, analysis_rad_s, controls=None, *, efficiency=1., balance=1.,
                   arm_response=None, added=0., seed_excess=0., samples=None, sample_seed=0,
                   status=None, kernels=None, tolerance=1e-11):
    """``S(W)`` of ``i_probe - g i_conjugate`` for a ``Run`` or a ``FieldSolution``.

    ``controls`` are those of the solution and are only needed when it does not
    come from ``run_reference``. The noise uses its pump, chords and weak basis.

    Detection follows :func:`gabes.detection.squeezing_ratio`. ``efficiency``
    broadcasts to (ny, nx, 2) and can hold a collection aperture. ``balance`` is
    ``g``, ``arm_response`` (frequency, 2) the complex response of each arm as in
    ``delayed_arm_response``, ``added`` is ``eps``. ``seed_excess`` is the
    classical amplitude noise of the incident seed above shot noise, in units of
    its own shot noise. Classical phase noise of the seed is not included.

    With ``samples`` the atomic noise is summed over that many random chords,
    drawn with replacement and with known probability. Its standard error comes
    from the scatter of the draws. The commutator of the full ensemble is known
    from the assembled operators and serves as a control variate. Few chords carry
    much of the noise, so with a few hundred draws the standard error is right on
    average but itself uncertain by up to a factor of two. Without
    ``samples`` all chords of the gain are summed. The standard error then treats
    them as independent draws from the thermal gas. It is an upper estimate for
    stratified or low-discrepancy chords. In both cases the gain is held fixed.
    The scatter of the gain itself needs independent ensembles.

    ``status`` can pass the result of ``assess_refinements``; a single run is never
    RESOLVED. ``kernels`` replaces :func:`compiled_kernels`, and is required for a
    solution with a custom atomic response.
    """
    solution, controls = _gain_inputs(solution, controls)
    record = solution._pump_record
    if kernels is None:
        if record.response is not path_response:
            raise ValueError("a custom atomic response needs its own noise kernels")
        kernels = compiled_kernels
    if samples is not None and int(samples) < 2:
        raise ValueError("at least two sampled chords required")
    w = np.atleast_1d(readonly_array(analysis_rad_s, real=True))
    if w.ndim != 1 or not len(w):
        raise ValueError("one axis of analysis frequencies required")
    added, seed_excess = _amplitudes(added, len(w)), _amplitudes(seed_excess, len(w))
    setup, grid, z = solution.setup, solution.grid, solution.pump.z_m
    eta, h = _detector_response(grid, w, efficiency, arm_response)

    # Square root of photon flux per pixel, in units of the seed at the entrance.
    flux = np.sqrt(setup.wavelengths_m[1:]/setup.wavelengths_m[1])*np.sqrt(grid.pixel_area_m2)
    seed, bright = (solution.weak.field[i][..., 0]*flux for i in (0, -1))
    gain = tuple(np.sum(abs(solution.weak.field[-1][..., 0])**2, axis=(0, 1))*grid.pixel_area_m2)
    current, shot = _pixel_current(bright, balance, eta, h)
    offsets = np.stack((w, -w), axis=1).ravel()
    setups = [replace(setup, delta_rad_s=setup.delta_rad_s+x) for x in offsets]
    weak_controls = replace(controls, cache_operator=True)
    groups = record.groups
    pool = (nullcontext() if controls.workers == 1 else
            ProcessPoolExecutor(controls.workers, mp_context=get_context("spawn")))
    mus, inputs, exact, detected = [], [], [], []
    with core.blas_single_thread(), pool as executor:
        def material(one):
            # The two sidebands and their joint noise kernel must use
            # the same cuts and whitening as the carrier.
            m = _Material.from_controls(one, grid, z, groups, controls, record.response,
                                        mesh_setup=setup)
            m.pool, m.workers = executor, controls.workers
            return m

        for i, one in enumerate(setups):
            operator = build_operator(material(one), solution.pump.field, controls=weak_controls)
            basis = operator.basis
            drive, drive_adjoint = _modal_drive_pair(operator.matrix, one, z[1]-z[0])

            modes = np.stack([_plane_profiles(basis, grid, arm) for arm in (1, 2)], axis=-1)
            planes = WeakPlanes(_weak_half(one, grid, z[1]-z[0])[..., 0], len(z)-1,
                                modes=modes, linear_moment=operator.linear_moment)
            u = eta*current*(h[i//2].conj() if i % 2 == 0 else h[i//2])
            mu, entrance, _ = detector_receiver(planes, drive_adjoint, u, tolerance=tolerance)
            mus.append(mu)
            inputs.append(entrance)
            detected.append(np.sum(abs(u)**2, axis=(0, 1)))
            exact.append(-2*np.vdot(mu, drive(mu*np.tile([1., -1.], mu.size//2))).real)

        base = material(setup)
        sampler = basis.for_paths(linear=operator.linear_moment) if hasattr(basis, "for_paths") else basis
        segments = list(base._segments(grouped=True))
        if samples is None:
            index, times = np.arange(len(segments)), np.ones(len(segments), int)
            probability = np.full(len(segments), 1./len(segments))
        else:
            index, times, probability = _draw(sampler, setups, mus, segments, int(samples), sample_seed)
        pump = base._prepare_pump(solution.pump.field)

        def tasks():
            for i in index:
                coords = segments[i][3]
                drives = base._pump_on_path(pump, coords)
                stages = (drives[1] if isinstance(drives, tuple)
                          else base.basis.sample(drives, modal_nodes(coords, "radau5")[0]))
                yield (), (kernels, setups, sampler, mus, stages, segments[i]), {}

        parts = np.array([x for _, x in base._ordered(_chord_noise, tasks())])

    parts = parts/probability[:, None, None]          # (draw, ordering, sideband)
    difference, exact = parts[:, 0]-parts[:, 1], np.array(exact)
    mode = seed.ravel()
    out = {name: np.empty(len(w)) for name in ("ratio", "sampling", "vacuum", "atomic", "seed", "loss")}
    errors, scatter = np.empty((len(w), 2)), np.zeros((len(w), 2))
    for i in range(len(w)):
        pair = slice(2*i, 2*i+2)
        incoming = [np.sum(abs(e)**2, axis=(0, 1)) for e in inputs[pair]]
        for j in range(2):
            closed, sigma = _estimate(difference[:, 2*i+j], times)
            arms = detected[2*i+j]
            errors[i, j] = (incoming[j][0]-incoming[j][1]+closed-arms[0]+arms[1])/arms.sum()
            scatter[i, j] = 0. if samples is None else sigma/arms.sum()
        known = () if samples is None else (difference[:, pair], exact[pair])
        force, sigma = _estimate(parts[:, 0, 2*i]+parts[:, 1, 2*i+1], times, *known)
        # Real amplitude noise of the seed enters both sidebands with one phase.
        overlap = np.vdot(inputs[2*i].ravel(), mode)+np.conj(np.vdot(inputs[2*i+1].ravel(), mode))
        out["vacuum"][i] = (incoming[0][0]+incoming[1][1])/shot[i]
        out["atomic"][i], out["sampling"][i] = force/shot[i], sigma/shot[i]
        out["seed"][i] = seed_excess[i]*abs(overlap)**2/(4*np.vdot(mode, mode).real*shot[i])
        out["loss"][i] = 1-detected[2*i].sum()/shot[i]
    out["ratio"] = out["vacuum"]+out["atomic"]+out["seed"]+out["loss"]+added
    status = solution.status if status is None else status
    if status not in ("UNCONVERGED", "UNRESOLVED") and np.any(
            abs(errors) > COMMUTATOR_TOLERANCE+4*scatter):
        status = "UNRESOLVED"
    return NoiseSpectrum(w, out["ratio"], out["sampling"], out["vacuum"], out["atomic"], out["seed"],
                         out["loss"], added, errors, scatter, gain, status, len(segments), len(index))


def _plane_profiles(basis, grid, arm):
    """The orthonormal weak profiles on the pixels, shape (pixels, modes)."""
    root = np.sqrt(grid.pixel_area_m2)
    if hasattr(basis, "profiles"):
        return basis.profiles*root
    x, y = basis._axes[arm]
    return np.einsum("yj,xj->yxj", y[:, basis._iy], x[:, basis._ix]).reshape(-1, basis.count)*root


def run_noise(setup, resolution, analysis_rad_s, **options):
    """Solve the gain with one explicit discretization, then its noise.

    Returns the ``Run`` and the :class:`NoiseSpectrum`, or None when the gain
    has no weak solution.
    """
    from .fwm_spatial_reference import run_reference
    run = run_reference(setup, resolution)
    if run.solution is None or run.solution.weak is None:
        return run, None
    return run, noise_spectrum(run, analysis_rad_s, **options)
