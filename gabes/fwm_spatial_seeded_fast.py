"""Compiled chords with the seed in the mean state, for whole-cell solutions.

The equations are those of :mod:`gabes.fwm_spatial_seeded`. One chord takes a
forward march of the mean state ``rho`` and a backward march of the detectors.
With ``S`` the matrix of one Radau step (seed included), ``S Y = b`` forward and
``S^T p = z`` backward are solved with the same sparse factors, so for a detector
``O_X`` and any drive ``s`` of the atom

    X = sum_steps sum_stages p.s                                            (1)

holds exactly for the discrete march. ``p`` gives everything at once:

- ``p.[B_b^dagger, rho]``: the response of the detector to the field at each point,
  which is the adjoint of the atomic response that the optical planes need,
- ``p.(O_Y^dagger rho)`` and ``p.(rho O_Y^dagger)``: both orderings of the noise,
- ``p.(dW rho)``: the response to a small change of the pump.

All rotated copies of a chord share the pump and the factors. The seed couples
the harmonics of the beat and differs between copies. It enters by Gauss-Seidel
sweeps over the harmonics with the full residual, with GMRES on top for slow atoms,
until the update is below ``TOLERANCE``. The analysis frequency ``W`` adds ``i W`` to the generator of the
backward march, as in the weak kernels, where it moves the beat. ``R = G-L`` is
then still exact, since both orderings share that generator.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from . import core
from . import fwm_spatial_atom as spatial, fwm_spatial_atom_fast as fast
from .fwm_spatial_contracts import DEFAULT_EMISSION
from .fwm_spatial_noise import SeededAtom
from .kernels import njit

TOLERANCE = 1e-10
MAX_SWEEPS = 200
KRYLOV = 30
_SHIFT = (-1, -1, 1, 1)                                # harmonic of the beat of each port


class _Couplings(NamedTuple):
    """Triplets of the four ports: block, row, block, column, port, B X, X B."""

    out: np.ndarray
    row: np.ndarray
    into: np.ndarray
    col: np.ndarray
    port: np.ndarray
    left: np.ndarray
    right: np.ndarray


class _Pumps(NamedTuple):
    """Triplets of the pump generators (Re, Im) within each block."""

    block: np.ndarray
    row: np.ndarray
    col: np.ndarray
    real: np.ndarray
    imag: np.ndarray


@dataclass(frozen=True)
class SeededPlan:
    """Sparse factors and couplings of the kept harmonics, in elimination order.

    ``parity`` and ``harmonic`` list the blocks. ``mean`` reads the four mean
    dipoles, ``pump_readout`` the pump dipole ``Tr(p rho)``.
    """

    parity: np.ndarray
    harmonic: np.ndarray
    sizes: np.ndarray
    even: object
    odd: object
    couplings: _Couplings
    pumps: _Pumps
    readout: np.ndarray                                # (port, block, coordinate)
    pump_readout: np.ndarray
    entry: np.ndarray

    @classmethod
    def of(cls, atom, pump_readout, *, second_harmonic=False):
        """From a :class:`gabes.fwm_spatial_noise.SeededAtom`; ``pump_readout`` acts on its even part."""
        def clean(m):
            m = np.asarray(m, complex)
            return m*(abs(m) > 1e-13*np.max(abs(m)))
        parts = [np.stack([clean(g) for g in part]) for part in (atom.even, atom.odd)]
        orders = [fast._order(g) for g in parts]
        plans = [fast._plan(g, o) for g, o in zip(parts, orders)]
        blocks = [(0, 0), (1, 1), (1, -1)]+([(0, 2), (0, -2)] if second_harmonic else [])
        where = {key: i for i, key in enumerate(blocks)}
        width = max(map(len, orders))
        coupled, pumps = [], []
        readout = np.zeros((4, len(blocks), width), complex)
        for i, (p, h) in enumerate(blocks):
            o = orders[p]
            x, y = (g[np.ix_(o, o)] for g in parts[p][2:])
            row, col = np.nonzero((x != 0) | (y != 0))
            pumps.append((np.full(len(row), i), row, col, x[row, col], y[row, col]))
            for b in range(4):
                into = where.get((1-p, h+_SHIFT[b]))
                if into is not None:
                    pick = np.ix_(orders[1-p], o)
                    left, right = clean(atom.left[p][b])[pick], clean(atom.right[p][b])[pick]
                    row, col = np.nonzero((left != 0) | (right != 0))
                    same = np.ones(len(row), int)
                    coupled.append((into*same, row, i*same, col, b*same, left[row, col], right[row, col]))
                if p == 1 and h == -_SHIFT[b]:
                    readout[b, i, :len(o)] = atom.readout[b][o]

        def join(rows, kind):
            return kind(*(np.concatenate(c) for c in zip(*rows)))
        return cls(np.array([p for p, _ in blocks]), np.array([h for _, h in blocks], float),
                   np.array([len(orders[p]) for p, _ in blocks]), *plans, join(coupled, _Couplings),
                   join(pumps, _Pumps), readout, np.asarray(pump_readout, complex)[orders[0]],
                   np.asarray(atom.entry, complex)[orders[0]])


@lru_cache(maxsize=4)
def zeeman_plan(temperature_k, entry_f3_fraction=None, second_harmonic=False,
                emission_mode=DEFAULT_EMISSION):
    """The 24-state atom of the gain."""
    model = spatial._blocks(temperature_k, emission_mode).model
    atom, columns = _with_columns(temperature_k, entry_f3_fraction, emission_mode)
    return SeededPlan.of(atom, model.pump_coupling.T.ravel()@columns, second_harmonic=second_harmonic)


def _with_columns(temperature_k, entry_f3_fraction, emission_mode):
    """The atom and the even basis that it was projected on."""
    kept = []

    class Recorded(SeededAtom):
        @classmethod
        def from_basis(cls, generators, ports, entry, even, odd):
            kept.append(even)
            return SeededAtom.from_basis(generators, ports, entry, even, odd)

    return Recorded.zeeman24(temperature_k, entry_f3_fraction=entry_f3_fraction,
                             emission_mode=emission_mode), kept[0]


@njit(cache=True, nogil=True)
def _factor(system, values, a):
    """Sparse LU of one block for one step; the pivots stay in the lower factor."""
    n, high, hi, li, dest = len(system.low_ptr)-1, system.high, system.high_ptr, system.low_ptr, system.updates
    a[:] = 0.
    for j in range(len(system.slots)):
        a[system.slots[j]] = values[j]
    lower = n+len(high)
    offset = 0
    for i in range(n):
        if a[i] == 0. or not np.isfinite(a[i]):
            raise ArithmeticError("invalid Radau pivot")
        reciprocal = 1./a[i]
        for m in range(hi[i], hi[i+1]):
            a[n+m] *= reciprocal
        for k in range(li[i], li[i+1]):
            f = a[lower+k]
            for m in range(hi[i], hi[i+1]):
                a[dest[offset]] -= f*a[n+m]
                offset += 1


@njit(cache=True, nogil=True, fastmath={"contract", "nsz", "arcp"})
def _subtract(re, im, r, c, f):
    x, y = f.real, f.imag
    for j in range(re.shape[1]):
        p, q = re[c, j], im[c, j]
        re[r, j] -= x*p-y*q
        im[r, j] -= x*q+y*p


@njit(cache=True, nogil=True, fastmath={"contract", "nsz", "arcp"})
def _divide(re, im, i, pivot):
    f = 1./pivot
    x, y = f.real, f.imag
    for j in range(re.shape[1]):
        p, q = re[i, j], im[i, j]
        re[i, j] = x*p-y*q
        im[i, j] = x*q+y*p


@njit(cache=True, nogil=True)
def _solve(system, a, re, im, transpose):
    """Overwrite a right-hand side with the solution of ``S x = b`` or ``S^T x = b``."""
    low, high, li, hi = system.low, system.high, system.low_ptr, system.high_ptr
    n = len(li)-1
    lower = n+len(high)
    if transpose:
        for i in range(n):
            for m in range(hi[i], hi[i+1]):
                _subtract(re, im, high[m], i, a[n+m])
        for i in range(n-1, -1, -1):
            for k in range(li[i], li[i+1]):
                _subtract(re, im, i, low[k], a[lower+k])
            _divide(re, im, i, a[i])
        return
    for i in range(n):
        _divide(re, im, i, a[i])
        for k in range(li[i], li[i+1]):
            _subtract(re, im, low[k], i, a[lower+k])
    for i in range(n-1, -1, -1):
        for m in range(hi[i], hi[i+1]):
            _subtract(re, im, i, high[m], a[n+m])


@njit(cache=True, nogil=True)
def _step_values(system, detuning, beat, pump, inv_h, values):
    """Entries of ``A^-1/h - diag(L_1, L_2, L_3)`` of one block; the pump varies over the stages."""
    for j in range(len(system.row)):
        x = pump[system.row[j] % 3]
        values[j] = (inv_h*system.inverse[j]-system.base[j]+detuning*system.doppler[j]
                     - x.real*system.real[j]-x.imag*system.imag[j])
        if system.diagonal[j]:
            values[j] -= 1j*beat


@njit(cache=True, nogil=True, fastmath={"contract", "nsz", "arcp"})
def _add(re, im, r, xre, xim, c, fr, fi):
    for j in range(re.shape[1]):
        p, q = xre[c, j], xim[c, j]
        re[r, j] += fr[j]*p-fi[j]*q
        im[r, j] += fr[j]*q+fi[j]*p


@njit(cache=True, nogil=True)
def _sweep(systems, parity, sizes, factors, values, couplings, seed, bre, bim, xre, xim, work, transpose):
    """One Gauss-Seidel sweep over the harmonics; the squared update and size of all columns."""
    columns = xre.shape[2]
    rre, rim, fr, fi = work
    change, size = np.zeros(columns), np.zeros(columns)
    for i in range(len(sizes)):
        system = systems[parity[i]]
        n = 3*sizes[i]
        re, im = rre[:n], rim[:n]
        re[:], im[:] = bre[i, :n], bim[i, :n]
        for j in range(len(system.row)):
            r, c = system.row[j], system.col[j]
            if transpose:
                r, c = c, r
            _subtract_from(re, im, r, xre[i], xim[i], c, values[i, j])
        for k in range(len(couplings.port)):
            if (couplings.into[k] if transpose else couplings.out[k]) != i:
                continue
            other = couplings.out[k] if transpose else couplings.into[k]
            r, c = couplings.row[k], couplings.col[k]
            if transpose:
                r, c = c, r
            f = couplings.left[k]-couplings.right[k]
            if f == 0.:
                continue
            for stage in range(3):
                for j in range(columns):
                    g = f*seed[stage, couplings.port[k], j]
                    fr[j], fi[j] = g.real, g.imag
                _add(re, im, 3*r+stage, xre[other], xim[other], 3*c+stage, fr, fi)
        _solve(system, factors[i], re, im, transpose)
        for r in range(n):
            for j in range(columns):
                xre[i, r, j] += re[r, j]
                xim[i, r, j] += im[r, j]
                change[j] += re[r, j]**2+im[r, j]**2
                size[j] += xre[i, r, j]**2+xim[i, r, j]**2
    return change, size


@njit(cache=True, nogil=True)
def _relax(systems, parity, sizes, factors, values, couplings, seed, bre, bim, xre, xim, work, transpose):
    """Solve the coupled harmonics of one step for all columns, from the start in ``x``.

    ``seed`` has shape (stage, port, column). Slow atoms take long steps, where the
    sweeps contract slowly or not at all. GMRES on the sweep then takes over.
    Returns the number of sweeps.
    """
    before = np.inf
    count = 0
    while count < MAX_SWEEPS:
        change, size = _sweep(systems, parity, sizes, factors, values, couplings, seed,
                              bre, bim, xre, xim, work, transpose)
        count += 1
        if not np.isfinite(change.sum()):
            raise ArithmeticError("nonfinite seeded step")
        worst = np.max(change/np.maximum(size, 1e-300))
        if worst <= TOLERANCE**2:
            return count
        if count > 2 and worst > .05**2*before:
            count += _krylov(systems, parity, sizes, factors, values, couplings, seed, bre, bim,
                             xre, xim, work, transpose)
            before = np.inf
        else:
            before = worst
    raise ArithmeticError("the seed coupling did not converge within one step")


@njit(cache=True, nogil=True)
def _krylov(systems, parity, sizes, factors, values, couplings, seed, bre, bim, xre, xim, work, transpose):
    """Improve ``x`` by GMRES for ``x = sweep(x)``, all columns in step."""
    columns = xre.shape[2]
    dark = np.zeros_like(bre)
    wre, wim = xre.copy(), xim.copy()
    _sweep(systems, parity, sizes, factors, values, couplings, seed, bre, bim, wre, wim, work, transpose)
    vre, vim = np.empty((KRYLOV+1, *xre.shape)), np.empty((KRYLOV+1, *xre.shape))
    h = np.zeros((columns, KRYLOV+1, KRYLOV), np.complex128)
    norm = _normalized(wre-xre, wim-xim, vre[0], vim[0])
    for k in range(KRYLOV):
        wre[:], wim[:] = vre[k], vim[k]
        _sweep(systems, parity, sizes, factors, values, couplings, seed, dark, dark, wre, wim, work, transpose)
        wre[:], wim[:] = vre[k]-wre, vim[k]-wim
        for _ in range(2):
            for m in range(k+1):
                for c in range(columns):
                    a = b = 0.
                    for i in range(len(sizes)):
                        for r in range(3*sizes[i]):
                            a += vre[m, i, r, c]*wre[i, r, c]+vim[m, i, r, c]*wim[i, r, c]
                            b += vre[m, i, r, c]*wim[i, r, c]-vim[m, i, r, c]*wre[i, r, c]
                    h[c, m, k] += complex(a, b)
                    for i in range(len(sizes)):
                        for r in range(3*sizes[i]):
                            p, q = vre[m, i, r, c], vim[m, i, r, c]
                            wre[i, r, c] -= a*p-b*q
                            wim[i, r, c] -= a*q+b*p
        size = _normalized(wre, wim, vre[k+1], vim[k+1])
        worst = 0.
        y = np.zeros((columns, k+1), np.complex128)
        for c in range(columns):
            h[c, k+1, k] = size[c]
            right = np.zeros(k+2, np.complex128)
            right[0] = norm[c]
            table = h[c, :k+2, :k+1].copy()
            y[c] = np.linalg.lstsq(table, right)[0]
            worst = max(worst, np.linalg.norm(right-table@y[c])/max(norm[c], 1e-300))
        if worst < 1e-8 or k == KRYLOV-1:
            for m in range(k+1):
                for c in range(columns):
                    a, b = y[c, m].real, y[c, m].imag
                    for i in range(len(sizes)):
                        for r in range(3*sizes[i]):
                            p, q = vre[m, i, r, c], vim[m, i, r, c]
                            xre[i, r, c] += a*p-b*q
                            xim[i, r, c] += a*q+b*p
            return k+2
    return KRYLOV


@njit(cache=True, nogil=True)
def _normalized(re, im, outre, outim):
    """Columns of unit length, zero columns kept, and their lengths."""
    norm = np.zeros(re.shape[2])
    for i in range(re.shape[0]):
        for r in range(re.shape[1]):
            for c in range(re.shape[2]):
                norm[c] += re[i, r, c]**2+im[i, r, c]**2
    norm = np.sqrt(norm)
    for c in range(re.shape[2]):
        f = 1./norm[c] if norm[c] > 1e-300 else 0.
        outre[:, :, c], outim[:, :, c] = f*re[:, :, c], f*im[:, :, c]
    return norm


@njit(cache=True, nogil=True, fastmath={"contract", "nsz", "arcp"})
def _subtract_from(re, im, r, xre, xim, c, f):
    x, y = f.real, f.imag
    for j in range(re.shape[1]):
        p, q = xre[c, j], xim[c, j]
        re[r, j] -= x*p-y*q
        im[r, j] -= x*q+y*p


@njit(cache=True, nogil=True)
def _buffers(systems, blocks):
    size = max(systems[0].size, systems[1].size)
    entries = max(len(systems[0].row), len(systems[1].row))
    return np.empty((blocks, size), np.complex128), np.empty((blocks, entries), np.complex128)


@njit(cache=True, nogil=True)
def _forward(systems, parity, harmonic, sizes, couplings, readout, pump_readout, entry, dt, detuning, beat,
             pump, seed, states, dipoles, pump_dipoles):
    """Mean state of all copies."""
    steps, _, _, copies = seed.shape
    blocks, width = len(sizes), 3*np.max(sizes)
    xre, xim, bre, bim = [np.zeros((blocks, width, copies)) for _ in range(4)]
    work = np.empty((width, copies)), np.empty((width, copies)), np.empty(copies), np.empty(copies)
    factors, values = _buffers(systems, blocks)
    y = np.zeros((blocks, width//3, copies), np.complex128)
    for i in range(sizes[0]):
        y[0, i] = entry[i]
    sweeps = 0
    for k in range(steps):
        inv_h = 1./dt[k]
        for i in range(blocks):
            system = systems[parity[i]]
            _step_values(system, detuning, harmonic[i]*beat, pump[k], inv_h, values[i])
            _factor(system, values[i], factors[i])
            for r in range(sizes[i]):
                for stage in range(3):
                    f = inv_h*fast._RHS[stage]
                    for j in range(copies):
                        z = y[i, r, j]
                        bre[i, 3*r+stage, j], bim[i, 3*r+stage, j] = f*z.real, f*z.imag
                        if k == 0:
                            xre[i, 3*r+stage, j], xim[i, 3*r+stage, j] = z.real, z.imag
        sweeps += _relax(systems, parity, sizes, factors, values, couplings, seed[k],
                         bre, bim, xre, xim, work, False)
        for i in range(blocks):
            for r in range(sizes[i]):
                for j in range(copies):
                    for stage in range(3):
                        z = complex(xre[i, 3*r+stage, j], xim[i, 3*r+stage, j])
                        states[k, i, r, stage, j] = z
                        for port in range(4):
                            dipoles[k, stage, port, j] += readout[port, i, r]*z
                        if i == 0:
                            pump_dipoles[k, stage, j] += pump_readout[r]*z
                    y[i, r, j] = z
    return sweeps


@njit(cache=True, nogil=True)
def _backward(systems, parity, harmonic, sizes, couplings, pumps, readout, dt, detuning, beat, shift, pump,
              seed, states, detectors, commuted, ordered, pumped):
    """Detectors (step, stage, port, copy, receiver) backwards; fills the drives of Eq. (1)."""
    steps, _, _, copies, count = detectors.shape
    columns = copies*count
    blocks, width = len(sizes), 3*np.max(sizes)
    xre, xim, bre, bim = [np.zeros((blocks, width, columns)) for _ in range(4)]
    work = np.empty((width, columns)), np.empty((width, columns)), np.empty(columns), np.empty(columns)
    y = np.zeros((blocks, width//3, columns), np.complex128)
    v = np.empty((3, 4, columns), np.complex128)
    factors, values = _buffers(systems, blocks)
    sweeps = 0
    for k in range(steps-1, -1, -1):
        h = dt[k]
        for stage in range(3):
            for port in range(4):
                for j in range(columns):
                    v[stage, port, j] = seed[k, stage, port, j//count]
        for i in range(blocks):
            system = systems[parity[i]]
            _step_values(system, detuning, harmonic[i]*beat+shift, pump[k], 1./h, values[i])
            _factor(system, values[i], factors[i])
            for r in range(sizes[i]):
                for stage in range(3):
                    for j in range(columns):
                        z = y[i, r, j] if stage == 2 else 0j
                        for port in range(4):
                            z += (h*fast.RADAU_WEIGHTS[stage]*readout[port, i, r]
                                  * detectors[k, stage, port, j//count, j % count])
                        bre[i, 3*r+stage, j], bim[i, 3*r+stage, j] = z.real, z.imag
        sweeps += _relax(systems, parity, sizes, factors, values, couplings, v,
                         bre, bim, xre, xim, work, True)
        for i in range(blocks):
            for r in range(sizes[i]):
                for j in range(columns):
                    y[i, r, j] = 0.
                    for stage in range(3):
                        y[i, r, j] += fast._RHS[stage]/h*complex(xre[i, 3*r+stage, j], xim[i, 3*r+stage, j])
        for m in range(len(couplings.port)):
            i, o, port = couplings.into[m], couplings.out[m], couplings.port[m]
            r, c = couplings.row[m], couplings.col[m]
            for stage in range(3):
                for j in range(columns):
                    p = complex(xre[o, 3*r+stage, j], xim[o, 3*r+stage, j])*states[k, i, c, stage, j//count]
                    commuted[k, stage, port, j//count, j % count] += p*(couplings.left[m]-couplings.right[m])
                    ordered[k, stage, port, j//count, j % count] += p*couplings.left[m]
        for m in range(len(pumps.block)):
            i, r, c = pumps.block[m], pumps.row[m], pumps.col[m]
            for stage in range(3):
                for j in range(columns):
                    p = complex(xre[i, 3*r+stage, j], xim[i, 3*r+stage, j])*states[k, i, c, stage, j//count]
                    pumped[k, stage, 0, j//count, j % count] += p*pumps.real[m]
                    pumped[k, stage, 1, j//count, j % count] += p*pumps.imag[m]
    return sweeps


@dataclass(frozen=True)
class SeededChord:
    """Mean dipoles and detector responses at the stages of one chord.

    ``dipoles`` (step, 3, port, copy) are ``<B_b>`` and ``pump_dipoles`` (step, 3,
    copy) ``<p>``. The others have shape (step, 3, port, copy, receiver) and
    hold ``p.[B_b, rho]``, ``p.(B_b rho)`` and, with (Re, Im) in place of the
    port, ``p.[pump generator] rho``. They contain the step length already.
    """

    dipoles: np.ndarray
    pump_dipoles: np.ndarray
    commuted: np.ndarray | None
    ordered: np.ndarray | None
    pumped: np.ndarray | None
    sweeps: float


def seeded_chord(plan, detuning_rad_s, beat_rad_s, time_s, pump_rabi_rad_s, seed, detectors=None,
                 analysis_rad_s=0.):
    """March all copies of one chord.

    ``pump`` (step, 3), ``seed`` (step, 3, 4, copy) and ``detectors`` (step, 3, 4,
    copy, receiver) are those of :func:`gabes.fwm_spatial_seeded.seeded_kernels`,
    without the factor ``exp(i W t)``: ``analysis_rad_s`` holds ``W``, one value or
    one per receiver. Receivers of the same ``W`` share the factors.
    """
    dt = np.ascontiguousarray(np.diff(np.asarray(time_s, float)))
    pump, v = (np.ascontiguousarray(np.asarray(a, complex)) for a in (pump_rabi_rad_s, seed))
    steps = len(dt)
    if pump.shape != (steps, 3) or v.shape[:3] != (steps, 3, 4) or v.ndim != 4:
        raise ValueError("pump (steps,3) and seed (steps,3,4,copy) required")
    systems, sizes, blocks, copies = (plan.even, plan.odd), plan.sizes, len(plan.sizes), v.shape[-1]
    states = np.zeros((steps, blocks, sizes.max(), 3, copies), complex)
    dipoles, pumped = np.zeros((steps, 3, 4, copies), complex), np.zeros((steps, 3, copies), complex)
    with core.blas_single_thread():
        sweeps = _forward(systems, plan.parity, plan.harmonic, sizes, plan.couplings, plan.readout,
                          plan.pump_readout, plan.entry, dt, float(detuning_rad_s), float(beat_rad_s),
                          pump, v, states, dipoles, pumped)
        out = None, None, None
        if detectors is not None:
            o = np.ascontiguousarray(np.asarray(detectors, complex))
            if o.shape[:4] != (steps, 3, 4, copies) or o.ndim != 5:
                raise ValueError("detectors (steps,3,4,copy,receiver) required")
            w = np.broadcast_to(np.asarray(analysis_rad_s, float), o.shape[-1:])
            groups = [np.flatnonzero(w == x) for x in np.unique(w)]
            out = tuple(np.zeros((steps, 3, n, *o.shape[3:]), complex) for n in (4, 4, 2))
            for group in groups:
                part = tuple(np.zeros((*a.shape[:-1], len(group)), complex) for a in out)
                sweeps += _backward(systems, plan.parity, plan.harmonic, sizes, plan.couplings, plan.pumps,
                                    plan.readout, dt, float(detuning_rad_s), float(beat_rad_s), w[group[0]], pump,
                                    v, states, np.ascontiguousarray(o[..., group]), *part)/len(groups)
                for a, b in zip(out, part):
                    a[..., group] = b
    if not np.isfinite(dipoles).all() or any(a is not None and not np.isfinite(a).all() for a in out):
        raise ArithmeticError("nonfinite seeded chord")
    return SeededChord(dipoles, pumped, *out, sweeps/(steps*(1 if detectors is None else 2)))
