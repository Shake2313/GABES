"""Opt-in, batched order-five Radau IIA integration of the finite-age atom.

Each step shares one weak factorization across all incident columns.
The physical operators, axial sectors, entry state and Nambu ordering are
those of fwm_spatial_atom. This solver requires Numba. It neither invokes
the reference time stepper nor selects a different model on a bad solve.
"""

from dataclasses import dataclass
from functools import lru_cache
from operator import index
from typing import NamedTuple

import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu

from . import core, fwm_spatial_atom as reference, fwm_zeeman_response as zeeman
from .fwm_spatial_contracts import DEFAULT_EMISSION, LIMITS, _scalar
from .kernels import NUMBA_AVAILABLE, njit
from .quantum.contracts import readonly_array


_s = np.sqrt(6.)
RADAU_NODES = readonly_array([(4.-_s)/10., (4.+_s)/10., 1.], real=True)
_A = np.array([[(88.-7*_s)/360, (296.-169*_s)/1800, (-2.+3*_s)/225],
               [(296.+169*_s)/1800, (88.+7*_s)/360, (-2.-3*_s)/225],
               [(16.-_s)/36, (16.+_s)/36, 1./9.]])
RADAU_WEIGHTS = readonly_array(_A[-1], real=True)
_INVERSE = np.linalg.inv(_A)
_RHS = _INVERSE.sum(axis=1)


@dataclass(frozen=True, eq=False)
class PumpPath:
    """Corrected pump stages in internal LU order, for reuse in this process.

    Array payload for N intervals is 1128*N + 24 bytes (44 real coordinates
    per stage plus the times and complex pump samples). The beat and all
    weak drives are independent of this path.
    """

    temperature_k: float
    detuning_eff_rad_s: float
    entry_f3_fraction: float | None
    time_s: np.ndarray
    pump_rabi_rad_s: np.ndarray
    stage_rabi_rad_s: np.ndarray
    states: np.ndarray
    residual_squared: float
    wing_threshold_rad_s: float | None
    emission_mode: str = DEFAULT_EMISSION

    @property
    def nbytes(self):
        return sum(a.nbytes for a in (self.time_s, self.pump_rabi_rad_s,
                                      self.stage_rabi_rad_s, self.states))


@dataclass(frozen=True)
class RadauHistory(reference.AtomHistory):
    """Same endpoint fields as AtomHistory and three collocation samples per step."""

    stage_pump_polarization: np.ndarray
    stage_weak_polarization: np.ndarray | None
    pump_path: PumpPath | None = None


def stage_times(time_s):
    """Radau abscissas in seconds, shape (..., intervals, 3)."""
    t = readonly_array(time_s, real=True)
    if (t.ndim not in (1, 2) or t.shape[-1] < 2 or np.any(t[..., 0] != 0.)
            or np.any(np.diff(t, axis=-1) <= 0.)):
        raise ValueError("time must increase strictly from zero")
    a = t[..., :-1, None] + np.diff(t, axis=-1)[..., None]*RADAU_NODES
    a[..., -1] = t[..., 1:]
    return a


class _System(NamedTuple):
    low: np.ndarray
    high: np.ndarray
    low_ptr: np.ndarray
    high_ptr: np.ndarray
    slots: np.ndarray
    updates: np.ndarray
    size: int
    row: np.ndarray
    col: np.ndarray
    inverse: np.ndarray
    base: np.ndarray
    doppler: np.ndarray
    real: np.ndarray
    imag: np.ndarray
    diagonal: np.ndarray
    free: np.ndarray
    free_turning: np.ndarray


def _order(operators):
    """Optical blocks first, minimum-degree order on the exact Schur pattern."""
    support = np.sum(np.abs(operators), axis=0) > 0
    is_optical = np.any(operators[1] != 0., axis=1)
    opt, rest = np.flatnonzero(is_optical), np.flatnonzero(~is_optical)
    oo = support[np.ix_(opt, opt)]
    # Independent complex optical coordinates in the weak sector, and
    # real/imaginary pairs in the pump. Within each block the inverse is full.
    if not np.array_equal(oo @ oo, oo) or not np.all(oo.diagonal()):
        raise ValueError("unexpected optical block structure")
    rr = support[np.ix_(rest, rest)]
    rr |= support[np.ix_(rest, opt)] @ oo @ support[np.ix_(opt, rest)]
    order = splu(csc_matrix(rr + np.eye(len(rr))*1e4),
                 permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.).perm_c
    return np.r_[opt, rest[np.argsort(order)]]


def _free_pattern(operators, order, row, col):
    """Locate free rotations and spontaneous feeding in the LU input array."""
    support = np.any(np.asarray(operators[:2]) != 0., axis=0)[np.ix_(order, order)]
    np.fill_diagonal(support, False)
    rotation = support & support.T
    feed = support & ~rotation
    rotating = rotation.any(axis=1)
    # Independent real pairs rotate. Each feeding edge ends in a ground
    # coordinate, with no chain products. An edge that touches a rotating
    # pair (excited hyperfine coherence feeding the ground) is kept apart.
    if np.any(rotation.sum(axis=1) > 1) or np.any(feed @ feed):
        raise ValueError("unexpected field-free coupling pattern")
    for op in operators[:2]:
        g = op[np.ix_(order, order)]
        i, j = np.nonzero(rotation)
        if (not np.array_equal(g[i, i], g[j, j])
                or not np.array_equal(g[i, j], -g[j, i])):
            raise ValueError("unexpected field-free rotation")
    slots = np.full(support.shape, -1, dtype=int)
    first = np.flatnonzero((row % 3 == 0) & (col % 3 == 0))
    slots[row[first]//3, col[first]//3] = first
    pattern, turning = [], []
    for i in range(len(order)):
        partners = np.flatnonzero(rotation[i])
        partner = partners[0] if len(partners) else i
        pattern.append((i, partner, slots[i, i], slots[i, partner], -1))
        for j in np.flatnonzero(feed[i]):
            if rotating[i] or rotating[j]:
                source = np.flatnonzero(rotation[j])
                source = source[0] if len(source) else j
                turning.append((i, partner, j, source, slots[i, i], slots[i, partner],
                                slots[i, j], slots[j, j], slots[j, source]))
            else:
                pattern.append((i, j, slots[i, i], slots[i, j], slots[j, j]))
    if turning and np.iscomplexobj(operators[0]):
        raise ValueError("unexpected field-free rotation")
    return (np.array(pattern, dtype=np.int64),
            np.array(turning, dtype=np.int64).reshape(-1, 9))


def _plan(operators, order):
    """Symbolic sparse LU of A_inv/h tensor I minus diag(L1,L2,L3).

    The three stages for each coordinate are contiguous. Eliminating the
    optical unknowns first is an exact Schur complement on the coupled
    stages (3x3 and 6x6 pivots), with no adiabatic approximation.
    """
    n = len(order)
    support = np.sum(np.abs(operators), axis=0)[np.ix_(order, order)] > 0
    pat = np.kron(support, np.eye(3, dtype=bool)) | np.kron(np.eye(n, dtype=bool), np.ones((3, 3), bool))
    row, col = np.nonzero(pat)
    diagonal = (row % 3 == col % 3)
    base, doppler, real, imag = [m[order[row//3], order[col//3]] * diagonal for m in operators]
    inv = _INVERSE[row % 3, col % 3] * (row//3 == col//3)
    low, high, li, hi = [], [], [0], [0]
    for j in range(3*n):
        rows = np.flatnonzero(pat[j+1:, j]) + j+1
        cols = np.flatnonzero(pat[j, j+1:]) + j+1
        pat[np.ix_(rows, cols)] = True
        low.extend(rows)
        high.extend(cols)
        li.append(len(low))
        hi.append(len(high))
    # Packed numeric factors: diagonal, strict upper rows, strict lower
    # columns. Precompute all scatter destinations once, in elimination order.
    dim = 3*n
    slots = np.full((dim, dim), -1, np.int32)
    np.fill_diagonal(slots, np.arange(dim))
    for i in range(dim):
        slots[i, high[hi[i]:hi[i+1]]] = dim + np.arange(hi[i], hi[i+1])
        slots[low[li[i]:li[i+1]], i] = dim + len(high) + np.arange(li[i], li[i+1])
    updates = np.concatenate([slots[np.ix_(low[li[i]:li[i+1]], high[hi[i]:hi[i+1]])].ravel()
                              for i in range(dim)])
    assert np.all(updates >= 0) and np.all(slots[row, col] >= 0)
    indices = tuple(np.array(x, dtype=np.int64) for x in (low, high, li, hi))
    return _System(*indices, slots[row, col], updates, dim+len(low)+len(high),
                   row, col, inv, base, doppler, real, imag, row == col,
                   *_free_pattern(operators, order, row, col))


@lru_cache(maxsize=4)
def _plans(temperature, emission_mode=DEFAULT_EMISSION):
    b = reference._blocks(temperature, emission_mode)
    p, w = _order(b.pump), _order(b.weak)
    src = b.sources[:, w, :][:, :, p]
    i, j, k = np.nonzero(src)
    sources = (i, j, k, np.ascontiguousarray(src[i, j, k]))
    readout = np.ascontiguousarray(b.readout[:, w])
    pol = b.model.pump_coupling.T.ravel()[b.model.sectors[0]] @ b.basis[:, p]
    # Project directly into the nonzero magnetic blocks.
    sector = b.model.sectors[0]
    maps = zeeman._model_pump_cache(b.model)
    rows, cols = np.nonzero(b.basis)
    projection = (sector[rows], np.argsort(p)[cols], b.basis[rows, cols],
                  sector[maps["diag_in_0"]], sector, sector[maps["conj_perm_0"]])
    return (b, projection, p, _plan(b.pump, p),
            _plan(b.weak, w), sources, readout, pol)


@njit(cache=True, inline="always")
def _subtract_row(rhs, r, c, f, nr):
    """Separate real and imaginary planes so a vector spans adjacent inputs."""
    if np.iscomplexobj(f):
        for j in range(nr):
            x, y = rhs[c, j], rhs[c, nr+j]
            rhs[r, j] -= f.real*x - f.imag*y
            rhs[r, nr+j] -= f.real*y + f.imag*x
    else:
        rhs[r, 0] -= f.real*rhs[c, 0]


@njit(cache=True, nogil=True)
def _solve(system, base, a, rhs, scratch, pump, inv_h):
    """Sparse numerical factorization, exact fixed fill, checked backward error."""
    low, high, li, hi = system.low, system.high, system.low_ptr, system.high_ptr
    rows = system.row
    n, width = rhs.shape
    values, saved, scale, residue = scratch
    nr = len(scale)
    a[:] = 0.
    lower = n + len(high)
    dest = system.updates
    offset = 0
    for j in range(len(rows)):
        x = pump[rows[j] % 3]
        v = inv_h*system.inverse[j] - base[j] - x.real*system.real[j] - x.imag*system.imag[j]
        a[system.slots[j]] = v
        values[j] = v
    for i in range(n):
        for j in range(width):
            saved[i, j] = rhs[i, j]

    for i in range(n):
        pivot = a[i]
        if pivot == 0. or not np.isfinite(pivot):
            raise ArithmeticError("invalid Radau pivot")
        reciprocal = 1./pivot
        for m in range(hi[i], hi[i+1]):
            a[n+m] *= reciprocal
        if np.iscomplexobj(a):
            for j in range(nr):
                x, y = rhs[i, j], rhs[i, nr+j]
                rhs[i, j] = x*reciprocal.real - y*reciprocal.imag
                rhs[i, nr+j] = x*reciprocal.imag + y*reciprocal.real
        else:
            rhs[i, 0] *= reciprocal.real
        for k in range(li[i], li[i+1]):
            r = low[k]
            f = a[lower+k]
            for m in range(hi[i], hi[i+1]):
                a[dest[offset]] -= f*a[n+m]
                offset += 1
            _subtract_row(rhs, r, i, f, nr)
    for i in range(n-1, -1, -1):
        for m in range(hi[i], hi[i+1]):
            c = high[m]
            f = a[n+m]
            _subtract_row(rhs, i, c, f, nr)

    return _residual(system, rhs, saved, values, scale, residue)


@njit(cache=True, nogil=True)
def _residual(system, rhs, saved, values, scale, residue):
    """Overwrite the saved right-hand side with b - A*x and check its norm."""
    n, nr = rhs.shape[0], len(scale)
    rows, cols = system.row, system.col
    # Normwise residual per input column using the original, unscaled equations.
    # Work across contiguous RHS columns, retaining each column's sum order.
    scale[:] = 0.
    residue[:] = 0.
    for k in range(len(rows)):
        f, r, c = values[k], rows[k], cols[k]
        if np.iscomplexobj(values):
            for j in range(nr):
                x, y = rhs[c, j], rhs[c, nr+j]
                re, im = f.real*x - f.imag*y, f.real*y + f.imag*x
                saved[r, j] -= re
                saved[r, nr+j] -= im
                scale[j] += re*re + im*im
        else:
            v = f.real*rhs[c, 0]
            saved[r, 0] -= v
            scale[0] += v*v
    for i in range(n):
        for j in range(nr):
            x = saved[i, j]
            y = saved[i, nr+j] if np.iscomplexobj(values) else 0.
            residue[j] += x*x + y*y
    worst = 0.
    for j in range(nr):
        if not np.isfinite(residue[j]+scale[j]):
            raise ArithmeticError("nonfinite Radau solve")
        worst = max(worst, residue[j]/max(scale[j], 1.e-300))
    if worst > 1.e-20:
        raise ArithmeticError("Radau solve failed residual check")
    return worst


@njit(cache=True, nogil=True)
def _refine_pump(system, a, rhs, scratch, original):
    """One residual correction with the existing pump LU, then recheck."""
    values, delta, scale, residue = scratch
    n = rhs.shape[0]
    # The first solve left b - A*x in delta. Reuse the pivots of the
    # lower factor and the unit diagonal of the upper factor.
    for i in range(n):
        delta[i, 0] /= a[i]
        for k in range(system.low_ptr[i], system.low_ptr[i+1]):
            r = system.low[k]
            delta[r, 0] -= a[n+len(system.high)+k]*delta[i, 0]
    for i in range(n-1, -1, -1):
        for k in range(system.high_ptr[i], system.high_ptr[i+1]):
            c = system.high[k]
            delta[i, 0] -= a[n+k]*delta[c, 0]
        rhs[i, 0] += delta[i, 0]
    return _residual(system, rhs, original, values, scale, residue)


@njit(cache=True, nogil=True)
def _free_step(pattern, turning, base, h, previous, out, ncol):
    """Apply exp(c*h*L0) at all three nodes without forming dense matrices."""
    for stage in range(3):
        t = h*RADAU_NODES[stage]
        for i, j, di, off, dj in pattern:
            row = 3*i+stage
            factor = np.exp(t*base[di])
            if dj < 0:
                if i != j:  # Real and imaginary parts of a pump coherence.
                    angle = t*base[off].real
                    out[row, 0] = factor.real*(np.cos(angle)*previous[i, 0]
                                                + np.sin(angle)*previous[j, 0])
                elif ncol:
                    for k in range(ncol):
                        z = factor*complex(previous[i, k], previous[i, ncol+k])
                        out[row, k], out[row, ncol+k] = z.real, z.imag
                else:
                    out[row, 0] = factor.real*previous[i, 0]
            else:
                # Integral of excited-state decay feeding the ground block.
                gap = base[dj] - base[di]
                gain = factor*base[off]*(np.expm1(t*gap)/gap if gap != 0. else t)
                if ncol:
                    for k in range(ncol):
                        z = gain*complex(previous[j, k], previous[j, ncol+k])
                        out[row, k] += z.real
                        out[row, ncol+k] += z.imag
                else:
                    out[row, 0] += gain.real*previous[j, 0]
        # Only real pump coordinates come in rotating pairs. For the target
        # pair Z = (row) - i*(partner row) turns at exp(mu*t) and the source is
        # Re[c*exp(nu*t)]. Integrate each exponential of the source exactly.
        for i, pi, j, pj, di, wi, off, dj, wj in turning:
            mu = complex(base[di].real, base[wi].real if pi != i else 0.)
            nu = complex(base[dj].real, base[wj].real if pj != j else 0.)
            c = complex(previous[j, 0], -previous[pj, 0] if pj != j else 0.)
            z = 0j
            for amplitude, rate in ((c, nu), (c.conjugate(), nu.conjugate())):
                gap = rate - mu
                z += .5*base[off].real*amplitude*np.exp(t*mu)*(np.expm1(t*gap)/gap if gap != 0. else t)
            out[3*i+stage, 0] += z.real
            if pi != i:
                out[3*pi+stage, 0] -= z.imag


@njit(cache=True, nogil=True)
def _march(initial, ps, ws, sources, readout, pol, dt, deff, beats, pump, weak,
           rho, pump_out, weak_out, error, states, pump_error, reuse, wings, undriven,
           weak_first, weak_stop):
    """One compiled batch, one allocation of all small linear-solve buffers."""
    nb, steps = dt.shape
    npump, nw = len(initial), readout.shape[1]
    r = np.empty((3*npump, 1))
    original = np.empty_like(r)
    ncol = weak.shape[-1]
    y = np.empty((3*nw, 2*ncol))
    pa = np.empty(ps.size)
    wa = np.empty(ws.size if ncol else 0, np.complex128)
    pwork = (np.empty(len(ps.row)), np.empty_like(r), np.empty(1), np.empty(1))
    wwork = (np.empty(len(ws.row), np.complex128), np.empty_like(y), np.empty(ncol), np.empty(ncol))
    inputs, rows, cols, val = sources
    has_weak = weak.size > 0
    zero = np.zeros(3, np.complex128)
    for path in range(nb):
        pbase = ps.base - deff[path]*ps.doppler
        wbase = ws.base - deff[path]*ws.doppler + 1j*beats[path]*ws.diagonal
        rho[path, 0] = initial
        y[:] = 0.
        for k in range(steps):
            inv_h = 1./dt[path, k]
            free = wings.size > 0 and wings[path, k]
            fields = zero if free else pump[path, k]
            if reuse:
                for i in range(3*npump):
                    r[i, 0] = states[path, k, i]
                err = pump_error[path]
            else:
                if free:
                    _free_step(ps.free, ps.free_turning, pbase, dt[path, k], rho[path, k].reshape(npump, 1), r, 0)
                    err = 0.
                else:
                    for i in range(npump):
                        for stage in range(3):
                            r[3*i+stage, 0] = inv_h*_RHS[stage]*rho[path, k, i]
                    for i in range(3*npump):
                        original[i, 0] = r[i, 0]
                    _solve(ps, pbase, pa, r, pwork, fields, inv_h)
                    err = _refine_pump(ps, pa, r, pwork, original)
                if states.size:
                    for i in range(3*npump):
                        states[path, k, i] = r[i, 0]
                    pump_error[path] = max(pump_error[path], err)
            for i in range(npump):
                rho[path, k+1, i] = r[3*i+2, 0]
                for stage in range(3):
                    pump_out[path, k, stage] += pol[i]*r[3*i+stage, 0]
            if has_weak and weak_first <= k < weak_stop:
                if free and undriven[path, k]:
                    previous = wwork[1][:nw]
                    for i in range(nw):
                        for j in range(2*ncol):
                            previous[i, j] = y[3*i+2, j]
                    _free_step(ws.free, ws.free_turning, wbase, dt[path, k], previous, y, ncol)
                else:
                    for i in range(nw):
                        for stage in range(3):
                            coeff = inv_h*_RHS[stage]
                            for j in range(2*ncol):
                                y[3*i+stage, j] = coeff*y[3*i+2, j]
                    for l in range(len(val)):
                        for stage in range(3):
                            x = val[l] * r[3*cols[l]+stage, 0]
                            row = 3*rows[l]+stage
                            for j in range(ncol):
                                v = x*weak[path, k, stage, inputs[l], j]
                                y[row, j] += v.real
                                y[row, ncol+j] += v.imag
                    err = max(err, _solve(ws, wbase, wa, y, wwork, fields, inv_h))
                for i in range(nw):
                    for arm in range(2):
                        if readout[arm, i] != 0.:
                            for stage in range(3):
                                for j in range(ncol):
                                    v = complex(y[3*i+stage, j], y[3*i+stage, ncol+j])
                                    weak_out[path, k, stage, arm, j] += readout[arm, i]*v
            error[path] = max(error[path], err)


def _interpolate(t, samples):
    """Use exact constant samples or a quintic spline through endpoints."""
    target = stage_times(t)
    if np.all(samples == samples[0]):
        return np.broadcast_to(samples[0], (*target.shape, *samples.shape[1:]))
    if len(t) < 6:
        raise ValueError("provide analytic stages or at least six endpoint samples")
    out = make_interp_spline(t/t[-1], samples, k=5)(target/t[-1])
    out[:, -1] = samples[1:]
    return out


def _samples(endpoint, stage, t, shape):
    a = np.asarray(endpoint, dtype=complex)
    if not np.isfinite(a).all():
        raise ValueError("array must be finite")
    if a.shape != (*t.shape, *shape):
        raise ValueError("unexpected endpoint field shape")
    if stage is None:
        s = np.stack([_interpolate(times, row) for times, row in zip(t, a)])
    else:
        s = np.asarray(stage, dtype=complex)
        if s.shape != (len(t), t.shape[1]-1, 3, *shape):
            raise ValueError("expected three Radau stage samples per step")
        if not np.allclose(s[:, :, -1], a[:, 1:], rtol=1.e-12, atol=0.):
            raise ValueError("last Radau samples must agree with endpoints")
    if not np.isfinite(s).all():
        raise ValueError("nonfinite interpolated field")
    return np.require(s, requirements=["C", "W", "A"])


def _path_values(value, name, count):
    x = readonly_array(value, real=True)
    if x.ndim == 0:
        return np.full(count, x.item())
    if x.shape != (count,):
        raise ValueError(f"expected scalar {name} or one per path")
    return x.copy()


@njit(cache=True, nogil=True)
def _project(rho, projection, size):
    rows, cols, coefficients, diag, sector, mirror = projection
    density = np.zeros((len(rho), size), np.complex128)
    trace = herm = 0.
    for i in range(len(rho)):
        for k in range(len(rows)):
            density[i, rows[k]] += coefficients[k]*rho[i, cols[k]]
        total = 0.
        for j in diag:
            total += density[i, j].real
        trace = max(trace, abs(total - 1.))
        for j in range(len(sector)):
            diff = density[i, sector[j]] - density[i, mirror[j]].conjugate()
            herm = max(herm, abs(diff))
    return density, trace, herm


def _history(b, projection, rho, pump, weak, dt, err, sampling, path=None):
    m = b.model
    if not np.isfinite(rho).all() or not np.isfinite(pump).all() or (
            weak is not None and not np.isfinite(weak).all()):
        raise ArithmeticError("nonfinite trajectory response")
    density, trace, herm = _project(rho, projection, m.thermal.size)
    density = density.reshape((len(rho),) + m.thermal.shape)
    low = zeeman._minimum_pump_eigenvalue(density, m.level_m, True)
    diagnostics = dict(max_pump_trace_error=trace, max_pump_hermiticity_error=herm,
                       minimum_pump_eigenvalue=low, max_response_trace_error=0.,
                       state_valid=bool(trace <= LIMITS.trace and herm <= LIMITS.hermiticity
                                        and low >= LIMITS.min_eigenvalue),
                       steps=len(dt), max_time_step_s=float(dt.max()),
                       max_radau_solve_residual=float(np.sqrt(err)),
                       integrator="radau_iia_5_numba", stage_sampling=sampling)
    # Stiff accuracy. The third collocation stage is the next endpoint.
    polarization = np.r_[0j, pump[:, -1]]
    response = None if weak is None else np.concatenate((np.zeros((1, 2, weak.shape[-1])), weak[:, -1]))
    return RadauHistory(density, polarization, response, diagnostics, pump, weak, path)


def evolve_batch(temperature_k, detuning_eff_rad_s, beat_rad_s, time_s,
                 pump_rabi_rad_s, weak_rabi_rad_s=None, *, stage_samples=None,
                 entry_f3_fraction=None, return_pump_path=False, pump_paths=None,
                 wing_threshold_rad_s=None, weak_window=None,
                 emission_mode=DEFAULT_EMISSION):
    """Solve equal-length batches at a shared temperature, returning a tuple.

    time_s and pump have shape (paths, n), weak (paths, n, 2, ncol).
    Weak rows always denote probe and conjugate*. Each of the ncol > 0
    columns can drive both arms. For every path and step these columns
    share one weak factorization and keep independent histories. Each
    detuning and beat is scalar or a vector of length paths. Each path may
    have its own mesh. Optional stage_samples=(pump, weak) uses arrays of
    shape (paths, n-1, 3, ...) at stage_times(time_s). Omit weak by using
    None in both places. Without stage data use a quintic endpoint spline
    (at least six samples for varying fields). Check the time grid and
    interpolation accuracy separately from the reported linear residual.
    As in the reference, state diagnostics apply to the returned endpoints.
    Each implicit pump step solves once more with the residual using its LU.
    The corrected stages source both arms. No state normalization is used.
    max_radau_solve_residual measures the final solve at each step.
    All paths share entry_f3_fraction and emission_mode, as defined on Setup.
    Set return_pump_path=True to retain each history's pump_path. To replay
    them pass pump_paths in batch order with identical pump inputs, entry,
    emission mode, temperature, detuning, grid and wing threshold. The beat and weak
    samples may change.

    A nonnegative wing_threshold_rad_s sets the pump to zero on intervals
    whose endpoint and stage magnitudes all lie at or below it. Resolve
    any peaks between samples separately. Propagate the pump and undriven
    weak state by the exact free exponential. For nonzero weak drives keep
    the inhomogeneous Radau solve with the exact free pump stages.

    weak_window=(first, stop) restricts weak drive and readout to whole
    intervals [first, stop). The weak state starts at zero there. Pump
    stages and endpoint diagnostics still span the entire trajectory.
    """
    if not isinstance(return_pump_path, (bool, np.bool_)):
        raise ValueError("return_pump_path must be boolean")
    if not NUMBA_AVAILABLE:
        raise RuntimeError("Radau acceleration requires enabled Numba")
    import numba
    if numba.config.DISABLE_JIT:
        raise RuntimeError("Radau acceleration requires an enabled JIT compiler")
    temp = _scalar(temperature_k, "temperature", positive=True)
    t = readonly_array(time_s, real=True)
    if t.ndim != 2 or not len(t):
        raise ValueError("expected nonempty (paths, n) time samples")
    stage_times(t)
    dt = np.diff(t, axis=1)
    nb, steps = dt.shape
    first, stop = 0, steps
    if weak_window is not None:
        first, stop = map(index, weak_window)
        if weak_rabi_rad_s is None or not 0 <= first < stop <= steps:
            raise ValueError("invalid weak interval window")
    deff = _path_values(detuning_eff_rad_s, "pump detuning", nb)
    beats = _path_values(beat_rad_s, "beat", nb)
    has_weak = weak_rabi_rad_s is not None
    psamp = wsamp = None
    if stage_samples is not None:
        psamp, wsamp = stage_samples
        if psamp is None or (wsamp is not None) != has_weak:
            raise ValueError("stage samples required for all supplied fields")
    pump = _samples(pump_rabi_rad_s, psamp, t, ())
    if has_weak:
        shape = np.shape(weak_rabi_rad_s)
        if len(shape) != 4 or shape[-2] != 2 or shape[-1] < 1:
            raise ValueError("expected weak fields (paths, n, 2, ncol) with ncol > 0")
        weak = _samples(weak_rabi_rad_s, wsamp, t, (2, shape[-1]))
    else:
        weak = np.empty((0, 0, 0, 2, 0), complex)
    with core.blas_single_thread():
        b, projection, order, ps, ws, src, read, pol = _plans(temp, emission_mode)
        init = reference._entry_state(b, entry_f3_fraction)[order]
        rho = np.empty((nb, steps+1, len(init)))
        pump_out = np.zeros_like(pump)
        weak_out = np.zeros_like(weak)
        error = np.zeros(nb)
        reuse = pump_paths is not None
        pump_error = np.zeros(nb)
        endpoints = np.asarray(pump_rabi_rad_s, dtype=complex)
        wings = undriven = np.empty((0, 0), dtype=bool)
        if wing_threshold_rad_s is not None:
            limit = _scalar(wing_threshold_rad_s, "wing threshold")
            if limit < 0.:
                raise ValueError("negative wing threshold")
            small = abs(endpoints) <= limit
            wings = small[:, :-1] & small[:, 1:] & np.all(abs(pump) <= limit, axis=2)
            if has_weak:
                zero = ~np.any(np.asarray(weak_rabi_rad_s, dtype=complex), axis=(2, 3))
                undriven = zero[:, :-1] & zero[:, 1:] & ~np.any(weak, axis=(2, 3, 4))
        if reuse:
            if len(pump_paths) != nb:
                raise ValueError("expected one pump path per chord")
            for i, path in enumerate(pump_paths):
                if (not isinstance(path, PumpPath) or path.temperature_k != temp
                        or path.detuning_eff_rad_s != deff[i]
                        or path.entry_f3_fraction != entry_f3_fraction
                        or path.emission_mode != emission_mode
                        or path.wing_threshold_rad_s != wing_threshold_rad_s
                        or not np.array_equal(path.time_s, t[i])
                        or not np.array_equal(path.pump_rabi_rad_s, endpoints[i])
                        or not np.array_equal(path.stage_rabi_rad_s, pump[i])
                        or path.states.shape != (steps, len(init), 3)):
                    raise ValueError("pump path does not match this chord")
                pump_error[i] = path.residual_squared
            states = np.stack([p.states for p in pump_paths]).reshape(nb, steps, -1)
        else:
            states = np.empty((nb, steps, 3*len(init)) if return_pump_path else (0, 0, 0))
        _march(init, ps, ws, src, read, pol, dt, deff, beats, pump, weak,
               rho, pump_out, weak_out, error, states, pump_error, reuse, wings, undriven,
               first, stop)

        sampling = "supplied" if psamp is not None else "endpoint spline or constant"
        histories = []
        for i in range(nb):
            path = None
            if return_pump_path:
                path = pump_paths[i] if reuse else PumpPath(
                    temp, deff[i], entry_f3_fraction, readonly_array(t[i], real=True),
                    readonly_array(endpoints[i]), readonly_array(pump[i]),
                    readonly_array(states[i].reshape(steps, -1, 3), real=True), pump_error[i],
                    wing_threshold_rad_s, emission_mode)
            histories.append(_history(b, projection, rho[i], pump_out[i],
                                      weak_out[i] if has_weak else None,
                                      dt[i], error[i], sampling, path))
            if wings.size:
                histories[-1].diagnostics.update(
                    wing_threshold_rad_s=limit, field_free_steps=int(wings[i].sum()),
                    driven_wing_steps=int((wings[i] & ~undriven[i]).sum()) if has_weak else 0)
        return tuple(histories)


def evolve_atom(temperature_k, detuning_eff_rad_s, beat_rad_s, time_s,
                pump_rabi_rad_s, weak_rabi_rad_s=None, *, stage_samples=None,
                entry_f3_fraction=None, return_pump_path=False, pump_path=None,
                wing_threshold_rad_s=None, weak_window=None,
                emission_mode=DEFAULT_EMISSION):
    """Single-path interface of the finite-age backend, with optional stage samples.

    Supply weak samples (n, 2, ncol) with any positive number of columns.
    Use stage_times(time_s) for the analytic field and grating samples. To
    integrate a stage quantity multiply by RADAU_WEIGHTS and step duration.
    Pass return_pump_path=True on the first call, then pump_path=h.pump_path
    on subsequent calls with the same pump. See evolve_batch for the key.
    """
    def batch(array):
        return None if array is None else np.asarray(array)[None, ...]

    if stage_samples is not None:
        stage_samples = tuple(batch(field) for field in stage_samples)
    return evolve_batch(temperature_k, _scalar(detuning_eff_rad_s, "pump detuning"),
                        _scalar(beat_rad_s, "beat"), batch(time_s),
                        batch(pump_rabi_rad_s), batch(weak_rabi_rad_s),
                        stage_samples=stage_samples, entry_f3_fraction=entry_f3_fraction,
                        return_pump_path=return_pump_path,
                        pump_paths=None if pump_path is None else (pump_path,),
                        wing_threshold_rad_s=wing_threshold_rad_s, weak_window=weak_window,
                        emission_mode=emission_mode)[0]


# Companion quadrature through the previous endpoint and first two stages.
# Match moments of degree 0, 1 and 2. Radau itself matches through degree 4.
_EMBEDDED = np.linalg.solve(
    np.vander(np.r_[0., RADAU_NODES[:2]], 3, increasing=True).T, [1., .5, 1./3.])
_DIFFERENCE = np.r_[_EMBEDDED, 0.] - np.r_[0., RADAU_WEIGHTS]


def _source_error(stages, time_s):
    """Embedded difference of interval means, relative to mean absolute source."""
    values = stages.reshape(len(time_s)-1, 3, -1)
    # The initial polarization is zero for every allowed entry state.
    delta = np.einsum("ksb,s->kb", values, _DIFFERENCE[1:])
    delta[1:] += _DIFFERENCE[0]*values[:-1, -1]
    avg = np.einsum("ksb,s->kb", abs(values), RADAU_WEIGHTS)
    scale = np.sum(np.diff(time_s)[:, None]*avg, axis=0)/time_s[-1]
    return np.max(abs(delta)/np.maximum(scale, 1.e-300), axis=1)


def evolve_adaptive(temperature_k, detuning_eff_rad_s, beat_rad_s, time_s,
                    sample_fields, *, tolerance, max_merge=16, entry_f3_fraction=None,
                    emission_mode=DEFAULT_EMISSION):
    """Coarsen one chord's supplied time grid using embedded source quadrature.

    Return (times, history). The callback sample_fields(t) must return
    (pump, weak or None) at both 1-D endpoints and 2-D stage_times(times),
    with grating phases included. Use these returned times for deposition.
    Initially group up to max_merge consecutive intervals. Restore the
    supplied mesh wherever the embedded difference exceeds tolerance,
    including adjacent intervals to allow for transported response.

    The dimensionless tolerance controls merging only. Each polarization
    component is scaled by its own time-mean absolute magnitude. The finest
    supplied intervals are never split. Check mesh_limited_steps and repeat
    with finer inputs for convergence. As with fixed steps, resolve narrow
    features and discontinuities in the sampling grid before using this.
    """
    tol = _scalar(tolerance, "adaptive tolerance", positive=True)
    if isinstance(max_merge, (bool, np.bool_)) or index(max_merge) < 1:
        raise ValueError("max_merge must be a positive integer")
    grid = readonly_array(time_s, real=True)
    if grid.ndim != 1:
        raise ValueError("adaptive integration requires a single chord")
    stage_times(grid)
    last = len(grid)-1
    nodes = np.r_[np.arange(0, last, min(index(max_merge), last)), last]
    work = 0
    with core.blas_single_thread():
        while True:
            t = grid[nodes]
            stages = sample_fields(stage_times(t))
            h = evolve_atom(temperature_k, detuning_eff_rad_s, beat_rad_s, t,
                            *sample_fields(t), stage_samples=stages,
                            entry_f3_fraction=entry_f3_fraction, emission_mode=emission_mode)
            work += len(t)-1
            error = _source_error(h.stage_pump_polarization, t)
            if h.stage_weak_polarization is not None:
                error = np.maximum(error, _source_error(h.stage_weak_polarization, t))
            if not np.isfinite(error).all():
                raise ArithmeticError("nonfinite embedded source estimate")
            merged = np.diff(nodes) > 1
            failed = merged & (error > tol)
            if not np.any(failed):
                h.diagnostics.update(
                    adaptive_tolerance=tol, available_steps=last, evaluated_steps=work,
                    max_embedded_error=float(error.max()),
                    max_merged_error=float(error[merged].max(initial=0.)),
                    mesh_limited_steps=int(np.count_nonzero(error > tol)))
                return readonly_array(t, real=True), h
            refine = failed.copy()
            refine[1:] |= failed[:-1]
            refine[:-1] |= failed[1:]
            # Retain the original ticks exactly, including nonuniform ones.
            keep = np.repeat(refine, np.diff(nodes))
            keep[nodes[:-1]] = True
            nodes = np.r_[np.flatnonzero(keep), last]
