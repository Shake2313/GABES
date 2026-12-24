"""Opt-in, batched order-five Radau IIA integration of the finite-age atom.

Each step shares one weak factorization across all incident columns.
The physical operators, axial sectors, entry state and Nambu ordering are
those of fwm_spatial_atom. This solver requires Numba. It neither invokes
the reference time stepper nor selects a different model on a bad solve.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu

from . import core, fwm_spatial_atom as reference, fwm_zeeman_response as zeeman
from .fwm_spatial_contracts import LIMITS, _scalar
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


@dataclass(frozen=True)
class RadauHistory(reference.AtomHistory):
    """Same endpoint fields as AtomHistory and three collocation samples per step."""

    stage_pump_polarization: np.ndarray
    stage_weak_polarization: np.ndarray | None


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
    fill: np.ndarray
    row: np.ndarray
    col: np.ndarray
    inverse: np.ndarray
    base: np.ndarray
    doppler: np.ndarray
    real: np.ndarray
    imag: np.ndarray
    diagonal: np.ndarray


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
    indices = tuple(np.array(x, dtype=np.int64) for x in (low, high, li, hi))
    return _System(*indices, np.flatnonzero(pat.ravel()), row, col, inv, base,
                   doppler, real, imag, row == col)


@lru_cache(maxsize=4)
def _plans(temperature):
    b = reference._blocks(temperature)
    p, w = _order(b.pump), _order(b.weak)
    src = b.sources[:, w, :][:, :, p]
    i, j, k = np.nonzero(src)
    sources = (i, j, k, np.ascontiguousarray(src[i, j, k]))
    readout = np.ascontiguousarray(b.readout[:, w])
    pol = b.model.pump_coupling.T.ravel()[b.model.sectors[0]] @ b.basis[:, p]
    return (b, np.argsort(p), p, _plan(b.pump, p),
            _plan(b.weak, w), sources, readout, pol)


@njit(cache=True, nogil=True)
def _solve(system, base, a, rhs, scratch, pump, inv_h):
    """Sparse numerical factorization, exact fixed fill, checked backward error."""
    low, high, li, hi = system.low, system.high, system.low_ptr, system.high_ptr
    rows, cols = system.row, system.col
    n, nr = rhs.shape
    values, saved, scale, residue = scratch
    for pos in system.fill:
        a[pos] = 0.
    for j in range(len(rows)):
        x = pump[rows[j] % 3]
        v = inv_h*system.inverse[j] - base[j] - x.real*system.real[j] - x.imag*system.imag[j]
        a[rows[j]*n+cols[j]] = v
        values[j] = v
    for i in range(n):
        for j in range(nr):
            saved[i, j] = rhs[i, j]

    for i in range(n):
        pivot = a[i*n+i]
        if pivot == 0. or not np.isfinite(pivot):
            raise ArithmeticError("invalid Radau pivot")
        reciprocal = 1./pivot
        for m in range(hi[i], hi[i+1]):
            a[i*n+high[m]] *= reciprocal
        for j in range(nr):
            rhs[i, j] *= reciprocal
        for k in range(li[i], li[i+1]):
            r = low[k]
            f = a[r*n+i]
            for m in range(hi[i], hi[i+1]):
                a[r*n+high[m]] -= f*a[i*n+high[m]]
            for j in range(nr):
                rhs[r, j] -= f*rhs[i, j]
    for i in range(n-1, -1, -1):
        for m in range(hi[i], hi[i+1]):
            for j in range(nr):
                rhs[i, j] -= a[i*n+high[m]]*rhs[high[m], j]

    return _residual(system, rhs, saved, values, scale, residue)


@njit(cache=True, nogil=True)
def _residual(system, rhs, saved, values, scale, residue):
    """Overwrite the saved right-hand side with b - A*x and check its norm."""
    n, nr = rhs.shape
    rows, cols = system.row, system.col
    # Normwise residual per input column using the original, unscaled equations.
    # Work across contiguous RHS columns, retaining each column's sum order.
    scale[:] = 0.
    residue[:] = 0.
    for k in range(len(rows)):
        for j in range(nr):
            v = values[k] * rhs[cols[k], j]
            saved[rows[k], j] -= v
            scale[j] += v.real*v.real + v.imag*v.imag
    for i in range(n):
        for j in range(nr):
            v = saved[i, j]
            residue[j] += v.real*v.real + v.imag*v.imag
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
        delta[i, 0] /= a[i*n+i]
        for k in range(system.low_ptr[i], system.low_ptr[i+1]):
            r = system.low[k]
            delta[r, 0] -= a[r*n+i]*delta[i, 0]
    for i in range(n-1, -1, -1):
        for k in range(system.high_ptr[i], system.high_ptr[i+1]):
            c = system.high[k]
            delta[i, 0] -= a[i*n+c]*delta[c, 0]
        rhs[i, 0] += delta[i, 0]
    return _residual(system, rhs, original, values, scale, residue)


@njit(cache=True, nogil=True)
def _march(initial, ps, ws, sources, readout, pol, dt, deff, beats, pump, weak,
           rho, pump_out, weak_out, error):
    """One compiled batch, one allocation of all small linear-solve buffers."""
    nb, steps = dt.shape
    npump, nw = len(initial), readout.shape[1]
    r = np.empty((3*npump, 1))
    original = np.empty_like(r)
    ncol = weak.shape[-1]
    y = np.empty((3*nw, ncol), np.complex128)
    pa = np.empty((3*npump)**2)
    wa = np.empty((3*nw)**2, np.complex128)
    pwork = (np.empty(len(ps.row)), r.copy(), np.empty(1), np.empty(1))
    wwork = (np.empty(len(ws.row), np.complex128), y.copy(), np.empty(ncol), np.empty(ncol))
    inputs, rows, cols, val = sources
    has_weak = weak.size > 0
    for path in range(nb):
        pbase = ps.base - deff[path]*ps.doppler
        wbase = ws.base - deff[path]*ws.doppler + 1j*beats[path]*ws.diagonal
        rho[path, 0] = initial
        y[:] = 0.
        for k in range(steps):
            inv_h = 1./dt[path, k]
            fields = pump[path, k]
            for i in range(npump):
                for stage in range(3):
                    r[3*i+stage, 0] = inv_h*_RHS[stage]*rho[path, k, i]
            for i in range(3*npump):
                original[i, 0] = r[i, 0]
            _solve(ps, pbase, pa, r, pwork, fields, inv_h)
            err = _refine_pump(ps, pa, r, pwork, original)
            for i in range(npump):
                rho[path, k+1, i] = r[3*i+2, 0]
                for stage in range(3):
                    pump_out[path, k, stage] += pol[i]*r[3*i+stage, 0]
            if has_weak:
                for i in range(nw):
                    for j in range(ncol):
                        prev = y[3*i+2, j]
                        for stage in range(3):
                            y[3*i+stage, j] = inv_h*_RHS[stage]*prev
                for l in range(len(val)):
                    for stage in range(3):
                        x = val[l] * r[3*cols[l]+stage, 0]
                        for j in range(ncol):
                            y[3*rows[l]+stage, j] += x*weak[path, k, stage, inputs[l], j]
                err = max(err, _solve(ws, wbase, wa, y, wwork, fields, inv_h))
                for i in range(nw):
                    for arm in range(2):
                        if readout[arm, i] != 0.:
                            for stage in range(3):
                                for j in range(ncol):
                                    weak_out[path, k, stage, arm, j] += readout[arm, i]*y[3*i+stage, j]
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
    a = readonly_array(endpoint)
    if a.shape != (*t.shape, *shape):
        raise ValueError("unexpected endpoint field shape")
    if stage is None:
        s = np.stack([_interpolate(times, row) for times, row in zip(t, a)])
    else:
        s = readonly_array(stage)
        if s.shape != (len(t), t.shape[1]-1, 3, *shape):
            raise ValueError("expected three Radau stage samples per step")
        if not np.allclose(s[:, :, -1], a[:, 1:], rtol=1.e-12, atol=0.):
            raise ValueError("last Radau samples must agree with endpoints")
    if not np.isfinite(s).all():
        raise ValueError("nonfinite interpolated field")
    return np.require(s, requirements=["C", "W"])


def _path_values(value, name, count):
    x = readonly_array(value, real=True)
    if x.ndim == 0:
        return np.full(count, x.item())
    if x.shape != (count,):
        raise ValueError(f"expected scalar {name} or one per path")
    return x.copy()


def _history(b, inverse, rho, pump, weak, dt, err, sampling):
    m = b.model
    density = np.zeros((len(rho), m.thermal.size), complex)
    projected = rho[:, inverse] @ b.basis.T
    density[:, m.sectors[0]] = projected
    density = density.reshape((len(rho),) + m.thermal.shape)
    if not np.isfinite(projected).all() or not np.isfinite(pump).all() or (
            weak is not None and not np.isfinite(weak).all()):
        raise ArithmeticError("nonfinite trajectory response")
    low = zeeman._minimum_pump_eigenvalue(density, m.level_m, True)
    maps = zeeman._model_pump_cache(m)
    trace = float(np.max(abs(projected[:, maps["diag_in_0"]].sum(axis=1) - 1.)))
    herm = float(np.max(abs(projected - projected[:, maps["conj_perm_0"]].conj())))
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
    return RadauHistory(density, polarization, response, diagnostics, pump, weak)


def evolve_batch(temperature_k, detuning_eff_rad_s, beat_rad_s, time_s,
                 pump_rabi_rad_s, weak_rabi_rad_s=None, *, stage_samples=None,
                 entry_f3_fraction=None):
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
    Each pump step solves once more with the residual using the pump LU.
    The corrected stages source both arms. No state normalization is used.
    max_radau_solve_residual measures the final solve at each step.
    All paths share entry_f3_fraction, as defined on Setup.
    """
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
        b, inv, order, ps, ws, src, read, pol = _plans(temp)
        init = reference._entry_state(b, entry_f3_fraction)[order]
        rho = np.empty((nb, steps+1, len(init)))
        pump_out = np.zeros_like(pump)
        weak_out = np.zeros_like(weak)
        error = np.zeros(nb)
        _march(init, ps, ws, src, read, pol, dt, deff, beats, pump, weak,
               rho, pump_out, weak_out, error)
        return tuple(_history(b, inv, rho[i], pump_out[i], weak_out[i] if has_weak else None,
                              dt[i], error[i], "supplied" if psamp is not None else "endpoint spline or constant")
                     for i in range(nb))


def evolve_atom(temperature_k, detuning_eff_rad_s, beat_rad_s, time_s,
                pump_rabi_rad_s, weak_rabi_rad_s=None, *, stage_samples=None,
                entry_f3_fraction=None):
    """Single-path interface of the finite-age backend, with optional stage samples.

    Supply weak samples (n, 2, ncol) with any positive number of columns.
    Use stage_times(time_s) for the analytic field and grating samples. To
    integrate a stage quantity multiply by RADAU_WEIGHTS and step duration.
    """
    def batch(array):
        return None if array is None else np.asarray(array)[None, ...]

    if stage_samples is not None:
        stage_samples = tuple(batch(field) for field in stage_samples)
    return evolve_batch(temperature_k, _scalar(detuning_eff_rad_s, "pump detuning"),
                        _scalar(beat_rad_s, "beat"), batch(time_s),
                        batch(pump_rabi_rad_s), batch(weak_rabi_rad_s),
                        stage_samples=stage_samples, entry_f3_fraction=entry_f3_fraction)[0]
