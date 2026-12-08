"""
Exact velocity-class reduction by poles and residues.

Many GABES steady states depend on atomic velocity only through an affine
optical detuning shift.  After the trace row is inserted, one row of a scan is

    (A00 + t*A01 - D*S) x = rhs,        D = Delta - k*v,

and the observables are linear readouts ``r_i . x``.  Split the coordinates into
the range of ``S`` (optical coherences, subscript R) and its null space (N).
``D`` appears only in the R-R block, so Gaussian elimination of N is exact and
independent of ``D``:

    K = A_RR - A_RN A_NN^-1 A_NR,      Z = S_RR^-1 K,
    r_i(D) = c0_i - sum_k res_ik / (lam_k - D),      lam = eig(Z).

Every row is therefore an exactly known rational function of ``D``.  A velocity
average costs one eigendecomposition per row instead of one linear solve per
velocity class:

- :meth:`PoleResidues.discrete_mean` evaluates any velocity measure, e.g. the
  truncated uniform Maxwell grid that a brute-force tier uses, exactly;
- :meth:`PoleResidues.gaussian_mean` evaluates the untruncated Maxwell average
  in closed form with the Faddeeva function.

The eigenproblem is delegated to LAPACK through NumPy on a small thread pool;
the Schur complements, residues and pole sums run in compiled kernels when Numba
is available and in NumPy otherwise.  :func:`residues_many` pools the
eigenproblems of several systems, so small scan batches still run in parallel.
:class:`ShiftInvertSystem` expands about a regular detuning instead of
eliminating the S-null block, for systems where that block alone is singular.
:class:`AffinePoleSystem` evaluates the coordinates of a complex, multiple-RHS
system at arbitrary detunings for readouts that are nonlinear in the state.
:func:`floquet_real_form` builds the real system for a finite-Floquet steady
state whose couplings are adjoint partners.
"""
import functools
import math
import os
from concurrent.futures import ThreadPoolExecutor
import threading

import numpy as np
from scipy.linalg import lu_factor, lu_solve, schur as _scipy_schur, solve_triangular

from . import core, doppler, kernels

_POOL = None
_POOL_LOCK = threading.Lock()
_POOL_WORKERS = max(1, int(os.cpu_count() or 1))
_MIN_EIG_CHUNK = 4          # below this a task costs more to dispatch than to run


def _pool():
    """The shared executor, created once even when first callers overlap.

    Only construction is locked; submitted work runs concurrently. If
    construction fails, the next call tries again.
    """
    global _POOL
    pool = _POOL
    if pool is None:
        with _POOL_LOCK:
            if _POOL is None:
                _POOL = ThreadPoolExecutor(max_workers=_POOL_WORKERS,
                                           thread_name_prefix="gabes-poles")
            pool = _POOL
    return pool


def _eig_stacks(stacks):
    """Eigen-decompose several real (rows, n, n) stacks on one pooled task list."""
    total = sum(stack.shape[0] for stack in stacks)
    chunk = max(_MIN_EIG_CHUNK, math.ceil(total / _POOL_WORKERS))
    tasks = [(k, i) for k, stack in enumerate(stacks)
             for i in range(0, stack.shape[0], chunk)]

    def one(task):
        k, i = task
        lam, V = np.linalg.eig(stacks[k][i:i + chunk])
        return lam.astype(np.complex128, copy=False), V.astype(np.complex128, copy=False)

    if len(tasks) <= 1 or _POOL_WORKERS == 1:
        parts = [one(task) for task in tasks]
    else:
        parts = list(_pool().map(one, tasks))
    out, cursor = [], 0
    for stack in stacks:
        count = math.ceil(stack.shape[0] / chunk)
        pieces = parts[cursor:cursor + count]
        cursor += count
        out.append((np.concatenate([p[0] for p in pieces]),
                    np.concatenate([p[1] for p in pieces])))
    return out


class PoleResidues:
    """Rows of ``r(D) = c0 - sum_k res[..., k] / (lam[k] - D)``.

    ``lam`` has shape (rows, n_poles), ``res`` (rows, n_readouts, n_poles) and
    ``c0`` (rows, n_readouts).
    """

    def __init__(self, lam, res, c0):
        self.lam = np.ascontiguousarray(lam, dtype=np.complex128)
        self.res = np.ascontiguousarray(res, dtype=np.complex128)
        self.c0 = np.ascontiguousarray(c0, dtype=np.complex128)

    @property
    def min_abs_imag(self):
        """Smallest distance of a pole from the real detuning axis [rad/s]."""
        return float(np.min(np.abs(self.lam.imag))) if self.lam.size else math.inf

    def discrete_mean(self, nodes, weights):
        """Exact ``sum_j weights_j * r(nodes_j)`` for every row (no interpolation)."""
        nodes = np.ascontiguousarray(nodes, dtype=np.float64)
        weights = np.ascontiguousarray(weights, dtype=np.float64)
        if kernels.available():
            return kernels.pole_discrete_mean(self.lam, self.res, self.c0, nodes, weights)
        out = np.empty(self.c0.shape, dtype=np.complex128)
        wsum = float(np.sum(weights))
        step = max(1, int(2_000_000 // max(1, self.lam.shape[1] * nodes.size)))
        for i in range(0, self.lam.shape[0], step):
            lam = self.lam[i:i + step, :, None]
            s = np.sum(weights[None, None, :] / (lam - nodes[None, None, :]), axis=2)
            out[i:i + step] = (self.c0[i:i + step] * wsum
                               - np.einsum("rok,rk->ro", self.res[i:i + step], s))
        return out

    def value_at(self, D):
        """Readouts at one real detuning ``D`` for every row."""
        return self.discrete_mean(np.array([float(D)]), np.array([1.0]))

    def gaussian_mean(self, center, sigma):
        """Untruncated average over ``D ~ Normal(center, sigma**2)``."""
        mean = doppler.maxwell_resolvent_mean(self.lam, center, sigma)
        return self.c0 - np.einsum("rok,rk->ro", self.res, mean)


def _row_nonzeros(nonzero):
    """Packed ascending nonzero column indices and lengths for each row."""
    counts = np.count_nonzero(nonzero, axis=1)
    columns = np.zeros((counts.size, counts.max(initial=0)), dtype=np.int64)
    for row, count in enumerate(counts):
        columns[row, :count] = np.flatnonzero(nonzero[row])
    return counts, columns


def _connected_blocks(pattern):
    """Pack sorted row indices of disconnected components of an affine block."""
    adjacent = pattern | pattern.T
    labels = np.full(pattern.shape[0], -1, dtype=np.int64)
    components = 0
    for start in range(labels.size):
        if labels[start] >= 0:
            continue
        pending = [start]
        labels[start] = components
        while pending:
            row = pending.pop()
            neighbors = np.flatnonzero(adjacent[row] & (labels < 0))
            labels[neighbors] = components
            pending.extend(neighbors.tolist())
        components += 1
    if components < 2:
        return None
    return _row_nonzeros(labels[None, :] == np.arange(components)[:, None])


class AffineShiftSystem:
    """Pole–residue factory for ``(A00 + t*A01 - D*S) x = rhs`` with readouts ``W x``.

    ``A00``, ``A01``, ``S`` and ``rhs`` must be real; ``readouts`` may be complex.
    ``S`` restricted to its row/column support must be invertible.
    """

    def __init__(self, A00, A01, S, rhs, readouts, *, sparse_schur=False):
        A00 = np.asarray(A00)
        A01 = np.asarray(A01)
        S = np.asarray(S)
        rhs = np.asarray(rhs)
        for name, arr in (("A00", A00), ("A01", A01), ("S", S), ("rhs", rhs)):
            if np.iscomplexobj(arr):
                raise TypeError(f"{name} must be real")
        readouts = np.atleast_2d(np.asarray(readouts, dtype=np.complex128))
        n = A00.shape[0]
        if A00.shape != (n, n) or A01.shape != (n, n) or S.shape != (n, n):
            raise ValueError("A00, A01 and S must be square with equal size")
        if rhs.shape != (n,) or readouts.shape[1] != n:
            raise ValueError("rhs/readout length must match the system size")
        support = np.any(S != 0.0, axis=0) | np.any(S != 0.0, axis=1)
        R = np.flatnonzero(support)
        N = np.flatnonzero(~support)
        if R.size == 0:
            raise ValueError("S has no support; the response does not depend on D")
        S_RR = S[np.ix_(R, R)]
        if np.linalg.cond(S_RR) > 1e12:
            raise ValueError("S restricted to its support must be invertible")
        take = lambda A, a, b: np.ascontiguousarray(A[np.ix_(a, b)], dtype=np.float64)
        self.size = n
        self.R, self.N = R, N
        self.NN0, self.NN1 = take(A00, N, N), take(A01, N, N)
        self.NR0, self.NR1 = take(A00, N, R), take(A01, N, R)
        self.RN0, self.RN1 = take(A00, R, N), take(A01, R, N)
        self.RR0, self.RR1 = take(A00, R, R), take(A01, R, R)
        self.S_RR_inv = np.ascontiguousarray(np.linalg.inv(S_RR))
        self.eN = np.ascontiguousarray(rhs[N], dtype=np.float64)
        self.eR = np.ascontiguousarray(rhs[R], dtype=np.float64)
        self.WR = np.ascontiguousarray(readouts[:, R])
        self.WN = np.ascontiguousarray(readouts[:, N])
        self._sparse_products = None
        self._null_blocks = None
        if sparse_schur:
            self._null_blocks = _connected_blocks((self.NN0 != 0) | (self.NN1 != 0))
            self._sparse_products = (
                _row_nonzeros((self.RN0 != 0) | (self.RN1 != 0)),
                _row_nonzeros(self.S_RR_inv != 0),
                _row_nonzeros(self.WN != 0),
            )

    def _schur(self, t):
        """Stage 1: ``Z``, ``g``, ``c0`` and ``weff`` for every scan parameter."""
        if kernels.available():
            return kernels.pole_schur_rows(
                self.NN0, self.NN1, self.NR0, self.NR1, self.RN0, self.RN1,
                self.RR0, self.RR1, self.S_RR_inv, self.eN, self.eR,
                self.WR, self.WN, t, self._sparse_products, self._null_blocks)
        tt = t[:, None, None]
        NN = self.NN0[None] + tt * self.NN1[None]
        NR = self.NR0[None] + tt * self.NR1[None]
        RN = self.RN0[None] + tt * self.RN1[None]
        RR = self.RR0[None] + tt * self.RR1[None]
        rhs = np.concatenate(
            [NR, np.broadcast_to(self.eN[None, :, None], (t.size, self.eN.size, 1))],
            axis=2)
        sol = core._solve_checked(NN, rhs, "pole_schur_rows", scan=t)
        F, y = sol[:, :, :-1], sol[:, :, -1]
        Z = self.S_RR_inv[None] @ (RR - RN @ F)
        u = (RN @ y[:, :, None])[:, :, 0] - self.eR[None]
        g = u @ self.S_RR_inv.T
        c0 = y @ self.WN.T
        weff = self.WR[None] - np.einsum("rn,bnm->brm", self.WN, F)
        return Z, g, c0, weff

    def _residues(self, V, g, weff):
        """Stage 3: ``res = (weff V) * (V^-1 g)``."""
        if kernels.available():
            return kernels.pole_residue_rows(V, np.ascontiguousarray(g), weff)
        b = core._solve_checked(V, g[:, :, None].astype(np.complex128),
                                "pole_residue_rows", row=range(V.shape[0]))[:, :, 0]
        return (weff @ V) * b[:, None, :]

    def _empty(self):
        nR, n_ro = self.RR0.shape[0], self.WR.shape[0]
        return PoleResidues(np.empty((0, nR)), np.empty((0, n_ro, nR)),
                            np.empty((0, n_ro)))

    def residues(self, t):
        """Pole–residue rows for the scan parameters ``t``."""
        return residues_many([(self, t)])[0]


def residues_many(requests):
    """Pole–residue rows for several ``(AffineShiftSystem, t)`` requests.

    Stages 1 and 3 run per system in compiled kernels; the eigenproblems of all
    requests are pooled by matrix size so a small refinement batch still spreads
    over the worker threads.
    """
    staged = []
    for system, t in requests:
        t = np.ascontiguousarray(np.atleast_1d(t), dtype=np.float64)
        staged.append((system, t, system._schur(t) if t.size else None))
    groups = {}
    for index, (_, _, stage) in enumerate(staged):
        if stage is not None:
            groups.setdefault(stage[0].shape[1], []).append(index)
    sizes = list(groups)
    stacks = [np.ascontiguousarray(np.concatenate([staged[i][2][0] for i in groups[n]]))
              for n in sizes]
    eig_of = {}
    for n, (lam, V) in zip(sizes, _eig_stacks(stacks) if stacks else ()):
        cursor = 0
        for i in groups[n]:
            rows = staged[i][1].size
            eig_of[i] = (lam[cursor:cursor + rows], V[cursor:cursor + rows])
            cursor += rows
    out = []
    for index, (system, _, stage) in enumerate(staged):
        if stage is None:
            out.append(system._empty())
            continue
        _, g, c0, weff = stage
        lam, V = eig_of[index]
        out.append(PoleResidues(lam, system._residues(np.ascontiguousarray(V), g, weff), c0))
    return out


def _pooled_rows(fn, rows, *, minimum_chunk=_MIN_EIG_CHUNK):
    """``fn(slice)`` over row chunks on the shared pool (LAPACK releases the GIL)."""
    chunk = max(minimum_chunk, math.ceil(rows / _POOL_WORKERS))
    parts = [slice(i, min(i + chunk, rows)) for i in range(0, rows, chunk)]
    if len(parts) <= 1 or _POOL_WORKERS == 1:
        return [fn(part) for part in parts]
    return list(_pool().map(fn, parts))


class AffinePoleSystem:
    """Pole expansion of ``(matrix - D * slope) x = rhs`` with complex RHS columns.

    Pass the square slope matrix or its diagonal as a vector. The slope must
    be invertible on its nonzero support and the complementary matrix block
    must be invertible. Values retain the full solution at each requested node
    so callers can integrate products of correlated velocity-dependent terms.
    """

    def __init__(self, matrix, slope, rhs):
        matrix, slope, rhs = map(np.asarray, (matrix, slope, rhs))
        dtype = np.result_type(matrix, slope, rhs, np.float64)
        matrix, slope, rhs = (item.astype(dtype, copy=False) for item in (matrix, slope, rhs))
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("matrix must be square")
        size = matrix.shape[0]
        diagonal = slope.shape == (size,)
        if not diagonal and slope.shape != matrix.shape:
            raise ValueError("slope must be square or a diagonal of matching size")
        if rhs.ndim != 2 or rhs.shape[0] != size:
            raise ValueError("rhs must have one row per system coordinate")
        self._shape = rhs.shape
        support = (slope != 0 if diagonal else
                   np.any(slope != 0, axis=0) | np.any(slope != 0, axis=1))
        r, n = np.flatnonzero(support), np.flatnonzero(~support)
        self._poles = np.empty(0, dtype=np.complex128)
        if not r.size:
            self._constant = np.linalg.solve(matrix, rhs)
            return

        solved = np.linalg.solve(matrix[np.ix_(n, n)],
                                 np.column_stack((matrix[np.ix_(n, r)], rhs[n])))
        lift, constant = solved[:, :r.size], solved[:, r.size:]
        lower = matrix[np.ix_(r, n)]
        reduced = np.column_stack((matrix[np.ix_(r, r)] - lower @ lift, rhs[r] - lower @ constant))
        reduced = (reduced / slope[r, None] if diagonal else
                   np.linalg.solve(slope[np.ix_(r, r)], reduced))
        self._poles, vectors = np.linalg.eig(reduced[:, :r.size])
        # A defective or nearly defective eigenspace can represent a regular
        # solve as cancellation between large residues. Let callers use LU.
        projected = np.linalg.solve(vectors,
                                    np.column_stack((reduced[:, r.size:], np.eye(r.size))))
        self._coefficients = projected[:, :rhs.shape[1]]
        inverse = projected[:, rhs.shape[1]:]
        condition = np.linalg.norm(vectors, np.inf) * np.linalg.norm(inverse, np.inf)
        if not np.isfinite(condition) or condition > 1e8:
            raise np.linalg.LinAlgError("ill-conditioned affine pole eigenvectors")
        # Lift each pole mode once, independently of the number of sampled
        # detunings. Both support and null coordinates then use one product.
        self._modes = np.empty((size, r.size), dtype=vectors.dtype)
        self._modes[r], self._modes[n] = vectors, -lift @ vectors
        self._constant = np.zeros(rhs.shape, dtype=constant.dtype)
        self._constant[n] = constant

    def values(self, nodes):
        """Return solution columns with shape ``(nodes, coordinates, rhs)``."""
        nodes = np.asarray(nodes, dtype=np.float64)
        if nodes.ndim != 1 or not np.isfinite(nodes).all():
            raise ValueError("nodes must be a finite one-dimensional array")
        if not self._poles.size:
            return np.broadcast_to(self._constant, (nodes.size, *self._shape)).copy()

        delta = self._poles[:, None] - nodes
        scale = np.maximum(np.abs(self._poles[:, None]), np.abs(nodes))
        if np.any(np.abs(delta) <= 32 * np.finfo(float).eps * scale):
            raise np.linalg.LinAlgError("a detuning node is numerically singular in the pole expansion")
        weighted = (self._coefficients[:, None, :] / delta[:, :, None]).reshape(
            self._poles.size, nodes.size * self._shape[1])
        output = (self._modes @ weighted).reshape(self._shape[0], nodes.size, self._shape[1])
        output += self._constant[:, None, :]
        if not np.isfinite(output).all():
            raise np.linalg.LinAlgError("non-finite affine pole expansion")
        return output.transpose(1, 0, 2)


class ShiftInvertSystem:
    """Pole–residue factory for ``(A00 + t*A01 - D*S) x = rhs`` about a regular ``D0``.

    :class:`AffineShiftSystem` eliminates the coordinates ``D`` does not touch and
    so needs that block to be invertible.  It is singular when those coordinates
    have no relaxation of their own, e.g. Zeeman populations coupled only through
    the optical coherences.  With ``A0 = A00 + t*A01 - D0*S``,
    ``U = A0^-1 S[:, R]``, ``K = U[R]`` and ``x0 = A0^-1 rhs``::

        x(D) = x0 + eps * U (I - eps*K)^-1 x0[R],     eps = D - D0,

    so an eigenpair ``K V = V diag(mu)`` gives poles ``lam = D0 + 1/mu`` with
    ``res = -(W U V) * (V^-1 x0[R]) / mu**2`` and
    ``c0 = W x0 - sum_k (W U V) * (V^-1 x0[R]) / mu``.  Only ``A0`` must be
    regular.  ``A00``, ``A01``, ``S`` and ``rhs`` must be real; readouts may be
    complex.  Linear algebra runs in LAPACK on the shared thread pool.
    """

    def __init__(self, A00, A01, S, rhs, readouts):
        A00 = np.asarray(A00)
        A01 = np.asarray(A01)
        S = np.asarray(S)
        rhs = np.asarray(rhs)
        for name, arr in (("A00", A00), ("A01", A01), ("S", S), ("rhs", rhs)):
            if np.iscomplexobj(arr):
                raise TypeError(f"{name} must be real")
        readouts = np.atleast_2d(np.asarray(readouts, dtype=np.complex128))
        n = A00.shape[0]
        if A00.shape != (n, n) or A01.shape != (n, n) or S.shape != (n, n):
            raise ValueError("A00, A01 and S must be square with equal size")
        if rhs.shape != (n,) or readouts.shape[1] != n:
            raise ValueError("rhs/readout length must match the system size")
        R = np.flatnonzero(np.any(S != 0.0, axis=0))
        if R.size == 0:
            raise ValueError("S has no support; the response does not depend on D")
        self.size = n
        self.R = R
        self.A00 = np.ascontiguousarray(A00, dtype=np.float64)
        self.A01 = np.ascontiguousarray(A01, dtype=np.float64)
        self.S = np.ascontiguousarray(S, dtype=np.float64)
        self.block = np.ascontiguousarray(np.column_stack((S[:, R], rhs)), dtype=np.float64)
        self.W = readouts

    def residues(self, t, D0, pole_limit=math.inf):
        """Pole–residue rows for the scan parameters ``t``, expanded about ``D0``.

        Eigenvalues ``mu`` at rounding level, or with a pole farther than
        ``pole_limit`` from ``D0``, are dropped: such a mode adds only a term
        linear in ``D - D0`` that a bounded response cannot carry.
        """
        t = np.ascontiguousarray(np.atleast_1d(t), dtype=np.float64)
        r, D0 = self.R.size, float(D0)
        n_ro = self.W.shape[0]
        if t.size == 0:
            return PoleResidues(np.empty((0, r)), np.empty((0, n_ro, r)), np.empty((0, n_ro)))
        sol = self._solve(t, D0, self.block)
        U, x0 = sol[:, :, :r], sol[:, :, r]
        mu, V = _eig_stacks([np.ascontiguousarray(U[:, self.R, :])])[0]
        a = np.einsum("on,bnr->bor", self.W, U) @ V
        b = np.linalg.solve(V, x0[:, self.R, None].astype(np.complex128))[:, :, 0]
        regular = ((np.abs(mu) > 1e-13 * np.max(np.abs(mu), axis=1, keepdims=True))
                   & (np.abs(mu) * float(pole_limit) > 1.0))
        inv_mu = np.where(regular, 1.0 / np.where(regular, mu, 1.0), 0.0)
        ab = a * b[:, None, :]
        res = -ab * inv_mu[:, None, :] ** 2
        c0 = x0 @ self.W.T - np.sum(ab * inv_mu[:, None, :], axis=2)
        lam = np.where(regular, D0 + inv_mu, D0 + 1e30j)     # dropped modes carry no residue
        return PoleResidues(lam, res, c0)

    def direct(self, t, D):
        """Readouts ``W x`` of a direct solve at one detuning ``D`` (for guards)."""
        t = np.ascontiguousarray(np.atleast_1d(t), dtype=np.float64)
        if t.size == 0:
            return np.empty((0, self.W.shape[0]), dtype=np.complex128)
        return self._solve(t, D, self.block[:, -1:])[:, :, 0] @ self.W.T

    def _solve(self, t, D, block):
        """``(A00 + t*A01 - D*S)^-1 block`` for every row, pooled over threads."""
        base = self.A00 - float(D) * self.S

        def solve(part):
            A = base[None] + t[part, None, None] * self.A01[None]
            return np.linalg.solve(A, np.broadcast_to(block, (A.shape[0],) + block.shape))

        return np.concatenate(_pooled_rows(solve, t.size))


def floquet_real_form(L, L_t, Cp, S, n_f, omega, omega_t, n_levels, readouts):
    """Real finite-Floquet system for :class:`AffineShiftSystem`.

    Harmonic equations in Hermitian operator coordinates (``h = -n_f..n_f``)::

        (L + t*L_t + i*h*(omega + t*omega_t)) x_h + Cp x_(h-1) + conj(Cp) x_(h+1) = 0

    with row 0 of the zero harmonic replaced by the trace (sum of the first
    ``n_levels`` population coordinates) equal to one.  For real ``L``, ``L_t``
    and ``S`` and adjoint-partner couplings, complex conjugation combined with
    harmonic reversal maps solutions to solutions, so ``x_(-h) = conj(x_h)``.
    Writing ``x_h = a_h + i*b_h`` gives an equivalent real system of the same
    size with unknowns ``(a_0, a_1, b_1, ..., a_n_f, b_n_f)``.

    ``readouts`` is a sequence of ``(harmonic, complex weight vector)`` with
    ``harmonic >= 0``; the readout is ``weight . x_harmonic``.
    Returns ``(A00, A01, S_ext, rhs, W)``.
    """
    L = np.asarray(L, dtype=np.float64)
    L_t = np.asarray(L_t, dtype=np.float64)
    S = np.asarray(S, dtype=np.float64)
    Cp = np.asarray(Cp, dtype=np.complex128)
    n_f = int(n_f)
    if n_f < 1:
        raise ValueError("n_f must be at least 1")
    M = L.shape[0]
    D = M * (2 * n_f + 1)
    eye = np.eye(M)
    P, Q = Cp.real, Cp.imag
    A00 = np.zeros((D, D))
    A01 = np.zeros((D, D))

    def a(h):
        return 0 if h == 0 else (2 * h - 1) * M

    def b(h):
        return 2 * h * M

    def put(A, row, col, X):
        A[row:row + M, col:col + M] += X

    put(A00, 0, a(0), L)
    put(A01, 0, a(0), L_t)
    put(A00, 0, a(1), 2.0 * P)
    put(A00, 0, b(1), 2.0 * Q)
    for h in range(1, n_f + 1):
        re, im = a(h), b(h)
        put(A00, re, a(h), L)
        put(A01, re, a(h), L_t)
        put(A00, re, b(h), -h * omega * eye)
        put(A01, re, b(h), -h * omega_t * eye)
        put(A00, im, b(h), L)
        put(A01, im, b(h), L_t)
        put(A00, im, a(h), h * omega * eye)
        put(A01, im, a(h), h * omega_t * eye)
        if h == 1:
            put(A00, re, a(0), P)
            put(A00, im, a(0), Q)
        else:
            put(A00, re, a(h - 1), P)
            put(A00, re, b(h - 1), -Q)
            put(A00, im, a(h - 1), Q)
            put(A00, im, b(h - 1), P)
        if h < n_f:
            put(A00, re, a(h + 1), P)
            put(A00, re, b(h + 1), Q)
            put(A00, im, a(h + 1), -Q)
            put(A00, im, b(h + 1), P)
    A00[0, :] = 0.0
    A01[0, :] = 0.0
    A00[0, :n_levels] = 1.0
    S_ext = np.kron(np.eye(2 * n_f + 1), S)
    S_ext[0, :] = 0.0
    rhs = np.zeros(D)
    rhs[0] = 1.0
    W = np.zeros((len(readouts), D), dtype=np.complex128)
    for r, (harmonic, weight) in enumerate(readouts):
        harmonic = int(harmonic)
        if not 0 <= harmonic <= n_f:
            raise ValueError("readout harmonics must lie in 0..n_f")
        weight = np.asarray(weight, dtype=np.complex128)
        W[r, a(harmonic):a(harmonic) + M] = weight
        if harmonic > 0:
            W[r, b(harmonic):b(harmonic) + M] = 1j * weight
    return A00, A01, S_ext, rhs, W


@functools.lru_cache(maxsize=16)
def dyadic_hermitian_basis(n):
    """Exact power-of-two real Hermitian basis ``(U, U_inv)`` for ``n x n`` operators.

    Unlike :func:`core.hermitian_basis`, every entry lies strictly in
    ``{0, +-1, +-0.5, +-1j, +-0.5j}`` (exact IEEE-754 binary dyadic rationals),
    eliminating ``1/sqrt(2)`` rounding when transforming stiff Liouvillians into
    real Floquet coordinates. ``U_inv @ U == I`` bit-identically.
    """
    n = int(n)
    if n < 1:
        raise ValueError("n must be at least 1")
    M = n * n
    U = np.zeros((M, M), dtype=np.complex128)
    U_inv = np.zeros((M, M), dtype=np.complex128)
    col = 0
    for s in range(n):
        idx = s * n + s
        U[idx, col] = 1.0
        U_inv[col, idx] = 1.0
        col += 1
    for i in range(n):
        for j in range(i + 1, n):
            ij, ji = i * n + j, j * n + i
            U[ij, col] = 1.0
            U[ji, col] = 1.0
            U_inv[col, ij] = 0.5
            U_inv[col, ji] = 0.5
            col += 1
            U[ij, col] = 1j
            U[ji, col] = -1j
            U_inv[col, ij] = -0.5j
            U_inv[col, ji] = 0.5j
            col += 1
    U.setflags(write=False)
    U_inv.setflags(write=False)
    return U, U_inv


@kernels.njit(cache=True)
def _schur_back_sub(T, shift, rhs, out):
    """Solve ``(T - shift*I) out = rhs`` for upper-triangular complex ``T``."""
    n = rhs.shape[0]
    for i in range(n - 1, -1, -1):
        val = rhs[i]
        for k in range(i + 1, n):
            val -= T[i, k] * out[k]
        out[i] = val / (T[i, i] - shift)


@kernels.njit(cache=True)
def _schur_refined_average_nb(T, Q, QT, NN_inv, NR, RN, RR, NN, S_RR, S_inv,
                              b_N, b_R, F, y, detunings, weights, refine):
    """Weighted average of ``(A - D*S) x = b`` via complex Schur + residual refinement."""
    avgR = np.zeros(b_R.shape[0], dtype=np.float64)
    avgN = np.zeros(b_N.shape[0], dtype=np.float64)
    rhs = (S_inv @ (b_R - RN @ y)).astype(np.complex128)
    schur_rhs = QT @ rhs
    x = np.empty(b_R.shape[0], dtype=np.complex128)
    for k in range(detunings.shape[0]):
        dk = detunings[k]
        _schur_back_sub(T, dk, schur_rhs, x)
        r = (Q @ x).real.copy()
        z = y - F @ r
        for _ in range(refine):
            dN = NN_inv @ (b_N - NN @ z - NR @ r)
            dR = b_R - RN @ z - RR @ r + dk * (S_RR @ r)
            drhs = (S_inv @ (dR - RN @ dN)).astype(np.complex128)
            _schur_back_sub(T, dk, QT @ drhs, x)
            dr = (Q @ x).real.copy()
            r += dr
            z += dN - F @ dr
        wk = weights[k]
        avgR += wk * r
        avgN += wk * z
    return avgR, avgN


def _schur_refined_average_np(T, Q, QT, NN_inv, NR, RN, RR, NN, S_RR, S_inv,
                              b_N, b_R, F, y, detunings, weights, refine):
    """NumPy/SciPy fallback for :func:`_schur_refined_average_nb`."""
    avgR = np.zeros(b_R.shape[0], dtype=np.float64)
    avgN = np.zeros(b_N.shape[0], dtype=np.float64)
    rhs = (S_inv @ (b_R - RN @ y)).astype(np.complex128)
    schur_rhs = QT @ rhs
    n_r = T.shape[0]
    diag_idx = np.arange(n_r)
    T_work = T.copy()
    T_diag = T.diagonal().copy()
    for k in range(detunings.shape[0]):
        dk = float(detunings[k])
        T_work[diag_idx, diag_idx] = T_diag - dk
        x = solve_triangular(T_work, schur_rhs, lower=False, check_finite=False)
        r = (Q @ x).real.copy()
        z = y - F @ r
        for _ in range(refine):
            dN = NN_inv @ (b_N - NN @ z - NR @ r)
            dR = b_R - RN @ z - RR @ r + dk * (S_RR @ r)
            drhs = (S_inv @ (dR - RN @ dN)).astype(np.complex128)
            x = solve_triangular(T_work, QT @ drhs, lower=False, check_finite=False)
            dr = (Q @ x).real.copy()
            r += dr
            z += dN - F @ dr
        wk = float(weights[k])
        avgR += wk * r
        avgN += wk * z
    return avgR, avgN


class RefinedAffineSchur:
    """Complex-Schur solver with residual refinement for ``(A - D*S) x = rhs``.

    Eliminates the ``S``-null block once via LU, reduces the ``S``-range Schur
    complement to upper-triangular complex Schur form ``Z = Q T Q^H``, and
    averages over arbitrary real detuning nodes ``D`` with optional iterative
    refinement in the full original equations.
    """

    def __init__(self, A, S, rhs, *, trace_scale=True):
        A = np.array(A, dtype=np.float64, copy=True)
        S = np.asarray(S, dtype=np.float64)
        b = np.array(rhs, dtype=np.float64, copy=True)
        if trace_scale and A.shape[0] > 1:
            scale = max(float(np.max(np.abs(A[1:, :]))), 1.0)
            A[0, :] *= scale
            b[0] *= scale
        R = np.any(S != 0.0, axis=0)
        N = ~R
        self._R = R
        self._N = N
        self._dim = b.shape[0]
        take = lambda mat, r, c: np.ascontiguousarray(mat[np.ix_(r, c)])
        NN = take(A, N, N)
        NR = take(A, N, R)
        RN = take(A, R, N)
        RR = take(A, R, R)
        S_RR = take(S, R, R)
        lu_NN = lu_factor(NN)
        F = np.ascontiguousarray(lu_solve(lu_NN, NR))
        y = np.ascontiguousarray(lu_solve(lu_NN, b[N]))
        NN_inv = np.ascontiguousarray(lu_solve(lu_NN, np.eye(NN.shape[0])))
        S_inv = np.ascontiguousarray(np.linalg.inv(S_RR))
        Z = S_inv @ (RR - RN @ F)
        if not np.isfinite(Z).all():
            raise np.linalg.LinAlgError("non-finite Schur complement")
        T, Q = _scipy_schur(Z, output="complex", check_finite=False)
        self.poles = np.diag(T).copy()
        self._args = (
            np.ascontiguousarray(T),
            np.ascontiguousarray(Q),
            np.ascontiguousarray(Q.conj().T),
            NN_inv, NR, RN, RR, NN, S_RR, S_inv,
            np.ascontiguousarray(b[N]),
            np.ascontiguousarray(b[R]),
            F, y,
        )

    def weighted_mean(self, detunings, weights, *, refine=1):
        """Return ``sum_k weights[k] * x(detunings[k])`` in the full real coordinates."""
        detunings = np.ascontiguousarray(detunings, dtype=np.float64)
        weights = np.ascontiguousarray(weights, dtype=np.float64)
        refine = int(refine)
        fn = _schur_refined_average_nb if kernels.available() else _schur_refined_average_np
        xr, xn = fn(*self._args, detunings, weights, refine)
        x = np.empty(self._dim, dtype=np.float64)
        x[self._R] = xr
        x[self._N] = xn
        return x
