"""Exact optical block elimination for the secular Zeeman weak response."""
from dataclasses import dataclass
import math

import numpy as np

from .kernels import NUMBA_AVAILABLE, _LU_OK, _lu_factor, _lu_solve, njit, prange


_FALLBACK_RESIDUAL_LIMIT = 1e-11


@dataclass(frozen=True)
class TridiagonalPlan:
    """Exact m-block tridiagonal plan for the 40x40 retained Schur matrix."""

    perm: np.ndarray
    starts: np.ndarray
    sizes: np.ndarray
    d0: np.ndarray
    l_compact: np.ndarray
    u_compact: np.ndarray
    s_blk: np.ndarray
    s_li: np.ndarray
    s_lj: np.ndarray
    s_o: np.ndarray
    s_val: np.ndarray
    tr_ptr: np.ndarray
    tr_col: np.ndarray
    tr_val: np.ndarray
    to_ptr: np.ndarray
    to_col: np.ndarray
    to_val: np.ndarray
    rt_ptr: np.ndarray
    rt_col: np.ndarray
    rt_val: np.ndarray
    ret_diag: np.ndarray


@dataclass(frozen=True)
class OpticalBlocks:
    retained: np.ndarray
    optical: np.ndarray
    to_retained: np.ndarray
    to_optical: np.ndarray
    retained_doppler: np.ndarray
    optical_doppler: np.ndarray
    readout: np.ndarray
    schur_indices: np.ndarray
    schur_values: np.ndarray
    off_diagonal_norm_sq: float
    tridiagonal: TridiagonalPlan | None = None


def _to_csr(matrix):
    rows, cols = np.nonzero(matrix)
    indptr = np.zeros(matrix.shape[0] + 1, dtype=np.int64)
    np.add.at(indptr[1:], rows, 1)
    np.cumsum(indptr, out=indptr)
    return (
        np.ascontiguousarray(indptr),
        np.ascontiguousarray(cols.astype(np.int64)),
        np.ascontiguousarray(matrix[rows, cols], dtype=np.complex128),
    )


def _build_tridiagonal_plan(retained, to_retained, to_optical, retained_doppler,
                            schur_indices, schur_values, retained_m, retained_is_ee):
    """Build an exact 6-block tridiagonal plan when m-blocks and (gg, ee) support match."""
    if retained_m is None or retained_is_ee is None or np.any(retained_doppler != 0.):
        return None
    m_arr = np.asarray(retained_m, dtype=np.int64)
    ee_arr = np.asarray(retained_is_ee, dtype=np.int64)
    n = retained.shape[0]
    if m_arr.shape != (n,) or ee_arr.shape != (n,):
        return None
    perm = np.lexsort((ee_arr, m_arr))
    inv_perm = np.argsort(perm)
    m_sorted = m_arr[perm]
    ee_sorted = ee_arr[perm]
    unique_m = np.unique(m_sorted)
    starts = np.array(
        [int(np.searchsorted(m_sorted, m, side="left")) for m in unique_m] + [n],
        dtype=np.int64,
    )
    sizes = np.diff(starts)
    nb = len(sizes)
    if nb < 2 or int(np.max(sizes)) > 8:
        return None

    blk_of = np.empty(n, dtype=np.int64)
    loc_of = np.empty(n, dtype=np.int64)
    for b in range(nb):
        s0, s1 = int(starts[b]), int(starts[b + 1])
        sz = s1 - s0
        if sz % 2 != 0:
            return None
        half = sz // 2
        if half > 4:
            return None
        if np.any(ee_sorted[s0:s0 + half] != 0) or np.any(ee_sorted[s0 + half:s1] != 1):
            return None
        blk_of[s0:s1] = b
        loc_of[s0:s1] = np.arange(sz, dtype=np.int64)

    si_p0 = inv_perm[schur_indices[:, 0]]
    si_p1 = inv_perm[schur_indices[:, 1]]
    s_blk0 = blk_of[si_p0]
    s_blk1 = blk_of[si_p1]
    if np.any(s_blk0 != s_blk1):
        return None

    ret_p = np.ascontiguousarray(retained[np.ix_(perm, perm)], dtype=np.complex128)
    nz_r, nz_c = np.nonzero(ret_p)
    if np.any(np.abs(blk_of[nz_r] - blk_of[nz_c]) > 1):
        return None

    d0 = np.zeros((nb, 8, 8), dtype=np.complex128)
    l_compact = np.zeros((nb - 1, 4, 4), dtype=np.complex128)
    u_compact = np.zeros((nb - 1, 4, 4), dtype=np.complex128)
    for b in range(nb):
        s0, s1 = int(starts[b]), int(starts[b + 1])
        sz = s1 - s0
        d0[b, :sz, :sz] = ret_p[s0:s1, s0:s1]
    for b in range(nb - 1):
        s0, s1, s2 = int(starts[b]), int(starts[b + 1]), int(starts[b + 2])
        ng0, ng1 = (s1 - s0) // 2, (s2 - s1) // 2
        u_blk = ret_p[s0:s1, s1:s2].copy()
        l_blk = ret_p[s1:s2, s0:s1].copy()
        u_compact[b, :ng0, :ng1] = u_blk[:ng0, ng1:]
        l_compact[b, :ng1, :ng0] = l_blk[:ng1, ng0:]
        u_blk[:ng0, ng1:] = 0.
        l_blk[:ng1, ng0:] = 0.
        if np.any(u_blk != 0.) or np.any(l_blk != 0.):
            return None

    tr_ptr, tr_col, tr_val = _to_csr(to_retained[perm, :])
    to_ptr, to_col, to_val = _to_csr(to_optical[:, perm])
    rt_ptr, rt_col, rt_val = _to_csr(ret_p)

    return TridiagonalPlan(
        perm=np.ascontiguousarray(perm, dtype=np.int64),
        starts=np.ascontiguousarray(starts, dtype=np.int64),
        sizes=np.ascontiguousarray(sizes, dtype=np.int64),
        d0=np.ascontiguousarray(d0),
        l_compact=np.ascontiguousarray(l_compact),
        u_compact=np.ascontiguousarray(u_compact),
        s_blk=np.ascontiguousarray(s_blk0, dtype=np.int64),
        s_li=np.ascontiguousarray(loc_of[si_p0], dtype=np.int64),
        s_lj=np.ascontiguousarray(loc_of[si_p1], dtype=np.int64),
        s_o=np.ascontiguousarray(schur_indices[:, 2], dtype=np.int64),
        s_val=np.ascontiguousarray(schur_values, dtype=np.complex128),
        tr_ptr=tr_ptr,
        tr_col=tr_col,
        tr_val=tr_val,
        to_ptr=to_ptr,
        to_col=to_col,
        to_val=to_val,
        rt_ptr=rt_ptr,
        rt_col=rt_col,
        rt_val=rt_val,
        ret_diag=np.ascontiguousarray(np.diag(ret_p), dtype=np.complex128),
    )


def prepare_blocks(base, doppler, readout, optical, *, retained_m=None, retained_is_ee=None):
    """Build an exact Schur complement recipe when the optical block is diagonal."""
    retained = ~optical
    optical_block = base[np.ix_(optical, optical)]
    diagonal = optical_block.diagonal().copy()
    if not np.array_equal(optical_block, np.diag(diagonal)) or np.any(readout[:, retained]):
        return None
    to_retained = base[np.ix_(retained, optical)]
    to_optical = base[np.ix_(optical, retained)]
    products = to_retained[:, :, None]*to_optical[None, :, :]
    entries = np.argwhere(products != 0)
    base_off_diagonal = base.copy()
    np.fill_diagonal(base_off_diagonal, 0.)
    retained_block = base[np.ix_(retained, retained)]
    retained_doppler = doppler[retained]
    schur_indices = np.ascontiguousarray(entries[:, [0, 2, 1]])
    schur_values = products[tuple(entries.T)]
    tridiagonal = _build_tridiagonal_plan(
        retained_block, to_retained, to_optical, retained_doppler,
        schur_indices, schur_values, retained_m, retained_is_ee,
    )
    return OpticalBlocks(
        retained_block, diagonal, to_retained, to_optical,
        retained_doppler, doppler[optical], np.ascontiguousarray(readout[:, optical]),
        schur_indices, schur_values,
        float(np.sum(abs(base_off_diagonal)**2)), tridiagonal=tridiagonal)


@njit(cache=True)
def _original_drive_norms(rhs_retained, rhs_optical):
    norms = np.empty(len(rhs_retained))
    for v in range(len(norms)):
        norms[v] = np.sqrt(np.sum(np.abs(rhs_retained[v])**2) + np.sum(np.abs(rhs_optical[v])**2))
    return norms


@njit(cache=True)
def _lu_factor_small(D, b, sz, piv, scale):
    """In-place row-equilibrated LU with cabs1 partial pivoting on D[b, :sz, :sz]."""
    for i in range(sz):
        mx = 0.0
        for j in range(sz):
            v = abs(D[b, i, j].real) + abs(D[b, i, j].imag)
            if v > mx:
                mx = v
        if not math.isfinite(mx):
            return False
        s = 1.0 / mx if mx > 0.0 else 1.0
        scale[b, i] = s
        for j in range(sz):
            D[b, i, j] *= s
        piv[b, i] = i
    for k in range(sz):
        p = k
        mx = abs(D[b, k, k].real) + abs(D[b, k, k].imag)
        for i in range(k + 1, sz):
            v = abs(D[b, i, k].real) + abs(D[b, i, k].imag)
            if v > mx:
                mx = v
                p = i
        if p != k:
            tp = piv[b, k]
            piv[b, k] = piv[b, p]
            piv[b, p] = tp
            ts = scale[b, k]
            scale[b, k] = scale[b, p]
            scale[b, p] = ts
            for j in range(sz):
                t = D[b, k, j]
                D[b, k, j] = D[b, p, j]
                D[b, p, j] = t
        pivot = D[b, k, k]
        if not (math.isfinite(pivot.real) and math.isfinite(pivot.imag)) or pivot == 0.0:
            return False
        inv_akk = 1.0 / pivot
        for i in range(k + 1, sz):
            lik = D[b, i, k] * inv_akk
            D[b, i, k] = lik
            for j in range(k + 1, sz):
                D[b, i, j] -= lik * D[b, k, j]
    return True


@njit(cache=True)
def _lu_solve_small(D, b, sz, piv, scale, B, ncols, X):
    """Solve row-equilibrated block LU * X = B[:sz, :ncols] into X[:sz, :ncols]."""
    for c in range(ncols):
        for i in range(sz):
            X[i, c] = B[piv[b, i], c] * scale[b, i]
        for i in range(1, sz):
            s = X[i, c]
            for j in range(i):
                s -= D[b, i, j] * X[j, c]
            X[i, c] = s
        for i in range(sz - 1, -1, -1):
            s = X[i, c]
            for j in range(i + 1, sz):
                s -= D[b, i, j] * X[j, c]
            val = s / D[b, i, i]
            if not (math.isfinite(val.real) and math.isfinite(val.imag)):
                return False
            X[i, c] = val
    return True


@njit(cache=True)
def _solve_tridiag_freq(
    f, D0, l_compact, u_compact, starts, sizes, optical, opt_dopp, readout,
    s_blk, s_li, s_lj, s_o, s_val,
    tr_ptr, tr_col, tr_val, to_ptr, to_col, to_val, rt_ptr, rt_col, rt_val,
    off_diag_norm_sq, ret_diag, rhs_ret, rhs_opt, drive_norms,
    deff, freq_scale, weights, raw_row, write_raw,
):
    nv = len(deff)
    nb = len(sizes)
    no = len(optical)
    n = len(ret_diag)

    D = np.empty((nb, 8, 8), np.complex128)
    pivs = np.empty((nb, 8), np.int64)
    scales = np.empty((nb, 8), np.float64)
    u_sol = np.empty((nb - 1, 8, 4), np.complex128)
    u_rhs = np.empty((8, 4), np.complex128)
    rhs_mod = np.empty((nb, 8, 2), np.complex128)
    tmp_sol = np.empty((8, 2), np.complex128)
    x = np.empty((n, 2), np.complex128)
    y = np.empty((no, 2), np.complex128)
    inv = np.empty(no, np.complex128)
    driven_opt = np.empty((no, 2), np.complex128)

    avg = np.zeros((2, 2), np.complex128)
    local_res = 0.0

    for v in range(nv):
        shift = 1j * f * freq_scale[v]
        d = deff[v]
        opt_norm_sq = 0.0
        for o in range(no):
            od = optical[o] - d * opt_dopp[o] + shift
            opt_norm_sq += od.real * od.real + od.imag * od.imag
            if od == 0.0:
                return avg, 1.0
            io = 1.0 / od
            inv[o] = io
            driven_opt[o, 0] = io * rhs_opt[v, o, 0]
            driven_opt[o, 1] = io * rhs_opt[v, o, 1]

        for b in range(nb):
            sz = sizes[b]
            for i in range(sz):
                for j in range(sz):
                    D[b, i, j] = D0[b, i, j]
                D[b, i, i] += shift
        for k in range(len(s_val)):
            D[s_blk[k], s_li[k], s_lj[k]] -= s_val[k] * inv[s_o[k]]

        for b in range(nb):
            s0 = starts[b]
            sz = sizes[b]
            for i in range(sz):
                g = s0 + i
                a0 = rhs_ret[v, g, 0]
                a1 = rhs_ret[v, g, 1]
                for p in range(tr_ptr[g], tr_ptr[g + 1]):
                    c = tr_col[p]
                    val = tr_val[p]
                    a0 -= val * driven_opt[c, 0]
                    a1 -= val * driven_opt[c, 1]
                rhs_mod[b, i, 0] = a0
                rhs_mod[b, i, 1] = a1

        for b in range(nb):
            sz = sizes[b]
            ng = sz // 2
            if not _lu_factor_small(D, b, sz, pivs, scales):
                return avg, 1.0
            if not _lu_solve_small(D, b, sz, pivs, scales, rhs_mod[b], 2, tmp_sol):
                return avg, 1.0
            for i in range(sz):
                rhs_mod[b, i, 0] = tmp_sol[i, 0]
                rhs_mod[b, i, 1] = tmp_sol[i, 1]
            if b < nb - 1:
                sz_next = sizes[b + 1]
                ng_next = sz_next // 2
                for i in range(ng):
                    for j in range(ng_next):
                        u_rhs[i, j] = u_compact[b, i, j]
                for i in range(ng, sz):
                    for j in range(ng_next):
                        u_rhs[i, j] = 0.0
                if not _lu_solve_small(D, b, sz, pivs, scales, u_rhs, ng_next, u_sol[b]):
                    return avg, 1.0
                for i in range(ng_next):
                    for j in range(ng_next):
                        acc = 0.0 + 0.0j
                        for k in range(ng):
                            acc += l_compact[b, i, k] * u_sol[b, ng + k, j]
                        D[b + 1, i, ng_next + j] -= acc
                    a0 = 0.0 + 0.0j
                    a1 = 0.0 + 0.0j
                    for k in range(ng):
                        lk = l_compact[b, i, k]
                        a0 += lk * rhs_mod[b, ng + k, 0]
                        a1 += lk * rhs_mod[b, ng + k, 1]
                    rhs_mod[b + 1, i, 0] -= a0
                    rhs_mod[b + 1, i, 1] -= a1

        for b in range(nb - 1, -1, -1):
            s0 = starts[b]
            sz = sizes[b]
            if b == nb - 1:
                for i in range(sz):
                    x[s0 + i, 0] = rhs_mod[b, i, 0]
                    x[s0 + i, 1] = rhs_mod[b, i, 1]
            else:
                s1 = starts[b + 1]
                ng_next = sizes[b + 1] // 2
                for i in range(sz):
                    a0 = rhs_mod[b, i, 0]
                    a1 = rhs_mod[b, i, 1]
                    for j in range(ng_next):
                        u = u_sol[b, i, j]
                        a0 -= u * x[s1 + ng_next + j, 0]
                        a1 -= u * x[s1 + ng_next + j, 1]
                    x[s0 + i, 0] = a0
                    x[s0 + i, 1] = a1

        c00 = 0.0 + 0.0j
        c01 = 0.0 + 0.0j
        c10 = 0.0 + 0.0j
        c11 = 0.0 + 0.0j
        sol_norm_sq = 0.0
        def_sq = 0.0
        for o in range(no):
            m0 = 0.0 + 0.0j
            m1 = 0.0 + 0.0j
            for p in range(to_ptr[o], to_ptr[o + 1]):
                c = to_col[p]
                val = to_val[p]
                m0 += val * x[c, 0]
                m1 += val * x[c, 1]
            y0 = driven_opt[o, 0] - inv[o] * m0
            y1 = driven_opt[o, 1] - inv[o] * m1
            y[o, 0] = y0
            y[o, 1] = y1
            sol_norm_sq += y0.real*y0.real + y0.imag*y0.imag + y1.real*y1.real + y1.imag*y1.imag
            r0 = readout[0, o]
            r1 = readout[1, o]
            c00 += r0 * y0
            c01 += r0 * y1
            c10 += r1 * y0
            c11 += r1 * y1
            od = optical[o] - d * opt_dopp[o] + shift
            ro0 = m0 + od * y0 - rhs_opt[v, o, 0]
            ro1 = m1 + od * y1 - rhs_opt[v, o, 1]
            def_sq += ro0.real*ro0.real + ro0.imag*ro0.imag + ro1.real*ro1.real + ro1.imag*ro1.imag

        c00 *= 2.0
        c01 *= 2.0
        c10 *= 2.0
        c11 *= 2.0
        if write_raw:
            raw_row[v, 0, 0] = c00
            raw_row[v, 0, 1] = c01
            raw_row[v, 1, 0] = c10
            raw_row[v, 1, 1] = c11
        w = weights[v]
        avg[0, 0] += w * c00
        avg[0, 1] += w * c01
        avg[1, 0] += w * c10
        avg[1, 1] += w * c11

        mat_norm_sq = off_diag_norm_sq + opt_norm_sq
        for g in range(n):
            x0 = x[g, 0]
            x1 = x[g, 1]
            sol_norm_sq += x0.real*x0.real + x0.imag*x0.imag + x1.real*x1.real + x1.imag*x1.imag
            rd = ret_diag[g] + shift
            mat_norm_sq += rd.real*rd.real + rd.imag*rd.imag
            rr0 = shift * x0 - rhs_ret[v, g, 0]
            rr1 = shift * x1 - rhs_ret[v, g, 1]
            for p in range(rt_ptr[g], rt_ptr[g + 1]):
                c = rt_col[p]
                val = rt_val[p]
                rr0 += val * x[c, 0]
                rr1 += val * x[c, 1]
            for p in range(tr_ptr[g], tr_ptr[g + 1]):
                c = tr_col[p]
                val = tr_val[p]
                rr0 += val * y[c, 0]
                rr1 += val * y[c, 1]
            def_sq += rr0.real*rr0.real + rr0.imag*rr0.imag + rr1.real*rr1.real + rr1.imag*rr1.imag
        denom = np.sqrt(mat_norm_sq) * np.sqrt(sol_norm_sq) + drive_norms[v]
        if denom < 1e-300:
            denom = 1e-300
        r = np.sqrt(def_sq) / denom
        if not math.isfinite(r):
            return avg, 1.0
        if r > local_res:
            local_res = r
    return avg, local_res


@njit(cache=True, parallel=True)
def _solve_tridiag_sweep(
    d0, l_compact, u_compact, starts, sizes, optical, opt_dopp, readout,
    s_blk, s_li, s_lj, s_o, s_val,
    tr_ptr, tr_col, tr_val, to_ptr, to_col, to_val, rt_ptr, rt_col, rt_val,
    off_diag_norm_sq, ret_diag, rhs_ret, rhs_opt, drive_norms,
    deff, freq_scale, weights, frequencies, return_velocity_chi,
):
    count = len(frequencies)
    nv = len(weights)
    avg = np.empty((count, 2, 2), np.complex128)
    raw = np.empty((count if return_velocity_chi else 0, nv, 2, 2), np.complex128)
    residuals = np.empty(count, np.float64)
    dummy_raw = np.empty((1, 2, 2), np.complex128)
    for i in prange(count):
        raw_row = raw[i] if return_velocity_chi else dummy_raw
        val, res = _solve_tridiag_freq(
            frequencies[i],
            d0, l_compact, u_compact, starts, sizes, optical, opt_dopp, readout,
            s_blk, s_li, s_lj, s_o, s_val,
            tr_ptr, tr_col, tr_val, to_ptr, to_col, to_val, rt_ptr, rt_col, rt_val,
            off_diag_norm_sq, ret_diag, rhs_ret, rhs_opt, drive_norms,
            deff, freq_scale, weights, raw_row, return_velocity_chi,
        )
        avg[i] = val
        residuals[i] = res
    return avg, raw, residuals


@njit(cache=True)
def _solve_tridiag_serial(
    d0, l_compact, u_compact, starts, sizes, optical, opt_dopp, readout,
    s_blk, s_li, s_lj, s_o, s_val,
    tr_ptr, tr_col, tr_val, to_ptr, to_col, to_val, rt_ptr, rt_col, rt_val,
    off_diag_norm_sq, ret_diag, rhs_ret, rhs_opt, drive_norms,
    deff, freq_scale, weights, frequencies, return_velocity_chi,
):
    count = len(frequencies)
    nv = len(weights)
    avg = np.empty((count, 2, 2), np.complex128)
    raw = np.empty((count if return_velocity_chi else 0, nv, 2, 2), np.complex128)
    residuals = np.empty(count, np.float64)
    dummy_raw = np.empty((1, 2, 2), np.complex128)
    for i in range(count):
        raw_row = raw[i] if return_velocity_chi else dummy_raw
        val, res = _solve_tridiag_freq(
            frequencies[i],
            d0, l_compact, u_compact, starts, sizes, optical, opt_dopp, readout,
            s_blk, s_li, s_lj, s_o, s_val,
            tr_ptr, tr_col, tr_val, to_ptr, to_col, to_val, rt_ptr, rt_col, rt_val,
            off_diag_norm_sq, ret_diag, rhs_ret, rhs_opt, drive_norms,
            deff, freq_scale, weights, raw_row, return_velocity_chi,
        )
        avg[i] = val
        residuals[i] = res
    return avg, raw, residuals


@njit(cache=True)
def _solve_mirror_pump_one(
    d, r_rr, r_ro, o_or, o0, od, trace_ret, ret_cols, opt_cols, out_row,
):
    nr = len(ret_cols)
    no = len(opt_cols)
    nb = no // 2
    w = np.empty((no, nr), np.float64)
    for b in range(nb):
        a00 = o0[b, 0, 0] - d * od[b, 0, 0]
        a01 = o0[b, 0, 1] - d * od[b, 0, 1]
        a10 = o0[b, 1, 0] - d * od[b, 1, 0]
        a11 = o0[b, 1, 1] - d * od[b, 1, 1]
        det = a00 * a11 - a01 * a10
        if not math.isfinite(det) or det == 0.0:
            return False
        inv_det = 1.0 / det
        r0 = 2 * b
        r1 = r0 + 1
        for j in range(nr):
            c0 = o_or[r0, j]
            c1 = o_or[r1, j]
            w[r0, j] = (a11 * c0 - a01 * c1) * inv_det
            w[r1, j] = (-a10 * c0 + a00 * c1) * inv_det

    schur = np.empty((nr, nr), np.float64)
    for i in range(nr):
        for j in range(nr):
            acc = 0.0
            for k in range(no):
                acc += r_ro[i, k] * w[k, j]
            schur[i, j] = r_rr[i, j] - acc
    for j in range(nr):
        schur[0, j] = trace_ret[j]

    rhs = np.empty((nr, 1), np.float64)
    rhs[0, 0] = 1.0
    for i in range(1, nr):
        rhs[i, 0] = 0.0
    for i in range(nr):
        mx = 0.0
        for j in range(nr):
            av = abs(schur[i, j])
            if av > mx:
                mx = av
        if not math.isfinite(mx) or mx == 0.0:
            return False
        inv_mx = 1.0 / mx
        for j in range(nr):
            schur[i, j] *= inv_mx
        rhs[i, 0] *= inv_mx

    piv = np.empty(nr, np.int64)
    if _lu_factor(schur, piv) != _LU_OK or _lu_solve(schur, piv, rhs) != _LU_OK:
        return False

    for j in range(nr):
        out_row[ret_cols[j]] = rhs[j, 0]
    for o in range(no):
        acc = 0.0
        for j in range(nr):
            acc += w[o, j] * rhs[j, 0]
        out_row[opt_cols[o]] = -acc
    return True


@njit(cache=True, parallel=True)
def solve_mirror_pump_eliminated(
    r_rr, r_ro, o_or, o0, od, trace_ret, ret_cols, opt_cols, deff,
):
    """Solve 44-dim mirror-real pump via analytical 11x(2x2) optical elimination."""
    nv = len(deff)
    nr = len(ret_cols)
    no = len(opt_cols)
    states44 = np.zeros((nv, nr + no), np.float64)
    bad = np.zeros(nv, np.int8)
    for v in prange(nv):
        if not _solve_mirror_pump_one(
            deff[v], r_rr, r_ro, o_or, o0, od, trace_ret, ret_cols, opt_cols, states44[v],
        ):
            bad[v] = 1
    return states44, bad


@njit(cache=True)
def _solve(retained, optical, to_retained, to_optical, retained_doppler,
           optical_doppler, readout, schur_indices, schur_values, off_diagonal_norm_sq,
           rhs_retained, rhs_optical, drive_norms, effective_detuning, relative_frequency):
    nv = len(effective_detuning)
    chi = np.empty((nv, 2, 2), np.complex128)
    residual = np.zeros(nv)
    n = retained.shape[0]
    no = len(optical)
    schur = np.empty_like(retained)
    scale = np.empty((n, 1))
    # Private to this detuning. BLAS outputs do not alias their inputs.
    mapped_retained = np.empty((n, rhs_retained.shape[2]), np.complex128)
    mapped_optical = np.empty((no, rhs_optical.shape[2]), np.complex128)
    retained_action = np.empty_like(mapped_retained)
    for v in range(nv):
        shift = 1j*relative_frequency[v]
        d = effective_detuning[v]
        optical_diag = optical - d*optical_doppler + shift
        inverse = 1./optical_diag
        retained_shift = -d*retained_doppler + shift
        schur[:, :] = retained
        for i in range(n):
            schur[i, i] += retained_shift[i]
        for k in range(len(schur_values)):
            i, j, o = schur_indices[k]
            schur[i, j] -= schur_values[k]*inverse[o]

        driven_optical = inverse.reshape((no, 1))*rhs_optical[v]
        np.dot(to_retained, driven_optical, mapped_retained)
        reduced_rhs = rhs_retained[v] - mapped_retained
        for i in range(n):
            scale[i, 0] = np.max(np.abs(schur[i]))
        x = np.linalg.solve(schur/scale, reduced_rhs/scale)
        np.dot(to_optical, x, mapped_optical)
        y = driven_optical - inverse.reshape((no, 1))*mapped_optical
        chi[v] = 2.*(readout @ y)

        # Measure backward error in the original paired block.
        np.dot(retained, x, retained_action)
        np.dot(to_retained, y, mapped_retained)
        r_retained = retained_action + retained_shift.reshape((n, 1))*x + mapped_retained - rhs_retained[v]
        r_optical = mapped_optical + optical_diag.reshape((no, 1))*y - rhs_optical[v]
        matrix_norm_sq = off_diagonal_norm_sq + np.sum(np.abs(optical_diag)**2)
        for i in range(n):
            matrix_norm_sq += abs(retained[i, i] + retained_shift[i])**2
        solution_norm = np.sqrt(np.sum(np.abs(x)**2) + np.sum(np.abs(y)**2))
        drive_norm = drive_norms[v]
        defect = np.sqrt(np.sum(np.abs(r_retained)**2) + np.sum(np.abs(r_optical)**2))
        residual[v] = defect/max(np.sqrt(matrix_norm_sq)*solution_norm+drive_norm, 1e-300)
    return chi, residual


@njit(cache=True, parallel=True)
def _solve_sweep(retained, optical, to_retained, to_optical, retained_doppler,
                 optical_doppler, readout, schur_indices, schur_values, off_diagonal_norm_sq,
                 rhs_retained, rhs_optical, drive_norms, effective_detuning, frequency_scale, weights,
                 frequencies, return_velocity_chi):
    count = len(frequencies)
    avg = np.zeros((count, 2, 2), np.complex128)
    raw = np.empty((count if return_velocity_chi else 0, len(weights), 2, 2), np.complex128)
    residual = np.zeros(count)
    for i in prange(count):
        chi, defect = _solve(retained, optical, to_retained, to_optical, retained_doppler,
                            optical_doppler, readout, schur_indices, schur_values,
                            off_diagonal_norm_sq, rhs_retained, rhs_optical, drive_norms, effective_detuning,
                            frequencies[i]*frequency_scale)
        for v in range(len(weights)):
            avg[i] += weights[v]*chi[v]
        if return_velocity_chi:
            raw[i] = chi
        residual[i] = np.max(defect)
    return avg, raw, np.max(residual)


def evaluate(blocks, rhs_retained, rhs_optical, effective_detuning, frequency_scale,
             weights, frequencies, return_velocity_chi, *, short_sweeps=False):
    drive_norms = _original_drive_norms(rhs_retained, rhs_optical)
    args = (blocks.retained, blocks.optical, blocks.to_retained, blocks.to_optical,
            blocks.retained_doppler, blocks.optical_doppler, blocks.readout, blocks.schur_indices,
            blocks.schur_values, blocks.off_diagonal_norm_sq, rhs_retained, rhs_optical, drive_norms,
            effective_detuning)
    flat = frequencies.ravel()
    # Avoid scheduling overhead on cursor and short diagnostic queries.
    # Visual refinement visits fewer detunings but still covers the full
    # Maxwell distribution. Keep small diagnostics and single points serial.
    threshold = 4 if short_sweeps and len(weights) >= 512 else 32
    if NUMBA_AVAILABLE and blocks.tridiagonal is not None:
        plan = blocks.tridiagonal
        rhs_ret_p = np.ascontiguousarray(rhs_retained[:, plan.perm, :])
        tri_args = (
            plan.d0, plan.l_compact, plan.u_compact, plan.starts, plan.sizes,
            blocks.optical, blocks.optical_doppler, blocks.readout,
            plan.s_blk, plan.s_li, plan.s_lj, plan.s_o, plan.s_val,
            plan.tr_ptr, plan.tr_col, plan.tr_val,
            plan.to_ptr, plan.to_col, plan.to_val,
            plan.rt_ptr, plan.rt_col, plan.rt_val,
            blocks.off_diagonal_norm_sq, plan.ret_diag, rhs_ret_p, rhs_optical, drive_norms,
            effective_detuning, frequency_scale, weights, flat, return_velocity_chi,
        )
        runner = _solve_tridiag_sweep if flat.size >= threshold else _solve_tridiag_serial
        output, raw_arr, row_residuals = runner(*tri_args)
        raw = raw_arr if return_velocity_chi else None
        residual = 0.
        for i in range(len(flat)):
            row_res = float(row_residuals[i])
            if (not np.isfinite(row_res) or row_res > _FALLBACK_RESIDUAL_LIMIT
                    or not np.isfinite(output[i]).all()):
                values, defect = _solve(*args, flat[i]*frequency_scale)
                output[i] = np.einsum("vij,v->ij", values, weights)
                row_res = float(np.max(defect))
                if raw is not None:
                    raw[i] = values
            residual = max(residual, row_res)
    elif NUMBA_AVAILABLE and flat.size >= threshold:
        output, raw, residual = _solve_sweep(
            *args, frequency_scale, weights, flat, return_velocity_chi)
    else:
        output = np.empty((len(flat), 2, 2), complex)
        raw = (np.empty((len(flat), len(weights), 2, 2), complex)
               if return_velocity_chi else None)
        residual = 0.
        for i, frequency in enumerate(flat):
            values, defect = _solve(*args, frequency*frequency_scale)
            output[i] = np.einsum("vij,v->ij", values, weights)
            residual = max(residual, float(np.max(defect)))
            if raw is not None:
                raw[i] = values
    return (output.reshape(frequencies.shape+(2, 2)),
            raw.reshape(frequencies.shape+(len(weights), 2, 2)) if return_velocity_chi else None,
            float(residual))
