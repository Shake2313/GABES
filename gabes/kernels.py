"""
Numba-compiled solve kernels (optional fast path).

The hot FLOPs of every GABES scheme flow through a handful of batched
tiny-matrix linear solves (M = n_levels² ≤ ~36 for the dense-batch schemes).
At that size the per-call LAPACK overhead dominates `np.linalg.solve`, the
NumPy expression tree allocates large (batch, M, M) temporaries, and the GIL
serialises everything around the solve. These kernels fuse the whole
per-grid-point pipeline (assemble → factor → solve → contract) into one
GIL-free parallel loop with hand-rolled complex LU.

Numba is an optional dependency: if it is missing (or GABES_DISABLE_NUMBA is
set) callers fall back to the NumPy path, so results never depend on it being
installed — only the speed does.

Numerical compatibility: the LU uses LAPACK's zgetf2 pivot rule
(max |Re| + |Im|) and the same right-looking update order, so pivot choices
match `np.linalg.solve` and results agree to ~1e-13 relative (well inside the
1e-9 regression tolerance).
"""
import cmath
import math

import numpy as np

from ._lazy_numba import (NUMBA_AVAILABLE, njit, numpy_only, numpy_only_active,
                          prange, register_jitable)
from . import core                                      # hermitian_basis (real frame)

_LU_OK = 0
_LU_SINGULAR = 1
_LU_NONFINITE = 2


def _check_lu_batch(kernel, failures, **axes):
    """Report the first failed point in input order, independent of worker scheduling."""
    rows = np.flatnonzero(failures[:, 0])
    if rows.size:
        i = int(rows[0])
        status, j, harmonic = map(int, failures[i])
        indices = (i, j)
        points = ", ".join(f"{name}[{index}]={axis[index]}"
                           for (name, axis), index in zip(axes.items(), indices))
        reason = "singular (zero pivot)" if status == _LU_SINGULAR else "non-finite matrix or solution"
        stage = f", harmonic={harmonic}" if harmonic else ""
        raise np.linalg.LinAlgError(f"{kernel}: {reason} at {points}{stage}")


def available():
    """True if the compiled fast path can be used."""
    return bool(NUMBA_AVAILABLE)


@njit(cache=True)
def _lu_factor(A, piv):
    """In-place LU with partial pivoting (LAPACK zgetf2 conventions).

    Pivot magnitude is |Re|+|Im| (LAPACK's cabs1) so pivot choices — and hence
    rounding — track `np.linalg.solve` on the same matrix.
    """
    n = A.shape[0]
    for k in range(n):
        p = k
        amax = abs(A[k, k].real) + abs(A[k, k].imag)
        for i in range(k + 1, n):
            a = abs(A[i, k].real) + abs(A[i, k].imag)
            if a > amax:
                amax = a
                p = i
        piv[k] = p
        if p != k:
            for j in range(n):
                tmp = A[k, j]
                A[k, j] = A[p, j]
                A[p, j] = tmp
        pivot = A[k, k]
        if not (math.isfinite(pivot.real) and math.isfinite(pivot.imag)):
            return _LU_NONFINITE
        if pivot == 0.0:
            return _LU_SINGULAR
        inv = 1.0 / pivot
        for i in range(k + 1, n):
            lik = A[i, k] * inv
            A[i, k] = lik
            for j in range(k + 1, n):
                A[i, j] -= lik * A[k, j]
    return _LU_OK


@njit(cache=True)
def _lu_solve(A, piv, B):
    """Solve A X = B in place for B (M, K) using real or complex factors."""
    n = A.shape[0]
    K = B.shape[1]
    for k in range(n):
        p = piv[k]
        if p != k:
            for j in range(K):
                tmp = B[k, j]
                B[k, j] = B[p, j]
                B[p, j] = tmp
    for i in range(1, n):                       # L y = P b (unit lower)
        for k in range(i):
            lik = A[i, k]
            for j in range(K):
                B[i, j] -= lik * B[k, j]
    for i in range(n - 1, -1, -1):              # U x = y
        for k in range(i + 1, n):
            uik = A[i, k]
            for j in range(K):
                B[i, j] -= uik * B[k, j]
        inv = 1.0 / A[i, i]
        for j in range(K):
            B[i, j] *= inv
            value = B[i, j]
            if not (math.isfinite(value.real) and math.isfinite(value.imag)):
                return _LU_NONFINITE
    return _LU_OK


_lu_solve_real = _lu_solve  # Compatibility name. Numba specializes on dtype.


@njit(cache=True)
def _lu_factor_real(A, piv):
    """Real in-place LU with partial pivoting (LAPACK dgetf2 conventions).

    The real-arithmetic twin of `_lu_factor`, used by the steady-state kernels
    that run in the Hermitian-generator basis (`core.hermitian_basis`), where the
    Liouvillian is real. Pivot magnitude is |A| (LAPACK's idamax) so pivots — and
    rounding — track `np.linalg.solve` on the same real matrix.
    """
    n = A.shape[0]
    for k in range(n):
        p = k
        amax = abs(A[k, k])
        for i in range(k + 1, n):
            a = abs(A[i, k])
            if a > amax:
                amax = a
                p = i
        piv[k] = p
        if p != k:
            for j in range(n):
                tmp = A[k, j]
                A[k, j] = A[p, j]
                A[p, j] = tmp
        pivot = A[k, k]
        if not (math.isfinite(pivot.real) and math.isfinite(pivot.imag)):
            return _LU_NONFINITE
        if pivot == 0.0:
            return _LU_SINGULAR
        inv = 1.0 / pivot
        for i in range(k + 1, n):
            lik = A[i, k] * inv
            A[i, k] = lik
            for j in range(k + 1, n):
                A[i, j] -= lik * A[k, j]
    return _LU_OK


def floquet_chi_grid(L0_base, C_delta, S_v, Cp, Cm, delta_axis, deff_axis,
                     omega_hf, branch, w_probe, w_conj, n_levels, n_f=1):
    """Finite-Floquet grid with an exact, guarded Hermitian-basis reduction.

    The physical affine coefficients must preserve Hermiticity and the two
    couplings must be adjoint partners. Check these identities in raw vec
    coordinates, without a tolerance that could discard a physical term.
    Otherwise retain the general two-chain solver, including complex axes.

    This changes neither n_f nor the velocity/detuning grid. The full adjacent-
    order convergence audit in the caller remains independent and unchanged.
    """
    M = n_levels * n_levels
    perm = core._transpose_perm(n_levels)
    coefficients = tuple(np.asarray(a) for a in (L0_base, C_delta, S_v))
    cp, cm = np.asarray(Cp), np.asarray(Cm)
    real_axes = all(np.isrealobj(a) and np.isfinite(a).all()
                    for a in (delta_axis, deff_axis, omega_hf, branch))
    symmetric = (real_axes and all(a.shape == (M, M) and np.isfinite(a).all()
        and np.array_equal(a, a.conj()[perm][:, perm]) for a in coefficients)
        and cp.shape == cm.shape == (M, M) and np.isfinite(cp).all()
        and np.array_equal(cm, cp.conj()[perm][:, perm]))
    if not symmetric:
        probe, conjugate, failures = _floquet_chi_grid_general(
            L0_base, C_delta, S_v, Cp, Cm, delta_axis, deff_axis,
            omega_hf, branch, w_probe, w_conj, n_levels, n_f)
        _check_lu_batch("floquet_chi_grid_general", failures, delta=delta_axis, deff=deff_axis)
        return probe, conjugate

    U = core.hermitian_basis(n_levels)
    Uh = U.conj().T
    # The checked raw identities imply real coefficients in this basis;
    # imaginary transform roundoff is not a physical approximation.
    real_coefficients = [np.ascontiguousarray(core.to_real_liouvillian(a, n_levels))
                         for a in coefficients]
    probe, conjugate, failures = _floquet_chi_grid_hermitian(
        *real_coefficients, np.ascontiguousarray(Uh @ cp @ U),
        np.ascontiguousarray(delta_axis, dtype=np.float64),
        np.ascontiguousarray(deff_axis, dtype=np.float64),
        float(omega_hf), float(branch),
        np.ascontiguousarray(np.asarray(w_probe) @ U),
        np.ascontiguousarray(np.asarray(w_conj) @ U), n_levels, n_f)
    _check_lu_batch("floquet_chi_grid_hermitian", failures, delta=delta_axis, deff=deff_axis)
    return probe, conjugate


@njit(native="floquet_chi_grid_hermitian", cache=True, parallel=True)
def _floquet_chi_grid_hermitian(L0_base, C_delta, S_v, Cp, delta_axis,
                               deff_axis, omega_hf, branch, w_probe, w_conj,
                               n_levels, n_f):
    """One complex harmonic chain and one real trace-one solve per grid point."""
    if n_f < 1:
        raise ValueError("n_f must be at least 1")
    M = n_levels * n_levels
    probe = np.empty((delta_axis.size, deff_axis.size), np.complex128)
    conjugate = np.empty_like(probe)
    failures = np.zeros((delta_axis.size, 3), np.int64)
    for i in prange(delta_axis.size):
        delta = delta_axis[i]
        ob = omega_hf + branch * delta
        L = np.empty((M, M), np.float64)
        A = np.empty((M, M), np.complex128)
        R = np.empty((M, M), np.complex128)
        rhs_matrix = np.empty((M, M), np.complex128)
        Aeff = np.empty((M, M), np.float64)
        rhs = np.empty((M, 1), np.float64)
        piv = np.empty(M, np.int64)
        for j in range(deff_axis.size):
            for r in range(M):
                for col in range(M):
                    L[r, col] = (L0_base[r, col] + delta*C_delta[r, col]
                                 - deff_axis[j]*S_v[r, col])

            # MATHEMATICALLY EXACT for every symmetric finite cutoff: with
            # real L and C-=C+*, induction from R_(nf+1)=Q_(-nf-1)=0 gives
            # Q_(-h)=R_h*. No negative-chain LU adds rigor under this guard.
            # Proof + independent two-chain/dense tests: docs/ultra_performance.md.
            for harmonic in range(n_f, 0, -1):
                for r in range(M):
                    for col in range(M):
                        value = L[r, col] + 0j
                        if r == col:
                            value += 1j*harmonic*ob
                        if harmonic < n_f:
                            for k in range(M):
                                value += np.conj(Cp[r, k])*R[k, col]
                        A[r, col] = value
                        rhs_matrix[r, col] = Cp[r, col]
                status = _lu_factor(A, piv)
                if status == _LU_OK:
                    status = _lu_solve(A, piv, rhs_matrix)
                if status != _LU_OK:
                    failures[i, 0] = status
                    failures[i, 1], failures[i, 2] = j, harmonic
                    break
                for r in range(M):
                    for col in range(M):
                        R[r, col] = -rhs_matrix[r, col]

            if failures[i, 0] != _LU_OK:
                break

            # L_eff = L + C+ R1* + C- R1 = L + 2 Re(C- R1).
            # The first n Hermitian basis vectors are population projectors,
            # so replacing row 0 by their sum is the same trace constraint.
            for r in range(M):
                for col in range(M):
                    feedback = 0.0
                    for k in range(M):
                        feedback += (Cp[r, k].real*R[k, col].real
                                     + Cp[r, k].imag*R[k, col].imag)
                    Aeff[r, col] = L[r, col] + 2.0*feedback
            for col in range(M):
                Aeff[0, col] = 1.0 if col < n_levels else 0.0
            for r in range(M):
                rhs[r, 0] = 0.0
            rhs[0, 0] = 1.0
            status = _lu_factor_real(Aeff, piv)
            if status == _LU_OK:
                status = _lu_solve(Aeff, piv, rhs)
            if status != _LU_OK:
                failures[i, 0] = status
                failures[i, 1], failures[i, 2] = j, 0
                break

            probe_value = 0.0 + 0.0j
            conj_value = 0.0 + 0.0j
            for r in range(M):
                probe_value += w_probe[r]*rhs[r, 0]
                rho1 = 0.0 + 0.0j
                for k in range(M):
                    rho1 += R[r, k]*rhs[k, 0]
                conj_value += w_conj[r]*rho1
            probe[i, j] = probe_value
            conjugate[i, j] = conj_value
    return probe, conjugate, failures


@njit(cache=True, parallel=True)
def _floquet_chi_grid_general(L0_base, C_delta, S_v, Cp, Cm, delta_axis, deff_axis,
                              omega_hf, branch, w_probe, w_conj, n_levels, n_f=1):
    """
    Fused finite-Floquet FWM χ-bar grid for ``-n_f,...,+n_f``.

    Equivalent to the `chi_matrix_table` δ-loop over `core.floquet_solve`,
    using the affine structure of the Hamiltonian:

        L0(δ, Δ_eff) = L0_base + δ·C_delta − Δ_eff·S_v
        Ω_beat(δ)    = omega_hf + branch·δ

    Positive and negative chains are eliminated by the same block continued
    fraction as :func:`gabes.core.floquet_solve_truncated`.  The implementation
    keeps only ``2*n_f`` M-by-M recurrence blocks and never assembles the dense
    extended Liouvillian.  After solving the trace-one zero harmonic it backs
    out rho_(+1) and contracts the two requested polarizations:

        chi_probe[i, j] = Σ_k w_probe[k]·ρ₀[k]
        chi_conj[i, j]  = Σ_k w_conj[k]·ρ₊₁[k]

    Workspaces are hoisted per delta row (one prange task), so the inner
    Delta_eff loop runs allocation-free. ``n_f=1`` remains API-compatible with
    the former three-mode kernel.
    """
    if n_f < 1:
        raise ValueError("n_f must be at least 1")
    n_d = delta_axis.size
    n_de = deff_axis.size
    M = n_levels * n_levels
    chi_probe = np.empty((n_d, n_de), np.complex128)
    chi_conj = np.empty((n_d, n_de), np.complex128)
    failures = np.zeros((n_d, 3), np.int64)

    for i in prange(n_d):
        delta = delta_axis[i]
        ob = omega_hf + branch * delta
        A = np.empty((M, M), np.complex128)
        Aeff = np.empty((M, M), np.complex128)
        rhs_matrix = np.empty((M, M), np.complex128)
        Rchain = np.empty((n_f, M, M), np.complex128)
        Qchain = np.empty((n_f, M, M), np.complex128)
        rhs = np.empty((M, 1), np.complex128)
        rho1 = np.empty(M, np.complex128)
        piv = np.empty(M, np.int64)

        for j in range(n_de):
            deff = deff_axis[j]
            for r in range(M):
                for c in range(M):
                    l0 = L0_base[r, c] + delta * C_delta[r, c] - deff * S_v[r, c]
                    Aeff[r, c] = l0

            # Positive chain: R_h maps rho_(h-1) -> rho_h.
            for harmonic in range(n_f, 0, -1):
                idx = harmonic - 1
                for r in range(M):
                    for c in range(M):
                        value = (L0_base[r, c] + delta * C_delta[r, c]
                                 - deff * S_v[r, c])
                        if r == c:
                            value += 1j * harmonic * ob
                        if harmonic < n_f:
                            feedback = 0.0 + 0.0j
                            for k in range(M):
                                feedback += Cm[r, k] * Rchain[idx + 1, k, c]
                            value += feedback
                        A[r, c] = value
                        rhs_matrix[r, c] = Cp[r, c]
                status = _lu_factor(A, piv)
                if status == _LU_OK:
                    status = _lu_solve(A, piv, rhs_matrix)
                if status != _LU_OK:
                    failures[i, 0] = status
                    failures[i, 1], failures[i, 2] = j, harmonic
                    break
                for r in range(M):
                    for c in range(M):
                        Rchain[idx, r, c] = -rhs_matrix[r, c]

            if failures[i, 0] != _LU_OK:
                break

            # Negative chain: Q_h maps rho_(h+1) -> rho_h.
            for harmonic in range(-n_f, 0):
                idx = harmonic + n_f
                for r in range(M):
                    for c in range(M):
                        value = (L0_base[r, c] + delta * C_delta[r, c]
                                 - deff * S_v[r, c])
                        if r == c:
                            value += 1j * harmonic * ob
                        if harmonic > -n_f:
                            feedback = 0.0 + 0.0j
                            for k in range(M):
                                feedback += Cp[r, k] * Qchain[idx - 1, k, c]
                            value += feedback
                        A[r, c] = value
                        rhs_matrix[r, c] = Cm[r, c]
                status = _lu_factor(A, piv)
                if status == _LU_OK:
                    status = _lu_solve(A, piv, rhs_matrix)
                if status != _LU_OK:
                    failures[i, 0] = status
                    failures[i, 1], failures[i, 2] = j, harmonic
                    break
                for r in range(M):
                    for c in range(M):
                        Qchain[idx, r, c] = -rhs_matrix[r, c]

            if failures[i, 0] != _LU_OK:
                break

            # Effective zero-harmonic block L0 + Cp Q_-1 + Cm R_+1.
            for r in range(M):
                for c in range(M):
                    feedback = 0.0 + 0.0j
                    for k in range(M):
                        feedback += (Cp[r, k] * Qchain[n_f - 1, k, c]
                                     + Cm[r, k] * Rchain[0, k, c])
                    Aeff[r, c] += feedback

            for c in range(M):                      # trace-normalisation row 0
                Aeff[0, c] = 0.0
            for s in range(n_levels):
                Aeff[0, s * n_levels + s] = 1.0
            for r in range(M):
                rhs[r, 0] = 0.0
            rhs[0, 0] = 1.0

            status = _lu_factor(Aeff, piv)
            if status == _LU_OK:
                status = _lu_solve(Aeff, piv, rhs)
            if status != _LU_OK:
                failures[i, 0] = status
                failures[i, 1], failures[i, 2] = j, 0
                break

            for r in range(M):                      # rho_+1 = R_1 rho_0
                acc = 0.0 + 0.0j
                for k in range(M):
                    acc += Rchain[0, r, k] * rhs[k, 0]
                rho1[r] = acc

            cp_acc = 0.0 + 0.0j
            cc_acc = 0.0 + 0.0j
            for k in range(M):
                cp_acc += w_probe[k] * rhs[k, 0]
                cc_acc += w_conj[k] * rho1[k]
            chi_probe[i, j] = cp_acc
            chi_conj[i, j] = cc_acc

    return chi_probe, chi_conj, failures


@njit(cache=True, parallel=True)
def _magneto_buffer_grid_real(L0_all, deff, S_v, n_levels):
    """Real-frame single-region magneto (B, v) grid; see `magneto_buffer_grid`.

    Inputs are real (Hermitian-generator basis); the trace row is Σ_{s<n} r_s = 1.
    Returns the real coordinate vectors r, shape (nB, nv, M).
    """
    nB = L0_all.shape[0]
    nv = deff.size
    M = n_levels * n_levels
    out = np.empty((nB, nv, M), np.float64)
    failures = np.zeros((nB, 3), np.int64)
    for b in prange(nB):
        A = np.empty((M, M), np.float64)
        rhs = np.empty((M, 1), np.float64)
        piv = np.empty(M, np.int64)
        for j in range(nv):
            d = deff[j]
            for r in range(M):
                for c in range(M):
                    A[r, c] = L0_all[b, r, c] - d * S_v[r, c]
            for c in range(M):
                A[0, c] = 0.0
            for s in range(n_levels):
                A[0, s] = 1.0
            for r in range(M):
                rhs[r, 0] = 0.0
            rhs[0, 0] = 1.0
            status = _lu_factor_real(A, piv)
            if status == _LU_OK:
                status = _lu_solve(A, piv, rhs)
            if status != _LU_OK:
                failures[b, 0] = status
                failures[b, 1], failures[b, 2] = j, 0
                break
            for r in range(M):
                out[b, j, r] = rhs[r, 0]
    return out, failures


def magneto_buffer_grid(L0_all, deff, S_v, n_levels):
    """
    Single-region magneto steady state over the (B, v) grid (the buffer-cell
    path). Mirrors `core.steady_state_from_liouvillian` on
    A = L0_all[b] − deff[j]·S_v with the trace row replaced, parallel over B.

    L0_all and S_v are Hermiticity-preserving, so they are changed once into the
    real Hermitian-generator basis (`core.hermitian_basis`) and the (B × v) grid
    is solved in real arithmetic (~2–4× fewer flops); ρ is reconstructed as
    vec(ρ) = U·r. Returns ρ as (nB, nv, n_levels, n_levels).
    """
    nB = L0_all.shape[0]
    nv = int(np.asarray(deff).size)
    U = core.hermitian_basis(n_levels)
    L0_r = np.ascontiguousarray(core.to_real_liouvillian(L0_all, n_levels))  # batched BLAS
    S_vr = np.ascontiguousarray(core.to_real_liouvillian(S_v, n_levels))
    r, failures = _magneto_buffer_grid_real(
        L0_r, np.ascontiguousarray(deff, dtype=np.float64), S_vr, n_levels)
    _check_lu_batch("magneto_buffer_grid", failures, field_row=range(nB), deff=deff)
    rho_vec = r @ U.T                                       # real r → complex vec(ρ)
    return rho_vec.reshape(nB, nv, n_levels, n_levels)


@njit(cache=True, parallel=True)
def _magneto_two_region_grid_real(L_light0, L_dark0, deff, S_v,
                                  gamma_out, gamma_in, n_levels):
    """Real-frame two-region magneto (B, v) grid; see `magneto_two_region_grid`.

    Inputs are real (each n-level block in the Hermitian-generator basis); the γ
    exchange is ∝ I (basis-invariant) and the trace row is the two-region
    population sum Σ_{s<n} (r_light[s] + r_dark[s]) = 1. Returns the real
    light-block coordinate vectors, shape (nB, nv, M).
    """
    nB = L_light0.shape[0]
    nv = deff.size
    M = n_levels * n_levels
    M2 = 2 * M
    out = np.empty((nB, nv, M), np.float64)
    failures = np.zeros((nB, 3), np.int64)
    for b in prange(nB):
        A = np.zeros((M2, M2), np.float64)           # reused across the v loop
        rhs = np.zeros((M2, 1), np.float64)
        piv = np.empty(M2, np.int64)
        for j in range(nv):
            d = deff[j]
            for r in range(M):
                for c in range(M):
                    A[r, c] = L_light0[b, r, c] - d * S_v[r, c]
                    A[r, M + c] = 0.0
                    A[M + r, c] = 0.0
                    A[M + r, M + c] = L_dark0[b, r, c]
                A[r, r] -= gamma_out
                A[r, M + r] += gamma_in
                A[M + r, r] += gamma_out
                A[M + r, M + r] -= gamma_in
            for c in range(M2):                      # global trace row
                A[0, c] = 0.0
            for s in range(n_levels):                # populations = first n coords
                A[0, s] = 1.0
                A[0, M + s] = 1.0
            for r in range(M2):                      # reset RHS (solved in place)
                rhs[r, 0] = 0.0
            rhs[0, 0] = 1.0
            status = _lu_factor_real(A, piv)
            if status == _LU_OK:
                status = _lu_solve(A, piv, rhs)
            if status != _LU_OK:
                failures[b, 0] = status
                failures[b, 1], failures[b, 2] = j, 0
                break
            for r in range(M):                       # light block only
                out[b, j, r] = rhs[r, 0]
    return out, failures


def magneto_two_region_grid(L_light0, L_dark0, deff, S_v,
                            gamma_out, gamma_in, n_levels):
    """
    Two-region (light/dark) magneto steady state over the (B, v) grid (the
    paraffin-cell path). Builds the 2M×2M exchange system

        [ L_light − Δ_eff·S_v − γ_out·I        γ_in·I            ]
        [        γ_out·I                  L_dark − γ_in·I         ]

    (only the light block carries the optical Δ_eff shift), replaces the global
    trace row with the two-region population sum, solves, and returns the in-beam
    light block ρ_light as (nB, nv, n_levels, n_levels).

    The hot path: at 2M up to ~200 the (nB,nv,2M,2M) solve dominates. Each block
    is Hermiticity-preserving and the γ exchange is ∝ I (basis-invariant), so the
    system is changed once into the real Hermitian-generator basis
    (`core.hermitian_basis`) and solved in real arithmetic (~2–4× fewer flops,
    half the memory); ρ_light is reconstructed as vec(ρ) = U·r_light. Pin BLAS to
    one thread around the call so the prange threads don't oversubscribe.
    """
    nB = L_light0.shape[0]
    nv = int(np.asarray(deff).size)
    U = core.hermitian_basis(n_levels)
    L_light_r = np.ascontiguousarray(core.to_real_liouvillian(L_light0, n_levels))
    L_dark_r = np.ascontiguousarray(core.to_real_liouvillian(L_dark0, n_levels))
    S_vr = np.ascontiguousarray(core.to_real_liouvillian(S_v, n_levels))
    r, failures = _magneto_two_region_grid_real(
        L_light_r, L_dark_r, np.ascontiguousarray(deff, dtype=np.float64),
        S_vr, float(gamma_out), float(gamma_in), n_levels)
    _check_lu_batch("magneto_two_region_grid", failures, field_row=range(nB), deff=deff)
    rho_vec = r @ U.T                                              # real → vec(ρ)
    return rho_vec.reshape(nB, nv, n_levels, n_levels)


@njit(cache=True, parallel=True)
def _affine_scan_chi_real(base, A_coef, B_coef, scan, kv, weights, w_coh, n_levels):
    """Real-arithmetic core of `affine_scan_chi` (see it for the physics).

    `base, A_coef, B_coef` are the REAL Hermitian-generator-basis coefficient
    matrices; `w_coh` (complex, length M) reconstructs the target coherence from
    the real coordinate vector r as ρ[coh] = Σ_a w_coh[a]·r_a. The trace row is
    Σ_{s<n} r_s = 1 (populations are the first n real coordinates).
    """
    ns = scan.size
    nv = kv.size
    M = n_levels * n_levels
    out = np.empty(ns, np.complex128)
    failures = np.zeros((ns, 3), np.int64)
    for i in prange(ns):
        s = scan[i]
        A = np.empty((M, M), np.float64)
        rhs = np.empty((M, 1), np.float64)
        piv = np.empty(M, np.int64)
        acc = 0.0 + 0.0j
        for j in range(nv):
            kvj = kv[j]
            for r in range(M):
                for c in range(M):
                    A[r, c] = base[r, c] + s * A_coef[r, c] + kvj * B_coef[r, c]
            for c in range(M):
                A[0, c] = 0.0
            for st in range(n_levels):
                A[0, st] = 1.0                  # trace: populations = first n coords
            for r in range(M):
                rhs[r, 0] = 0.0
            rhs[0, 0] = 1.0
            status = _lu_factor_real(A, piv)
            if status == _LU_OK:
                status = _lu_solve(A, piv, rhs)
            if status != _LU_OK:
                failures[i, 0] = status
                failures[i, 1], failures[i, 2] = j, 0
                break
            coh = 0.0 + 0.0j
            for a in range(M):
                coh += w_coh[a] * rhs[a, 0]
            acc += weights[j] * coh
        out[i] = acc
    return out, failures


def affine_scan_chi(base, A_coef, B_coef, scan, kv, weights, coh_idx, n_levels):
    """
    One probe coherence χ̄(scan) = Σ_v weights[v]·ρ[coh] / (caller's Ω), for a
    Hamiltonian that is affine in the scan variable s (Λ EIT/AT/CPT, Rydberg).

    The per-(s, v) Liouvillian is assembled from three constant matrices:

        L(s, kv) = base + s·A_coef + kv·B_coef

    where (computed once by the caller from two `build_liouvillian` evaluations)

        base    = L₀(s=0)                          [Lindblad already folded in]
        A_coef  = dL/ds − S_v                      [scan shift + two-photon term]
        B_coef  = S_v                              [optical Doppler shift, k·v]

    This collapses the scheme's Python `for s in scan` loop (rebuilding a
    Liouvillian and solving a velocity batch each step) into one parallel pass:
    prange over the scan, an allocation-free inner velocity loop, trace-row
    normalisation, hand-rolled LU, and the velocity-weighted contraction of the
    coherence at flat index `coh_idx = e·n_levels + g`.

    The three constant matrices are Hermiticity-preserving, so they are changed
    once into the real Hermitian-generator basis (`core.hermitian_basis`) and the
    whole scan is solved in real arithmetic (~2–4× fewer flops, half the memory);
    ρ[coh] is reconstructed from the row `U[coh_idx]`. Bit-for-bit the same χ̄ as
    the complex form to machine precision. Covers all three cases identically:
      Λ Doppler-on   : kv = k·v (Maxwell grid),  weights = Maxwell weights
      Λ Doppler-off  : kv = [0],                 weights = [1]
      Rydberg        : kv = [0], B_coef = S_v = 0 (no Doppler), weights = [1]
    """
    U = core.hermitian_basis(n_levels)
    base_r = np.ascontiguousarray(core.to_real_liouvillian(base, n_levels))
    A_coef_r = np.ascontiguousarray(core.to_real_liouvillian(A_coef, n_levels))
    B_coef_r = np.ascontiguousarray(core.to_real_liouvillian(B_coef, n_levels))
    w_coh = np.ascontiguousarray(U[coh_idx])
    out, failures = _affine_scan_chi_real(
        base_r, A_coef_r, B_coef_r,
        np.ascontiguousarray(scan, dtype=np.float64),
        np.ascontiguousarray(kv, dtype=np.float64),
        np.ascontiguousarray(weights, dtype=np.float64),
        w_coh, n_levels)
    _check_lu_batch("affine_scan_chi", failures, scan=scan, kv=kv)
    return out


# ---------------------------------------------------------------------------
# Pole–residue Doppler reduction (see gabes/pole_doppler.py for the algebra).
# The eigenproblem stays in LAPACK via NumPy; these stages are the O(rows·n³)
# bookkeeping around it and remain cacheable (no ctypes pointers).
# ---------------------------------------------------------------------------
def pole_schur_rows(NN0, NN1, NR0, NR1, RN0, RN1, RR0, RR1, S_RR_inv,
                    eN, eR, WR, WN, t, sparse_products=None, null_blocks=None):
    """Solve the stationary Schur block at each scan point.

    A sparse multiplication plan lists the columns that may be nonzero in
    R-N, the inverse shift and the N-space readouts, in ascending order.
    Null-space blocks list disjoint row indices of the affine system.
    """
    products = ((None,) * 6 if sparse_products is None else
                tuple(array for product in sparse_products for array in product))
    blocks = (None, None) if null_blocks is None else null_blocks
    Z, g, c0, weff, failures = _pole_schur_rows(
        NN0, NN1, NR0, NR1, RN0, RN1, RR0, RR1, S_RR_inv, eN, eR, WR, WN, t,
        *products, *blocks)
    _check_lu_batch("pole_schur_rows", failures, scan=t)
    return Z, g, c0, weff


@njit(cache=True)
def _solve_pole_null_blocks(NN0, NN1, B, t, counts, rows):
    """Apply the existing real LU to each connected component and every RHS."""
    n_rhs = B.shape[1]
    for block in range(counts.size):
        count = counts[block]
        A = np.empty((count, count), np.float64)
        rhs = np.empty((count, n_rhs), np.float64)
        piv = np.empty(count, np.int64)
        for j in range(count):
            row = rows[block, j]
            for k in range(count):
                col = rows[block, k]
                A[j, k] = NN0[row, col] + t * NN1[row, col]
            rhs[j, :] = B[row, :]
        status = _lu_factor_real(A, piv)
        if status == _LU_OK:
            status = _lu_solve(A, piv, rhs)
        if status != _LU_OK:
            return status
        for j in range(count):
            B[rows[block, j], :] = rhs[j, :]
    return _LU_OK


@njit(native="pole_schur_rows", cache=True, parallel=True)
def _pole_schur_rows(NN0, NN1, NR0, NR1, RN0, RN1, RR0, RR1, S_RR_inv,
                    eN, eR, WR, WN, t, rn_counts, rn_columns,
                    shift_counts, shift_columns, wn_counts, wn_columns,
                    block_counts, block_rows):
    """Per row: Z = S_RR⁻¹(A_RR − A_RN A_NN⁻¹ A_NR), g, readout constants.

    Returns ``Z`` (rows, nR, nR), ``g = S_RR⁻¹(A_RN y − e_R)`` (rows, nR),
    ``c0 = W_N y`` (rows, n_readouts) and ``weff = W_R − W_N A_NN⁻¹ A_NR``
    (rows, n_readouts, nR), with ``y = A_NN⁻¹ e_N``.
    """
    n_rows = t.size
    nN = NN0.shape[0]
    nR = RR0.shape[0]
    n_ro = WR.shape[0]
    Z = np.empty((n_rows, nR, nR), np.float64)
    g = np.empty((n_rows, nR), np.float64)
    c0 = np.empty((n_rows, n_ro), np.complex128)
    weff = np.empty((n_rows, n_ro, nR), np.complex128)
    failures = np.zeros((n_rows, 3), np.int64)
    for i in prange(n_rows):
        ti = t[i]
        B = np.empty((nN, nR + 1), np.float64)
        RN = np.empty((nR, nN), np.float64)
        K = np.empty((nR, nR), np.float64)
        u = np.empty(nR, np.float64)
        for a in range(nN):
            for b in range(nR):
                B[a, b] = NR0[a, b] + ti * NR1[a, b]
            B[a, nR] = eN[a]
        for a in range(nR):
            count = nN if rn_counts is None else rn_counts[a]
            for j in range(count):
                b = j if rn_columns is None else rn_columns[a, j]
                RN[a, b] = RN0[a, b] + ti * RN1[a, b]
        if block_counts is None:
            A = np.empty((nN, nN), np.float64)
            piv = np.empty(nN, np.int64)
            for a in range(nN):
                for b in range(nN):
                    A[a, b] = NN0[a, b] + ti * NN1[a, b]
            status = _lu_factor_real(A, piv)
            if status == _LU_OK:
                status = _lu_solve(A, piv, B)
        else:
            status = _solve_pole_null_blocks(NN0, NN1, B, ti, block_counts, block_rows)
        if status != _LU_OK:
            failures[i, 0] = status
            failures[i, 1], failures[i, 2] = 0, 0
            continue
        for a in range(nR):
            count = nN if rn_counts is None else rn_counts[a]
            for b in range(nR):
                acc = RR0[a, b] + ti * RR1[a, b]
                for j in range(count):
                    k = j if rn_columns is None else rn_columns[a, j]
                    acc -= RN[a, k] * B[k, b]
                K[a, b] = acc
            acc = -eR[a]
            for j in range(count):
                k = j if rn_columns is None else rn_columns[a, j]
                acc += RN[a, k] * B[k, nR]
            u[a] = acc
        for a in range(nR):
            count = nR if shift_counts is None else shift_counts[a]
            for b in range(nR):
                acc = 0.0
                for j in range(count):
                    k = j if shift_columns is None else shift_columns[a, j]
                    acc += S_RR_inv[a, k] * K[k, b]
                Z[i, a, b] = acc
            acc = 0.0
            for j in range(count):
                k = j if shift_columns is None else shift_columns[a, j]
                acc += S_RR_inv[a, k] * u[k]
            g[i, a] = acc
        for r in range(n_ro):
            count = nN if wn_counts is None else wn_counts[r]
            acc_c = 0.0 + 0.0j
            for j in range(count):
                k = j if wn_columns is None else wn_columns[r, j]
                acc_c += WN[r, k] * B[k, nR]
            c0[i, r] = acc_c
            for b in range(nR):
                acc_c = WR[r, b]
                for j in range(count):
                    k = j if wn_columns is None else wn_columns[r, j]
                    acc_c -= WN[r, k] * B[k, b]
                weff[i, r, b] = acc_c
    return Z, g, c0, weff, failures


def pole_residue_rows(V, g, weff):
    """Solve for modal residues, retaining the first failed eigenbasis row."""
    res, failures = _pole_residue_rows(V, g, weff)
    _check_lu_batch("pole_residue_rows", failures, row=range(V.shape[0]))
    return res


@njit(native="pole_residue_rows", cache=True, parallel=True)
def _pole_residue_rows(V, g, weff):
    """Residues ``res[i, r, k] = (weff V)[i, r, k] · (V⁻¹ g)[i, k]``."""
    n_rows, nR, _ = V.shape
    n_ro = weff.shape[1]
    res = np.empty((n_rows, n_ro, nR), np.complex128)
    failures = np.zeros((n_rows, 3), np.int64)
    for i in prange(n_rows):
        A = np.empty((nR, nR), np.complex128)
        rhs = np.empty((nR, 1), np.complex128)
        piv = np.empty(nR, np.int64)
        for a in range(nR):
            for c in range(nR):
                A[a, c] = V[i, a, c]
            rhs[a, 0] = g[i, a]
        status = _lu_factor(A, piv)
        if status == _LU_OK:
            status = _lu_solve(A, piv, rhs)
        if status != _LU_OK:
            failures[i, 0] = status
            failures[i, 1], failures[i, 2] = 0, 0
            continue
        for r in range(n_ro):
            for k in range(nR):
                acc = 0.0 + 0.0j
                for a in range(nR):
                    acc += weff[i, r, a] * V[i, a, k]
                res[i, r, k] = acc * rhs[k, 0]
    return res, failures


@njit(native="pole_discrete_mean", cache=True, parallel=True)
def pole_discrete_mean(lam, res, c0, nodes, weights):
    """``Σ_j w_j [c0 − Σ_k res_k / (lam_k − D_j)]`` per row, in real arithmetic."""
    n_rows, n_ro, nR = res.shape
    nv = nodes.size
    wsum = 0.0
    for j in range(nv):
        wsum += weights[j]
    out = np.empty((n_rows, n_ro), np.complex128)
    for i in prange(n_rows):
        s = np.empty(nR, np.complex128)
        for k in range(nR):
            lr = lam[i, k].real
            li = lam[i, k].imag
            acc_r = 0.0
            acc_i = 0.0
            for j in range(nv):
                dr = lr - nodes[j]
                scale = weights[j] / (dr * dr + li * li)
                acc_r += dr * scale
                acc_i -= li * scale
            s[k] = acc_r + 1j * acc_i
        for r in range(n_ro):
            acc = c0[i, r] * wsum
            for k in range(nR):
                acc -= res[i, r, k] * s[k]
            out[i, r] = acc
    return out


@register_jitable
def _depleted_coupling(profile, remaining, budget):
    """Scale only cross-couplings by the remaining pump field fraction."""
    fraction = remaining / np.maximum(budget, 1e-30)
    return profile * np.sqrt(np.minimum(np.maximum(fraction, 0.0), 1.0))


@register_jitable
def _remaining_pump(budget, seed, probe, conjugate, area_ratio):
    """Debit added probe and collected conjugate power, in W or seed units."""
    added = np.maximum(probe - seed, 0.0)
    collected = np.maximum(conjugate * area_ratio, 0.0)
    return np.maximum(budget - added - collected, 0.0)


def depleted_transfer_from_drift(M, L, profile, P_pump, P_seed, *, conjugate_power_ratio,
                                 record_segments=False):
    """Propagate in watts, retaining the full transfer and remaining pump per row.

    Unlike the log-normalized gain-only kernel, the historical field transfer
    starts with the power floor even for a dark input. Debit actual watts after
    the first step. Both paths report conjugate gain in its own mode.

    ``record_segments=True`` also returns the per-segment record of this same
    recurrence (no arithmetic change): ``coupling_scale`` (profile times the
    depletion factor applied to both off-diagonals), ``depletion_scale``,
    ``transfer`` (each segment's 2x2 exponential), ``pump_remaining_W``
    after each segment and ``segment_length_m``. Keep it for selected rows.
    """
    dz = L / max(int(profile.size), 1)
    pump, seed, area = float(P_pump), float(P_seed), float(conjugate_power_ratio)
    n = M.shape[0]
    amp = np.zeros((n, 2), dtype=complex)
    amp[:, 0] = math.sqrt(max(seed, 1e-30))
    T_total = np.broadcast_to(np.eye(2, dtype=complex), (n, 2, 2)).copy()
    pump_remaining = np.full(n, max(pump, 1e-30), dtype=float)
    if record_segments:
        nseg = int(profile.size)
        record = {
            "segment_length_m": float(dz),
            "coupling_scale": np.empty((n, nseg)),
            "depletion_scale": np.empty((n, nseg)),
            "transfer": np.empty((n, nseg, 2, 2), dtype=complex),
            "pump_remaining_W": np.empty((n, nseg)),
        }

    for index, coupling_scale in enumerate(profile):
        if record_segments:
            fraction = pump_remaining / max(pump, 1e-30)
            record["depletion_scale"][:, index] = np.sqrt(np.minimum(np.maximum(fraction, 0.0), 1.0))
        scale = _depleted_coupling(float(coupling_scale), pump_remaining, pump)
        Mz = M.copy()
        Mz[:, 0, 1] *= scale
        Mz[:, 1, 0] *= scale
        Tseg = core.matrix_exp_2x2(Mz, dz)
        amp = np.einsum("nij,nj->ni", Tseg, amp)
        T_total = Tseg @ T_total
        pump_remaining = _remaining_pump(
            pump, seed, np.abs(amp[:, 0]) ** 2, np.abs(amp[:, 1]) ** 2, area)
        if record_segments:
            record["coupling_scale"][:, index] = scale
            record["transfer"][:, index] = Tseg
            record["pump_remaining_W"][:, index] = pump_remaining

    G_s = np.abs(amp[:, 0]) ** 2 / max(seed, 1e-30)
    G_c = np.abs(amp[:, 1]) ** 2 / max(seed, 1e-30)
    if record_segments:
        return G_s, G_c, T_total, pump_remaining, record
    return G_s, G_c, T_total, pump_remaining


@njit(native="depletion_propagation_rows", cache=True, parallel=True)
def depletion_propagation_rows(M, lengths, profiles, budget, area_ratio, dynamic, clamp):
    """Segmented 2x2 propagation with dynamic pump depletion, one row per drift.

    The one compiled implementation of the recurrence of
    ``fwm._ultra_segmented_gain`` (its NumPy reference). Per segment the
    off-diagonal couplings are scaled by ``profiles[i, s]`` and, when
    ``dynamic[i]``, by ``sqrt(remaining/budget)``; the amplitudes are stepped
    with the closed-form exponential of ``core.matrix_exp_2x2`` (exponent clamp
    ``clamp``); the pump is debited by the added seed and the collected
    conjugate power ``area_ratio[i]*|a_c|^2``. Seed power is one: ``budget`` is
    P_pump/P_seed. Amplitudes are renormalized in log space, so gains past
    exp(690) are capped and flagged instead of overflowing.
    Returns (G_s, G_c in the conjugate's own mode, clipped).
    """
    n, nseg = M.shape[0], profiles.shape[1]
    gs = np.empty(n, np.float64)
    gc = np.empty(n, np.float64)
    clipped = np.zeros(n, np.bool_)
    for i in prange(n):
        a0, a1, log_norm = 1.0 + 0.0j, 0.0 + 0.0j, 0.0
        remaining = budget[i]
        dz = lengths[i] / nseg
        gp, gcf = 1.0, 0.0
        for seg in range(nseg):
            scale = profiles[i, seg]
            if dynamic[i]:
                scale = _depleted_coupling(scale, remaining, budget[i])
            m00, m11 = M[i, 0, 0], M[i, 1, 1]
            m01, m10 = M[i, 0, 1] * scale, M[i, 1, 0] * scale
            half = 0.5 * (m00 + m11)
            q00, q11 = m00 - half, m11 - half
            root = cmath.sqrt(-(q00 * q11 - m01 * m10) + 0.0j)
            cL, sL = root * dz, half * dz
            cL = min(max(cL.real, -clamp), clamp) + 1j * cL.imag
            sL = min(max(sL.real, -clamp), clamp) + 1j * sL.imag
            sinh = cmath.sinh(cL) / root if abs(root) > 1e-30 else dz + 0.0j
            cosine, exp = cmath.cosh(cL), cmath.exp(sL)
            t00, t01 = exp * (cosine + sinh * q00), exp * sinh * m01
            t10, t11 = exp * sinh * m10, exp * (cosine + sinh * q11)
            tnorm = max(abs(t00), abs(t01), abs(t10), abs(t11), 1e-300)
            b0 = (t00 / tnorm) * a0 + (t01 / tnorm) * a1
            b1 = (t10 / tnorm) * a0 + (t11 / tnorm) * a1
            norm = max(abs(b0), abs(b1), 1e-300)
            a0, a1 = b0 / norm, b1 / norm
            log_norm += math.log(tnorm) + math.log(norm)
            lp = 2.0 * log_norm + 2.0 * math.log(max(abs(a0), 1e-300))
            lc = 2.0 * log_norm + 2.0 * math.log(max(abs(a1), 1e-300))
            gp, gcf = math.exp(min(lp, 690.0)), math.exp(min(lc, 690.0))
            if abs(a0) == 0.0:
                gp = 0.0
            if abs(a1) == 0.0:
                gcf = 0.0
            if lp > 690.0 or lc > 690.0:
                clipped[i] = True
            remaining = _remaining_pump(budget[i], 1.0, gp, gcf, area_ratio[i])
        gs[i], gc[i] = gp, gcf
    return gs, gc, clipped


def segmented_depletion_gain(M, dz, profile, P_pump, P_seed,
                             conjugate_power_ratio, clamp):
    """Row-parallel G_s, G_c of ``fwm._ultra_segmented_gain`` (shared profile).

    Thin wrapper of `depletion_propagation_rows` for one cell length, one
    segment profile and one power pair. ``M`` is the (rows, 2, 2) matrix of
    ``observables._gain_matrix_from_chi``; G_c is in the conjugate's own mode.
    """
    M = np.ascontiguousarray(M, dtype=np.complex128)
    n = M.shape[0]
    profile = np.ascontiguousarray(profile, dtype=np.float64)
    budget = max(float(P_pump), 1e-30) / max(float(P_seed), 1e-30)
    G_s, G_c, _ = depletion_propagation_rows(
        M, np.full(n, float(dz) * profile.size),
        np.ascontiguousarray(np.broadcast_to(profile, (n, profile.size))),
        np.full(n, budget), np.full(n, float(conjugate_power_ratio)),
        np.ones(n, np.bool_), float(clamp))
    return G_s, G_c


# ---------------------------------------------------------------------------
# OD/SAS velocity-correlated line sums (see gabes/schemes/sas.py).
# ---------------------------------------------------------------------------
@njit(cache=True)
def _interp_bracket(axis, x, inv_step):
    """np.interp's bracket on a uniform increasing axis: (k, node).

    axis[k] <= x < axis[k+1]; `node` means the value is the table entry at k
    (x on a node, at the last node, or outside the axis, which takes the edge).
    """
    n_axis = axis.size
    if x < axis[0]:
        return 0, True
    if x > axis[n_axis - 1]:
        return n_axis - 1, True
    k = min(max(int((x - axis[0]) * inv_step), 0), n_axis - 1)
    while k > 0 and axis[k] > x:
        k -= 1
    while k < n_axis - 1 and axis[k + 1] <= x:
        k += 1
    return k, k == n_axis - 1 or axis[k] == x


def _interp_slopes(axis, tables):
    """np.interp's precomputed slopes, (fp[k+1] − fp[k]) / (xp[k+1] − xp[k])."""
    return np.ascontiguousarray(
        (tables[..., 1:] - tables[..., :-1]) / (axis[1:] - axis[:-1]))


@njit(cache=True, parallel=True)
def _velocity_interp_mean(detuning, kv, weights, axis, tables, slopes):
    ns = detuning.size
    nv = kv.size
    n_tab, n_axis = tables.shape
    out = np.zeros((n_tab, ns))
    inv_step = (n_axis - 1) / (axis[n_axis - 1] - axis[0])
    for i in prange(ns):
        acc = np.zeros(n_tab)
        for j in range(nv):
            x = detuning[i] + kv[j]
            k, node = _interp_bracket(axis, x, inv_step)
            for m in range(n_tab):
                if node:
                    value = tables[m, k]
                else:
                    value = slopes[m, k] * (x - axis[k]) + tables[m, k]
                acc[m] += value * weights[j]
        for m in range(n_tab):
            out[m, i] = acc[m]
    return out


def velocity_interp_mean(detuning, kv, weights, axis, tables):
    """``out[m, s] = Σ_v weights[v] · interp(detuning[s] + kv[v], axis, tables[m])``
    with np.interp's bracket and edge values, without the (scan, velocity) grid."""
    axis = np.ascontiguousarray(axis, dtype=np.float64)
    tables = np.ascontiguousarray(tables, dtype=np.float64)
    return _velocity_interp_mean(
        np.ascontiguousarray(detuning, dtype=np.float64),
        np.ascontiguousarray(kv, dtype=np.float64),
        np.ascontiguousarray(weights, dtype=np.float64),
        axis, tables, _interp_slopes(axis, tables))


@njit(cache=True, parallel=True)
def _sas_velocity_sums(detuning, kv, weights, omega, g_pos, e_pos, p_ground,
                       lorentz_scale, hwhm_sq, axis, tables, slopes, reservoir,
                       pumped, thermal_needed, same_direction, higher, population_delta):
    ns = detuning.size
    nv = kv.size
    nt = omega.size
    n_source, n_lev, n_axis = tables.shape
    absorptive = np.zeros((nt, ns))
    dispersive = np.zeros((nt, ns))
    thermal = np.zeros((nt, ns))
    inv_step = (n_axis - 1) / (axis[n_axis - 1] - axis[0])
    for i in prange(ns):
        pop = np.empty(n_lev)
        acc_a = np.zeros(nt)
        acc_d = np.zeros(nt)
        acc_t = np.zeros(nt)
        d_i = detuning[i]
        for j in range(nv):
            wj = weights[j]
            if pumped:
                x = d_i + kv[j]
                k, node = _interp_bracket(axis, x, inv_step)
                for lv in range(n_lev):
                    total = 0.0
                    for s in range(n_source):
                        if node:
                            value = tables[s, lv, k]
                        else:
                            dx = x - axis[k]
                            value = slopes[s, lv, k] * dx + tables[s, lv, k]
                            if higher.size:
                                value += (higher[1, s, lv, k] + higher[0, s, lv, k] * dx) * dx * dx
                        total += reservoir[i, s] * value
                    pop[lv] = total
            base = d_i + kv[j] if same_direction else d_i - kv[j]
            for t in range(nt):
                arg = base - omega[t]
                denom = arg * arg + hwhm_sq
                lp = lorentz_scale / denom
                dp = (arg / np.pi) / denom
                if pumped:
                    w = (pop[g_pos[t]] - pop[e_pos[t]]) / p_ground[t]
                    if population_delta:
                        w -= 1.0
                    acc_a[t] += (w * lp) * wj
                    acc_d[t] += (w * dp) * wj
                    if thermal_needed:
                        acc_t[t] += lp * wj
                else:
                    acc_a[t] += lp * wj
                    acc_d[t] += dp * wj
        for t in range(nt):
            absorptive[t, i] = acc_a[t]
            dispersive[t, i] = acc_d[t]
            thermal[t, i] = acc_t[t]
    return absorptive, dispersive, thermal


def sas_velocity_sums(detuning, kv, weights, omega, hwhm, g_pos, e_pos, p_ground,
                      axis=None, tables=None, reservoir=None, thermal_needed=False,
                      *, same_direction=False, population_spline=None,
                      population_delta=False):
    """
    Per-transition Doppler sums of the OD/SAS probe response, without the
    (scan, velocity) temporaries:

        absorptive[t, s] = Σ_v w_v · W_t(s, v) · L̂(Δ_s − kv − ω_t)
        dispersive[t, s] = Σ_v w_v · W_t(s, v) · D̂(Δ_s − kv − ω_t)
        thermal[t, s]    = Σ_v w_v · L̂(Δ_s − kv − ω_t)      (if thermal_needed)

    with the unit-area Lorentzian L̂ = (hwhm/π)/(x² + hwhm²), its dispersive
    partner D̂ = (x/π)/(x² + hwhm²) and the pump-prepared weight
    W_t = (ρ_g − ρ_e)/p_g at the pump detuning Δ_s + kv. ρ_l is
    Σ_source reservoir[s, source] · interp(axis, tables[source, l]) with
    np.interp's bracket and edge values by default. A full-domain
    population_spline may supply cubic coefficients instead.
    population_delta subtracts the thermal weight 1 before integration.
    `tables=None` is the pump-off case W = 1 (thermal is then `absorptive`).
    `reservoir=None` is one unconditioned source. `same_direction=True` uses
    the pump's velocity sign for the optical readout of pump attenuation.
    """
    detuning = np.ascontiguousarray(detuning, dtype=np.float64)
    pumped = tables is not None
    higher = np.empty((0, 0, 0, 0))
    if pumped:
        tables = np.ascontiguousarray(tables, dtype=np.float64)
        axis = np.ascontiguousarray(axis, dtype=np.float64)
        if population_spline is None:
            slopes = _interp_slopes(axis, tables)
        else:
            coefficients = np.moveaxis(population_spline.c, 1, -1)
            higher = np.ascontiguousarray(coefficients[:2])
            slopes = np.ascontiguousarray(coefficients[2])
        if reservoir is None:
            reservoir = np.ones((detuning.size, 1))
        reservoir = np.ascontiguousarray(reservoir, dtype=np.float64)
    else:
        axis = np.array([0.0, 1.0])
        tables = np.zeros((1, 1, 2))
        slopes = np.zeros((1, 1, 1))
        reservoir = np.ones((1, 1))
    absorptive, dispersive, thermal = _sas_velocity_sums(
        detuning,
        np.ascontiguousarray(kv, dtype=np.float64),
        np.ascontiguousarray(weights, dtype=np.float64),
        np.ascontiguousarray(omega, dtype=np.float64),
        np.ascontiguousarray(g_pos, dtype=np.int64),
        np.ascontiguousarray(e_pos, dtype=np.int64),
        np.ascontiguousarray(p_ground, dtype=np.float64),
        hwhm / np.pi, hwhm ** 2, axis, tables, slopes, reservoir,
        pumped, bool(thermal_needed and pumped), bool(same_direction),
        higher, bool(population_delta))
    return absorptive, dispersive, (thermal if pumped else absorptive)
