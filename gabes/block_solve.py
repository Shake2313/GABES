"""Eliminate a fixed block, then check the restored linear system.

Coordinates and boundary equations belong to the caller. Rebuild the
factorization when any coefficient changes (including a frequency shift
or time step). A small backward error alone cannot certify a readout.
"""

import numpy as np


def columns_resolved(matrix, solution, rhs, residual):
    """Check each column of (..., n, k) separately in the original units."""
    error = np.max(abs(residual), axis=-2)
    bound = (np.linalg.norm(matrix, ord=np.inf, axis=(-2, -1))[..., None]
             * np.max(abs(solution), axis=-2) + np.max(abs(rhs), axis=-2))
    return (np.isfinite(error).all() and np.isfinite(bound).all()
            and not np.any(error > 32*matrix.shape[-1]*np.finfo(float).eps*bound))


def _factor(block, scale):
    # An isolated tiny scalar pivot has condition number one. Check its
    # absolute size against the complete operator as well as the block.
    from scipy.linalg.lapack import get_lapack_funcs

    if not np.isfinite(block).all() or not np.isfinite(scale):
        raise np.linalg.LinAlgError("nonfinite elimination block")
    getrf, gecon = get_lapack_funcs(("getrf", "gecon"), (block,))
    lu, piv, info = getrf(block)
    if info or not np.isfinite(lu).all():
        raise np.linalg.LinAlgError("singular elimination block")
    norm = np.linalg.norm(block, 1)
    rcond, info = gecon(lu, norm)
    if (info or not np.isfinite(rcond) or
            rcond * norm <= len(block)*np.finfo(float).eps*max(norm, scale)):
        raise np.linalg.LinAlgError("unresolved elimination block")
    return lu, piv


class BlockElimination:
    """Reusable Schur solve with a direct fallback in the input coordinates.

    For [A B; C D] eliminate the coordinates selected by the Boolean mask.
    Factor D and S = A - B solve(D, C) once. The source may be a vector or
    a panel. Use transpose=True for rows Y M = R by passing R.T and taking
    the transpose of the result. Conjugation is a separate physical choice.
    """

    def __init__(self, matrix, eliminate):
        from scipy.linalg import lu_solve

        matrix = np.asarray(matrix)
        mask = np.asarray(eliminate)
        if (matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]
                or mask.dtype.kind != 'b' or mask.shape != matrix.shape[:1]
                or not mask.any() or mask.all()):
            raise ValueError("expected a square matrix and a nontrivial Boolean partition")
        self._matrix = matrix.astype(complex if np.iscomplexobj(matrix) else float)
        if not np.isfinite(self._matrix).all():
            raise ValueError("finite matrix required")
        self._e = e = np.flatnonzero(mask)
        self._r = r = np.flatnonzero(~mask)
        m = self._matrix
        scale = np.linalg.norm(m, 1)
        self._b = m[np.ix_(r, e)]
        self._schur = None
        try:
            self._d = _factor(m[np.ix_(e, e)], scale)
            self._dc = lu_solve(self._d, m[np.ix_(e, r)])
            with np.errstate(over="raise", invalid="raise"):
                self._schur = _factor(m[np.ix_(r, r)] - self._b @ self._dc, scale)
        except (np.linalg.LinAlgError, FloatingPointError):
            # A failed block need not imply a singular full operator.
            pass

    def _apply(self, rhs, transpose):
        from scipy.linalg import lu_solve

        r, e = self._r, self._e
        x = np.empty_like(rhs)
        if transpose:
            x[r] = lu_solve(self._schur, rhs[r] - self._dc.T @ rhs[e], trans=1)
            x[e] = lu_solve(self._d, rhs[e] - self._b.T @ x[r], trans=1)
        else:
            v = lu_solve(self._d, rhs[e])
            x[r] = lu_solve(self._schur, rhs[r] - self._b @ v)
            x[e] = v - self._dc @ x[r]
        return x

    def solve(self, rhs, *, transpose=False, accept=None):
        """Refine once in the original equations, replaying unsafe solves.

        accept(x) can refuse the restored candidate on physical or readout
        grounds. The caller still owns diagnostics on the direct solution.
        """
        m = self._matrix.T if transpose else self._matrix
        rhs = np.asarray(rhs)
        if rhs.ndim not in (1, 2) or rhs.shape[0] != len(m) or not rhs.size:
            raise ValueError("expected one or more source columns")
        rhs = np.asarray(rhs, dtype=complex if np.iscomplexobj(rhs) else m.dtype)
        if not np.isfinite(rhs).all():
            raise ValueError("finite sources required")
        if self._schur is not None:
            columns = rhs[:, None] if rhs.ndim == 1 else rhs
            with np.errstate(over="raise", invalid="raise"):
                try:
                    x = self._refine(m, columns, transpose)
                except (FloatingPointError, np.linalg.LinAlgError):
                    x = None
            if x is not None:
                result = x[:, 0] if rhs.ndim == 1 else x
                if accept is None or accept(result):
                    return result
        return np.linalg.solve(m, rhs)

    def _refine(self, matrix, columns, transpose):
        x = self._apply(columns, transpose)
        defect = columns - matrix @ x
        if not np.isfinite(defect).all():
            return None
        remaining = defect
        if np.any(defect):
            x += self._apply(defect, transpose)
            remaining = columns - matrix @ x
            if np.any(np.max(abs(remaining), axis=0) > np.max(abs(defect), axis=0)):
                return None
        if columns_resolved(matrix, x, columns, remaining):
            return x
        return None
