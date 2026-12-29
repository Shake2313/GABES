"""Dense feedback systems in a specified basis.

For x = b + F y and y = G x the internal system for x is I - F G.
Interchanging the two maps changes both the basis and the right hand side.
The caller owns the choice of physical residual and observation.
"""

import numpy as np
from scipy.linalg import lu_factor, lu_solve


def _working_array(value):
    """Promote both factors before a product can overflow in integer arithmetic."""
    array = np.asarray(value)
    return array.astype(np.result_type(array.dtype, np.float64), copy=False)


def feedback_matrix(first, second):
    """Form I - first @ second in the output space of first."""
    first, second = map(_working_array, (first, second))
    if first.ndim != 2 or second.shape != first.shape[::-1] or not first.size:
        raise ValueError("feedback maps must have shapes (n, m) and (m, n)")
    system = np.eye(first.shape[0], dtype=np.result_type(first, second, complex))
    system -= first @ second
    return system


class ProjectedFeedback:
    """Factor a fixed background for repeated inputs and observation rows.

    A change of coordinates, boundaries or reference geometry needs a new
    factorization. For direct solves alone, discard the unfactored matrix
    to avoid retaining an extra dense array in large spatial calculations.
    """

    def __init__(self, first, second, *, keep_system=True):
        system = feedback_matrix(first, second)
        self._factors = lu_factor(system, overwrite_a=not keep_system)
        self._system = system if keep_system else None

    def solve(self, rhs):
        """Solve A X = rhs for A = I - first @ second."""
        return lu_solve(self._factors, rhs)

    def project(self, rows):
        """Return Y with Y A = rows, using the algebraic transpose."""
        rows = np.asarray(rows)
        if rows.ndim != 2 or rows.shape[1] != self._factors[0].shape[0]:
            raise ValueError("one observation per row required")
        return lu_solve(self._factors, rows.T, trans=1).T

    def solve_updated(self, rhs, left, right, *, rtol):
        """Solve (A + left @ right) X = rhs for the same background.

        Supply the updated input columns and include any conjugation in
        right. Check each column against its own input scale. A failed
        check or singular small system replays the full changed problem.
        This algebraic test does not certify the physical field residual.
        """
        a = self._system
        if a is None:
            raise ValueError("low-rank updates require keep_system=True")
        if not np.isfinite(rtol) or not 0 < rtol < 1:
            raise ValueError("a relative residual tolerance in (0, 1) is required")
        b, u, v = map(_working_array, (rhs, left, right))
        n = len(a)
        if (b.ndim not in (1, 2) or b.shape[0] != n or not b.size
                or u.ndim != 2 or u.shape[0] != n or not 0 < u.shape[1] <= n
                or v.shape != (u.shape[1], n)):
            raise ValueError("expected input columns and update factors (n, r), (r, n)")
        if not all(np.isfinite(x).all() for x in (b, u, v)):
            raise ValueError("finite inputs and update factors required")

        # Woodbury uses only r auxiliary columns. Recompute A + U V in
        # full only on replay. Both solves use the same LU factors.
        if np.all(self._factors[0].diagonal() != 0):
            x, w = self.solve(b), self.solve(u)
            small = np.eye(u.shape[1]) + v @ w
            try:
                candidate = x - w @ np.linalg.solve(small, v @ x)
            except np.linalg.LinAlgError:
                pass
            else:
                residual = b - (a @ candidate + u @ (v @ candidate))
                error = np.max(np.abs(residual), axis=0)
                scale = np.max(np.abs(b), axis=0)
                if np.isfinite(candidate).all() and np.all(error <= rtol * scale):
                    return candidate
        return np.linalg.solve(a + u @ v, b)
