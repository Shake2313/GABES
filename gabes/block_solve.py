"""Per-source backward error of restored block solutions."""

import numpy as np


def columns_resolved(matrix, solution, rhs, residual):
    """Check each column of (..., n, k) separately in the original units."""
    error = np.max(abs(residual), axis=-2)
    bound = (np.linalg.norm(matrix, ord=np.inf, axis=(-2, -1))[..., None]
             * np.max(abs(solution), axis=-2) + np.max(abs(rhs), axis=-2))
    return (np.isfinite(error).all() and np.isfinite(bound).all()
            and not np.any(error > 32*matrix.shape[-1]*np.finfo(float).eps*bound))
