"""Read real 2x2 quadrature covariances at the detector, in units of the SQL.

Callers supply the axes relative to the carrier and apply their own loss,
uncertainty, precision and angle-validity rules. The last two dimensions
are the quadratures. Earlier dimensions are independent samples.
"""

import numpy as np


def phase_axis(phase_degrees):
    if phase_degrees is None:
        return np.linspace(0., 180., 361)
    phase = np.asarray(phase_degrees, dtype=float)
    if phase.ndim != 1 or not phase.size or not np.isfinite(phase).all():
        raise ValueError("phase_degrees must be a nonempty finite vector")
    return phase


def principal_axes(covariance, *, invalid):
    """Ordered SQL variances and their eigenvectors, without repair."""
    values, vectors = np.linalg.eigh(covariance)
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError(invalid)
    return values, vectors


def minimum_angle_deg(vectors):
    """Orientation of the first principal axis, modulo the eigenvector sign."""
    return np.degrees(np.arctan2(vectors[..., 1, 0], vectors[..., 0, 0])) % 180


def _variance(covariance, x, p):
    rows = np.column_stack((x, p))
    return np.einsum("ni,...ij,nj->...n", rows, covariance, rows)


def phase_variances(covariance, phase_degrees, *, orthogonal=None):
    """Project onto A and B, or just one requested map panel.

    A uses (cos, sin) and B uses (-sin, cos). The final axis scans phase.
    Both rows retain the off-diagonal covariance.
    """
    theta = np.deg2rad(phase_degrees)
    c, s = np.cos(theta), np.sin(theta)
    if orthogonal is None:
        return _variance(covariance, c, s), _variance(covariance, -s, c)
    return _variance(covariance, -s, c) if orthogonal else _variance(covariance, c, s)
