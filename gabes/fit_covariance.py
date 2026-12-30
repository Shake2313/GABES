"""Covariance of a weighted least-squares fit: one module for its three ways.

For residuals r = (model - data)/sigma with Jacobian J, the covariance of the
parameters is (J^T J)^-1 (before any scaling by the reduced chi-square, which
stays with the caller). Three ways of computing it were written out in place:

``normal_covariance``          inverts J^T J      etalon, modulator and amplifier scans
``pseudo_inverse_covariance``  pinv(J) pinv(J)^T  cell temperature calibration
``qr_solution``                R^-1 of J = Q R    balanced-detector power sweeps

They are the same quantity and agree to about cond(J)^2 times the machine
epsilon, but they do not round alike. Each caller keeps its way, so no value
moved when they came here; choosing one way for all is a change of values that
needs a user decision (AGENTS.md, Unified engine).
"""
import numpy as np


def normal_matrix(jacobian):
    """J^T J of a weighted Jacobian (rows: residuals, columns: parameters)."""
    jacobian = np.asarray(jacobian)
    return jacobian.T @ jacobian


def normal_covariance(jacobian):
    """(J^T J)^-1 by inverting the normal matrix."""
    return np.linalg.inv(normal_matrix(jacobian))


def weighted_linear_solution(design, values, sigma, *, sigma_error):
    """Scale each row by its uncertainty and fit one vector of measurements.

    Return the weighted design along with the coefficients, rank and singular
    values. Callers decide whether the rank permits a fit before computing
    covariance. The pseudoinverse has a separate singular-value cutoff.
    """
    if sigma is not None:
        if (sigma.shape != values.shape or not np.all(np.isfinite(sigma))
                or np.any(sigma <= 0.0)):
            raise ValueError(sigma_error)
        design = design / sigma[:, None]
        values = values / sigma
    coefficients, _, rank, singular_values = np.linalg.lstsq(design, values, rcond=None)
    return design, coefficients, rank, singular_values


def pseudo_inverse_covariance(weighted_design):
    """pinv(A) pinv(A)^T, also defined when A has dependent columns."""
    inverse_design = np.linalg.pinv(weighted_design)
    return inverse_design @ inverse_design.T


def qr_solution(weighted_design, weighted_values):
    """Linear fit by QR: ``(coefficients, variances)``, the variances being the
    diagonal of R^-1 R^-T, as row sums of squares of R^-1."""
    q, r = np.linalg.qr(weighted_design)
    inverse = np.linalg.inv(r)
    return inverse @ (q.T @ weighted_values), np.sum(inverse ** 2, axis=1)
