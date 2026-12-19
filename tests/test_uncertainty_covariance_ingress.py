"""Covariance ingress: remove division roundoff only, keep strict grouping and PSD."""

import numpy as np
import pytest

from gabes.quantum.contracts import ParameterEvidence
from gabes.quantum.uncertainty import JointInputUncertainty, correlation_roundoff_tolerance


def _params(sigmas):
    return [ParameterEvidence(f"p{i}", 1.0, "m", "assumed", uncertainty=s)
            for i, s in enumerate(sigmas)]


def _perfect(sigmas, signs):
    signed = np.asarray(signs, float) * np.asarray(sigmas, float)
    return np.outer(signed, signed)


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("sigmas", [(.1, .3), (.5, .6)])
def test_exact_perfect_correlation_groups_despite_diagonal_roundoff(sigmas, sign):
    sigma = np.asarray(sigmas)
    raw_diagonal = np.diag(_perfect(sigmas, (1, sign))) / sigma / sigma
    joint = JointInputUncertainty.from_covariance(_params(sigmas), _perfect(sigmas, (1, sign)))
    assert joint._group_indices == (0, 0)
    assert joint._group_signs == (1., float(sign))
    np.testing.assert_array_equal(joint.correlation.diagonal(), [1., 1.])
    assert joint.correlation[0, 1] == sign
    assert joint.factorization_correlation_max_error == 0.
    if sigmas == (.1, .3):
        # The reproduced case: 1+2.22e-16 used to fail the exact-row identity.
        assert raw_diagonal[0] == 1 + np.finfo(float).eps
        assert joint.covariance_ingress_roundoff == np.finfo(float).eps
    else:
        assert joint.covariance_ingress_roundoff == 0.


def test_nearly_perfect_correlation_keeps_its_positive_mode():
    rho = 1 - 1e-12
    covariance = np.array([[.01, rho * .03], [rho * .03, .09]])
    joint = JointInputUncertainty.from_covariance(_params((.1, .3)), covariance)
    assert joint._group_indices == (0, 1)
    assert joint.minimum_correlation_eigenvalue > 0
    np.testing.assert_allclose(joint.correlation[0, 1], rho, rtol=0, atol=1e-15)


def test_off_diagonal_division_order_cannot_break_symmetry():
    covariance = np.array([[.01, .0123], [.0123 + 1e-19, .09]])
    joint = JointInputUncertainty.from_covariance(_params((.1, .3)), covariance)
    assert joint.correlation[0, 1] == joint.correlation[1, 0]


def test_inconsistent_diagonal_is_rejected_not_renormalized():
    covariance = np.array([[.0101, 0.], [0., .09]])
    with pytest.raises(ValueError, match="diagonal"):
        JointInputUncertainty.from_covariance(_params((.1, .3)), covariance)


def test_asymmetry_beyond_roundoff_is_rejected():
    covariance = np.array([[.01, .01], [.011, .09]])
    with pytest.raises(ValueError, match="symmetric"):
        JointInputUncertainty.from_covariance(_params((.1, .3)), covariance)


def test_exact_rows_with_inconsistent_partners_are_still_rejected():
    correlation = np.array([[1., 1., .5], [1., 1., .4], [.5, .4, 1.]])
    with pytest.raises(ValueError):
        JointInputUncertainty(_params((.1, .2, .3)), correlation)


def test_zero_variance_inputs():
    covariance = np.array([[0., 0.], [0., .09]])
    joint = JointInputUncertainty.from_covariance(_params((0., .3)), covariance)
    np.testing.assert_array_equal(joint.correlation, np.eye(2))
    with pytest.raises(ValueError, match="exact inputs"):
        JointInputUncertainty.from_covariance(_params((0., .3)), np.array([[0., 1e-30], [1e-30, .09]]))


def test_psd_failure_is_still_rejected():
    correlation = np.array([[1., .9, .9], [.9, 1., -.9], [.9, -.9, 1.]])
    sigmas = np.array([.1, .2, .3])
    with pytest.raises(ValueError, match="positive semidefinite"):
        JointInputUncertainty.from_covariance(_params(sigmas), correlation * np.outer(sigmas, sigmas))


def test_recorded_roundoff_is_bounded_and_defaults_to_zero():
    joint = JointInputUncertainty(_params((.1, .3)), np.eye(2))
    assert joint.covariance_ingress_roundoff == 0.
    with pytest.raises(ValueError, match="roundoff"):
        JointInputUncertainty(_params((.1, .3)), np.eye(2), None, 1e-9)


def test_tolerance_is_the_constructor_tolerance():
    assert correlation_roundoff_tolerance(3) == 128 * np.finfo(float).eps * 3
