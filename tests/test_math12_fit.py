"""Regression boundaries for the shared uncertainty-weighted linear fit."""
import numpy as np
import pytest

from gabes import fit_covariance
from gabes.rydberg_experiment import fit_temperature_density_dephasing
from gabes.vapor_cell import fit_effective_temperature_calibration


@pytest.mark.parametrize("sigma", [None, np.array([.8, .2, .9, .7])])
def test_weighted_rows_and_rank_use_the_original_lstsq_cutoff(sigma):
    x = np.array([[1., -2.], [1., 0.], [1., 3.], [1., 7.]])
    y = np.array([1., .4, .3, 1.])
    a, beta, rank, singular = fit_covariance.weighted_linear_solution(x, y, sigma, sigma_error="sigma")
    expected = x if sigma is None else x / sigma[:, None]
    b = y if sigma is None else y / sigma
    coeff, _, expected_rank, singular_values = np.linalg.lstsq(expected, b, rcond=None)
    assert a.tobytes() == expected.tobytes()
    assert beta.tobytes() == coeff.tobytes() and rank == expected_rank
    assert singular.tobytes() == singular_values.tobytes()


def test_lstsq_rank_does_not_set_the_covariance_cutoff():
    x = np.diag([1., 2.e-15] + [1.]*18)
    a, _, rank, _ = fit_covariance.weighted_linear_solution(x, np.ones(20), None, sigma_error="sigma")
    assert rank == 19
    assert fit_covariance.pseudo_inverse_covariance(a)[1, 1] == pytest.approx(2.5e29)


def test_two_points_and_dependent_columns_keep_separate_fit_policies():
    heater = fit_effective_temperature_calibration([20., 30.], [19., 28.])
    assert np.isfinite(heater.covariance).all()
    args = ([20., 30.], [1.e16, 2.e16], [3., 4.])
    fit = fit_temperature_density_dephasing(*args, fit_density=False)
    assert fit.identifiable and np.isnan(fit.covariance).all()
    weighted = fit_temperature_density_dephasing(*args, fit_density=False, dephasing_std_mhz=[.1, .2])
    assert np.isfinite(weighted.covariance).all() and weighted.reduced_chi_squared is None
    with pytest.raises(ValueError, match="at least two distinct"):
        fit_effective_temperature_calibration([20., 20.], [19., 28.])
    dependent = fit_temperature_density_dephasing([20., 20.], [1.e16]*2, [3., 4.])
    assert dependent.rank == 1 and not dependent.identifiable and dependent.warning


@pytest.mark.parametrize("width,identifiable", [(.99e-10, False), (1.01e-10, True)])
def test_only_the_rydberg_fit_uses_the_condition_boundary(width, identifiable):
    t = width*np.array([-1., 1., 1., -1.])
    y = np.ones_like(t)
    fit = fit_temperature_density_dephasing(t, 1.e16*y, y, fit_density=False)
    assert fit.identifiable == identifiable
    assert np.isfinite(fit_effective_temperature_calibration(t, y).covariance).all()


def test_invalid_uncertainty_keeps_each_measurement_name():
    with pytest.raises(ValueError, match="effective_temp_std_c must be finite, positive, and match data"):
        fit_effective_temperature_calibration([1., 2.], [1., 2.], effective_temp_std_c=[1., 0.])
    with pytest.raises(ValueError, match="dephasing_std_mhz must be finite, positive, and match the data"):
        fit_temperature_density_dephasing([1., 2.], [1., 2.], [1., 2.], dephasing_std_mhz=[1., np.nan])
