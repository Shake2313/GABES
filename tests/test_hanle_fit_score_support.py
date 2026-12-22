"""Hanle calibration scores share the residual's support (DAG R14a, XH)."""
import numpy as np
import pytest

from gabes_lab.pipelines.squeezing import resonant_hanle_squeezing_reference as ref

AXIS = np.array([0., 1., 2., 3., 4.])


def test_partial_overlap_counterexample_scores_on_the_common_points():
    # Review case: the +1 µT offset leaves 4 of 5 points on the model axis. Before
    # XH it was chosen (R² 0.20 on its own 4 points); now the three offsets tie on
    # the 3 points they share, and no mapping is chosen.
    fit = ref.fit_hanle_calibration(AXIS, np.array([0., 1., 0., 1., 20.]), AXIS, AXIS,
                                    offset_span_ut=1., offset_points=3,
                                    scale_span=0., scale_points=1)
    assert fit["n_fit_points"] == 3 and fit["n_excluded_points"] == 2
    np.testing.assert_array_equal(fit["fit_mask"], [False, True, True, True, False])
    assert not fit["adopted"] and np.isnan(fit["r2"]) and np.isnan(fit["normalized_rms"])
    assert np.isnan(fit["residual"]).all()


def test_full_overlap_scores_are_unchanged():
    data = 0.3 + 2.0 * AXIS + np.array([0., .01, -.02, .01, 0.])
    fit = ref.fit_hanle_calibration(AXIS, data, AXIS, AXIS,
                                    offset_span_ut=0., offset_points=1, scale_span=0., scale_points=1)
    resid = data - fit["fitted_signal"]
    sst = np.sum((data - data.mean()) ** 2)
    assert fit["n_excluded_points"] == 0
    assert fit["r2"] == 1.0 - np.sum(resid ** 2) / sst
    assert fit["normalized_rms"] == fit["rms"] / np.ptp(data)


def test_constant_data_have_no_r2_or_normalized_rms():
    fit = ref.fit_hanle_calibration(AXIS, np.full(5, 2.0), AXIS, AXIS,
                                    offset_span_ut=0., offset_points=1, scale_span=0., scale_points=1)
    assert np.isnan(fit["r2"]) and np.isnan(fit["normalized_rms"])
