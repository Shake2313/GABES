"""Hanle calibration candidates compared on a common sample (DAG R14b)."""
import numpy as np
import pytest

from gabes_lab.pipelines.squeezing import resonant_hanle_squeezing_reference as ref

AXIS = np.array([0., 1., 2., 3., 4.])
ONE_SCALE = dict(scale_span=0., scale_points=1)


def test_review_counterexample_is_reported_and_not_adopted():
    fit = ref.fit_hanle_calibration(AXIS, np.array([0., 1., 0., 1., 20.]), AXIS, AXIS,
                                    offset_span_ut=1., offset_points=3, **ONE_SCALE)
    assert fit["b_offset_ut"] == 1.0                              # selection unchanged (R14a)
    np.testing.assert_array_equal(fit["excluded_b_ut"], [4.0])
    np.testing.assert_array_equal(fit["common_mask"], [False, True, True, True, False])
    assert fit["n_common_points"] == 3 and fit["n_candidates_compared"] == 3
    # On the shared points B = 1, 2, 3 the three offsets fit equally well.
    assert fit["n_common_ties"] == 3 and fit["selection_agrees_on_common_support"]
    assert fit["adopted"] is False and "tie on the common sample" in fit["adoption_reason"]


def test_a_different_overlap_cannot_win_over_the_common_sample():
    b = np.arange(10.)
    model = (b - 4.5) ** 2
    data = model.copy()
    data[9] += 50.0                                               # outlier at the edge
    fit = ref.fit_hanle_calibration(b, data, b, model, offset_span_ut=1., offset_points=3,
                                    **ONE_SCALE)
    assert fit["b_offset_ut"] == 1.0                              # wins by dropping B = 9
    assert fit["n_common_points"] == 8
    assert fit["common_best_b_offset_ut"] == 0.0 and fit["common_best_rms"] == pytest.approx(0.0, abs=1e-9)
    assert not fit["selection_agrees_on_common_support"]
    assert fit["adopted"] is False and "not the best on the common sample" in fit["adoption_reason"]


def test_too_small_common_sample_forbids_adoption():
    fit = ref.fit_hanle_calibration(AXIS, 2.0 * AXIS + .1, AXIS, AXIS,
                                    offset_span_ut=2., offset_points=3, **ONE_SCALE)
    assert fit["n_common_points"] == 1 and fit["min_common_points_required"] == 3
    assert fit["adopted"] is False and "required" in fit["adoption_reason"]
    assert np.isnan(fit["common_best_rms"])
    strict = ref.fit_hanle_calibration(AXIS, 2.0 * AXIS + .1, AXIS, AXIS, offset_span_ut=0.,
                                       offset_points=1, min_common_fraction=1.01, **ONE_SCALE)
    assert strict["n_common_points"] == 5 and strict["min_common_points_required"] == 6
    assert strict["adopted"] is False


def test_full_overlap_single_mapping_is_adopted():
    data = 0.3 + 2.0 * AXIS + np.array([0., .01, -.02, .01, 0.])
    fit = ref.fit_hanle_calibration(AXIS, data, AXIS, AXIS, offset_span_ut=0., offset_points=1,
                                    **ONE_SCALE)
    assert fit["n_common_points"] == 5 and fit["n_common_ties"] == 1
    assert fit["common_support_rms"] == fit["rms"]
    assert fit["adopted"] is True and fit["adoption_reason"] == ""


def test_unique_best_on_a_partial_common_sample_is_adopted():
    b = np.arange(12.)
    model = np.cos(b / 2.0)
    data = np.interp(b + 0.5, b, model, right=np.nan)
    data[-1] = model[-1]
    fit = ref.fit_hanle_calibration(b, data, b, model, offset_span_ut=1., offset_points=5,
                                    **ONE_SCALE)
    assert fit["b_offset_ut"] == 0.5 and fit["selection_agrees_on_common_support"]
    assert fit["n_common_ties"] == 1 and fit["adopted"] is True
