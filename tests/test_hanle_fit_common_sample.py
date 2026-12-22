"""Hanle calibration candidates compared on a common sample (DAG R14b, XH).

Since XH the mapping is chosen on the common sample; the selection by each
candidate's own overlap and the expected values that pinned it are gone.
"""
import numpy as np
import pytest

from gabes_lab.pipelines.squeezing import resonant_hanle_squeezing_reference as ref

AXIS = np.array([0., 1., 2., 3., 4.])
ONE_SCALE = dict(scale_span=0., scale_points=1)


def test_review_counterexample_is_reported_and_not_adopted():
    fit = ref.fit_hanle_calibration(AXIS, np.array([0., 1., 0., 1., 20.]), AXIS, AXIS,
                                    offset_span_ut=1., offset_points=3, **ONE_SCALE)
    np.testing.assert_array_equal(fit["excluded_b_ut"], [0.0, 4.0])
    np.testing.assert_array_equal(fit["common_mask"], [False, True, True, True, False])
    assert fit["n_common_points"] == 3 and fit["n_candidates_compared"] == 3
    # On the shared points B = 1, 2, 3 the three offsets fit equally well, so no
    # mapping is chosen; before XH the +1 offset was chosen by dropping B = 4.
    assert fit["n_common_ties"] == 3
    assert np.isnan(fit["b_offset_ut"]) and np.isnan(fit["rms"])
    assert np.isnan(fit["fitted_signal"]).all()
    assert fit["adopted"] is False and "tie on the common sample" in fit["adoption_reason"]


def test_a_different_overlap_cannot_win_over_the_common_sample():
    b = np.arange(10.)
    model = (b - 4.5) ** 2
    data = model.copy()
    data[9] += 50.0                                               # outlier at the edge
    fit = ref.fit_hanle_calibration(b, data, b, model, offset_span_ut=1., offset_points=3,
                                    **ONE_SCALE)
    # Before XH the +1 offset won by dropping B = 9; on the common sample the
    # true mapping (offset 0) is the unique best and is chosen.
    assert fit["n_common_points"] == 8
    assert fit["b_offset_ut"] == 0.0 == fit["common_best_b_offset_ut"]
    assert fit["common_best_rms"] == pytest.approx(0.0, abs=1e-9)
    assert fit["rms"] == fit["common_support_rms"] == fit["common_best_rms"]
    assert fit["selection_agrees_on_common_support"] and fit["adopted"] is True
    assert np.isnan(fit["residual"][[0, 9]]).all()               # outside the common sample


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
    assert fit["n_fit_points"] == fit["n_common_points"]
    assert fit["n_common_ties"] == 1 and fit["adopted"] is True


def test_scores_share_one_mask():
    b = np.arange(12.)
    model = np.cos(b / 2.0)
    data = 0.2 + 1.5 * np.interp(b + 0.5, b, model, right=np.nan)
    data[-1] = 0.2 + 1.5 * model[-1] + 0.3
    fit = ref.fit_hanle_calibration(b, data, b, model, offset_span_ut=1., offset_points=5,
                                    **ONE_SCALE)
    mask = fit["common_mask"]
    residual = data[mask] - fit["fitted_signal"][mask]
    np.testing.assert_allclose(fit["residual"][mask], residual)
    assert np.isnan(fit["residual"][~mask]).all()
    assert fit["rms"] == pytest.approx(np.sqrt(np.mean(residual ** 2)), rel=1e-12)
    assert fit["normalized_rms"] == pytest.approx(fit["rms"] / np.ptp(data[mask]), rel=1e-12)
    centered = data[mask] - data[mask].mean()
    assert fit["r2"] == pytest.approx(1 - np.sum(residual ** 2) / np.sum(centered ** 2), rel=1e-12)
