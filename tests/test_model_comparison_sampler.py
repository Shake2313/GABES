"""Shared supplementary-row sampler for refined 2-D comparison maps (lane B)."""
import numpy as np
import pytest

from gabes.model_comparison import (comparison_values, maps_refined, refined_maps,
                                    refinement_values, supplementary_values)


def _row(value, level, x=None):
    x = np.linspace(-10, 10, 201) if x is None else x
    return value, x, np.full(len(x), float(level))


def test_refined_maps_is_scoped_and_yields_to_explicit_values():
    assert not maps_refined()
    with refined_maps():
        assert maps_refined()
        with comparison_values("k", [1.0]):
            assert not maps_refined()
        assert maps_refined()
    assert not maps_refined()


def test_largest_width_weighted_contrast_is_split_first():
    rows = [_row(0, 0), _row(1, .1), _row(2, .9)]   # scores 0.1 and 0.8
    assert refinement_values(rows, 1) == [1.5]
    # 0.8/6 = .133 still beats 0.1/2 = .05: split the same interval three ways.
    assert refinement_values(rows, 2) == pytest.approx([1 + 1/3, 1 + 2/3])


def test_split_score_is_divided_by_n_times_n_plus_one():
    rows = [_row(0, 0), _row(1, .3), _row(2, .9)]   # scores .3 and .6
    # .6/2=.3 -> split B; then B .6/6=.1 < A .3/2=.15 -> split A.
    assert refinement_values(rows, 2) == [.5, 1.5]


def test_width_weighting_uses_condition_spacing():
    rows = [_row(0, 0), _row(4, .2), _row(5, .6)]   # 4*.2=.8 beats 1*.4
    assert refinement_values(rows, 1) == [2.0]


def test_existing_values_unchanged_and_never_returned():
    rows = [_row(v, v * v) for v in (0., 1., 2., 3.)]
    new = refinement_values(rows, 5)
    assert len(new) == 5 and not set(new) & {0., 1., 2., 3.}
    assert all(0 < v < 3 for v in new)


def test_different_grids_compare_only_on_overlap():
    x1, x2 = np.linspace(0, 10, 101), np.linspace(5, 20, 151)
    # Outside the overlap row 2 differs wildly; inside it is identical to row 1.
    y2 = np.where(x2 <= 10, 0., 100.)
    rows = [(0., x1, np.zeros_like(x1)), (1., x2, y2), _row(2., 1., x2)]
    assert refinement_values(rows, 1) == [1.5]
    # No overlap at all is a gap: that interval is skipped.
    far = np.linspace(50, 60, 11)
    assert refinement_values([(0., x1, np.zeros_like(x1)), (1., far, np.ones_like(far))], 3) == []


def test_window_limits_the_compared_positions():
    x = np.linspace(-10, 10, 201)
    y1 = np.where(x > 5, 1., 0.)
    rows = [(0., x, np.zeros_like(x)), (1., x, y1), (2., x, y1 + .1)]   # .25 vs .1 overall
    assert refinement_values(rows, 1) == [.5]
    assert refinement_values(rows, 1, window=(-5, 4)) == [1.5]


def test_unavailable_discrete_and_nonfinite_rows_are_skipped():
    x = np.linspace(0, 1, 11)
    rows = [_row(0, 0), (1., x, None), ("Linked", x, np.ones_like(x)), (True, x, np.ones_like(x)),
            (float("nan"), x, np.ones_like(x)), _row(2, 1.)]
    assert refinement_values(rows, 1) == []  # unavailable 1.0 separates 0.0 and 2.0
    assert refinement_values(rows + [_row(3., 0.)], 1) == [2.5]
    assert refinement_values([_row(0, 0), (1., [0., np.inf], [1., 2.]), _row(2, 1.)], 2) == []
    allnan = (3., np.linspace(-10, 10, 201), np.full(201, np.nan))
    assert refinement_values([_row(2, 1.), allnan], 2) == []


def test_flat_or_empty_inputs_return_nothing():
    assert refinement_values([_row(0, .5), _row(1, .5)], 3) == []
    assert refinement_values([_row(0, 0)], 3) == []
    assert refinement_values([_row(0, 0), _row(1, 1)], 0) == []


def test_supplementary_values_reads_finished_rows_with_null_gaps():
    def series(value, level):
        return dict(parameter=dict(value=value), x=[0., 1., 2.],
                    observables=dict(transmission=[level, None, level]))
    rows = [series(0., 0.), series(1., .1), series(2., .9), dict(parameter=dict(value=3.), x=[0., 1.],
                                                                 observables={})]
    assert supplementary_values(rows, 1) == [1.5]
    rows[1]["observable_x"] = dict(transmission=[4., 5., 6.])
    assert supplementary_values(rows, 1) == []
