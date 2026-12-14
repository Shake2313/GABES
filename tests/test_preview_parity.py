import numpy as np

from gabes_lab.tools import preview_parity as pp


def test_identical_curves_have_no_displacement_gaps_or_feature_changes():
    x = np.linspace(-1, 1, 201)
    y = np.exp(-x ** 2 / 0.01)
    result = pp._compare(x, y, y.copy(), 1000, 400)
    assert result["max_px"] == 0 and result["gap_mismatch"] == 0
    assert result["extrema"] >= 1 and result["missed"] == result["spurious"] == 0


def test_offsets_gaps_and_lost_features_are_counted_in_screen_pixels():
    x = np.linspace(-1, 1, 201)
    ref = np.exp(-x ** 2 / 0.001)
    span = 1.1 * np.ptp(ref)             # autoscale with the 5 % margins
    shifted = ref + span / 400           # one device pixel on a 400 px plot
    assert abs(pp._compare(x, ref, shifted, 1000, 400)["max_px"] - 1) < 1e-9
    holed = ref.copy()
    holed[10:13] = np.nan
    assert pp._compare(x, ref, holed, 1000, 400)["gap_mismatch"] == 3
    flat = np.zeros_like(ref)
    assert pp._compare(x, ref, flat, 1000, 400)["missed"] >= 1


def test_preview_curves_on_another_grid_keep_their_gaps():
    x_ref = np.linspace(0, 1, 11)
    x = np.linspace(0, 1, 6)
    y = x.copy()
    y[2] = np.nan
    out = pp._on_grid(x_ref, x, y)
    assert np.isnan(out[3:6]).all() and np.allclose(out[:3], x_ref[:3])


def test_native_preview_case_matches_precision_exactly():
    result = pp.measure("lambda_default", repeat=1)
    assert result["supported"] and result["method"] == "Single condition"
    for view in result["curves"][0]["viewports"].values():
        assert view["max_px"] == 0 and view["gap_mismatch"] == 0


def test_gap_edges_are_not_features_and_flank_jitter_stays_small():
    x = np.linspace(-1, 1, 401)
    ref = np.tanh(x / 0.02)
    holed = ref.copy()
    holed[150:160] = np.nan
    assert pp._extrema(holed * 100, x * 500) == []
    shifted = np.tanh((x - 0.0025) / 0.02)   # half a sample sideways on a steep edge
    result = pp._compare(x, ref, shifted, 1000, 400)
    assert result["max_euclid_px"] < result["max_px"]


def test_zoom_windows_follow_a_graded_grid():
    x = np.concatenate([np.linspace(-50, -1, 50), np.linspace(-1, 1, 201)[1:-1], np.linspace(1, 50, 50)])
    y = 1 / (1 + (x / 0.1) ** 2)
    (lo, hi), = pp._zoom_windows(x, y)
    assert 1.1 < hi - lo < 1.3              # ±3 FWHM of a 0.2-wide peak


def test_isolated_points_between_gaps_compare_to_themselves():
    x = np.linspace(0, 1, 9)
    y = np.array([0, 5, np.nan, 3, np.nan, 7, np.nan, 2, 9.])
    assert pp._compare(x, y, y.copy(), 1000, 400)["max_euclid_px"] == 0
