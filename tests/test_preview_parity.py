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
