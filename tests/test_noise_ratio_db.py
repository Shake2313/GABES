"""Linear-to-dB noise conversion without a finite stand-in floor (user decision 2026-12-19)."""

import numpy as np

from gabes import observables
from gabes_ui.sabes.page import _noise_db_text


def test_noise_ratio_db_maps_zero_to_minus_inf_and_negative_to_nan():
    out = observables.noise_ratio_dB([1.0, 0.1, 0.0, -1e-18, np.nan, 1e-301])
    np.testing.assert_allclose(out[:2], [0.0, -10.0], atol=1e-14)
    assert out[2] == -np.inf
    assert np.isnan(out[3]) and np.isnan(out[4])
    np.testing.assert_allclose(out[5], -3010.0, rtol=1e-12)
    assert observables.noise_ratio_dB(0.0) == -np.inf


def test_equal_gains_without_loss_report_ideal_zero_not_minus_300_db():
    assert observables.gain_referred_noise_dB(5.0, 5.0, 1.0) == -np.inf
    assert observables.balanced_twin_beam_squeezing_dB(5.0, 5.0, 1.0, 1.0) == -np.inf
    assert observables.balanced_twin_beam_noise(5.0, 5.0, 1.0, 1.0) == 0.0
    readout = observables.seeded_dc_readout(5.0, 5.0, 1.0, 1.0)
    assert readout.readout_db == -np.inf
    assert readout.status == observables.NOISE_STATUS_IDEAL_ZERO


def test_any_detection_loss_restores_the_finite_floor():
    np.testing.assert_allclose(observables.gain_referred_noise_dB(5.0, 5.0, 0.9), -10.0, atol=1e-12)
    readout = observables.seeded_dc_readout(5.0, 5.0, 0.9, 0.9)
    np.testing.assert_allclose(readout.readout_db, -10.0, atol=1e-12)
    assert readout.status == "AVAILABLE_EFFECTIVE_ONLY"


def test_finite_values_are_unchanged_by_the_floor_removal():
    gain = np.array([1.0, 3.0, 15.0, 400.0])
    expected = 10.0 * np.log10(0.87 / (2.0 * gain - 1.0) + 0.13)
    np.testing.assert_array_equal(observables.gain_referred_noise_dB(gain, gain - 1.0, 0.87), expected)


def test_sabes_text_names_the_ideal_zero():
    assert _noise_db_text(-np.inf) == "−∞ dB (ideal zero)"
    assert _noise_db_text(float("nan")) == "unavailable"
    assert _noise_db_text(None) == "unavailable"
    assert _noise_db_text(-3.0) == "-3.00 dB"
