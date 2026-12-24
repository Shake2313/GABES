"""Opt-in detector model: arm delays and ``A + B f^2`` electronics."""
import numpy as np
import pytest

import test_noise_reference_pins as pins
from gabes import detection
from gabes.quantum.contracts import AnalysisFrequencyAxis
from gabes.quantum.readout import DetectorResponse, bright_seed_intensity_difference

RF = np.array([1e6, 5e6, 20e6])


def test_defaults_are_the_flat_detector():
    model = DetectorResponse.from_model(RF, [.9, .8], source="test")
    plain = DetectorResponse(AnalysisFrequencyAxis.from_hz(RF), [.9, .8], np.ones((3, 2)), 1., np.zeros(3), "test")
    for name in ("current_response", "electronics_difference_psd_A2_Hz", "transmissions"):
        np.testing.assert_array_equal(getattr(model, name), getattr(plain, name))


def test_delay_sign_is_a_later_current():
    """A cosine current delayed by tau keeps its amplitude and gains phase +2 pi f tau."""
    f, tau = 4e6, 30e-9
    t = np.arange(4000)/4000/f
    transform = lambda current: 2*np.mean(current*np.exp(2j*np.pi*f*t))
    ratio = transform(np.cos(2*np.pi*f*(t-tau)))/transform(np.cos(2*np.pi*f*t))
    assert detection.delayed_arm_response([f], [0., tau])[0, 1] == pytest.approx(ratio, rel=1e-10)


def test_only_the_delay_difference_matters_and_it_costs_squeezing():
    def level(delays):
        detector = DetectorResponse.from_model(RF, [.9, .8], source="test", delays_s=delays)
        return bright_seed_intensity_difference(pins._ideal(9.), 1e6, detector)[0].quantum_ratio

    np.testing.assert_allclose(level((7e-9, 12e-9)), level((0., 5e-9)), rtol=1e-12)
    # Closed form: gains of an ideal amplifier, |ep G - ec (G-1) e^{i phi}|^2.
    gain, ep, ec = 9., .9, .8
    seed = ep*gain-ec*(gain-1)*np.exp(2j*np.pi*RF*5e-9)
    expected = 1+(2*np.abs(seed)**2-2*ep*ep*gain)/(ep*gain+ec*(gain-1))
    np.testing.assert_allclose(level((0., 5e-9)), expected, rtol=1e-12)


def test_amplifier_noise_adds_over_the_same_shot_noise():
    noiseless = DetectorResponse.from_model(RF, [.9, .8], source="test")
    noisy = DetectorResponse.from_model(RF, [.9, .8], source="test", white_noise_A2_Hz=2e-25,
                                        quadratic_noise_A2_Hz3=3e-39)
    a, b = (bright_seed_intensity_difference(pins._ideal(9.), 5e6, d)[0] for d in (noiseless, noisy))
    np.testing.assert_array_equal(a.quantum_ratio, b.quantum_ratio)
    expected = (2e-25+3e-39*RF**2)/a.sql_psd_A2_Hz
    np.testing.assert_allclose(b.total_ratio-a.total_ratio, expected, rtol=1e-9)
    assert np.all(np.diff(expected) > 0)


def test_invalid_models_are_refused():
    with pytest.raises(ValueError):
        detection.amplifier_noise_psd(RF, -1e-25)
    with pytest.raises(ValueError):
        detection.delayed_arm_response(RF, [0., np.nan])
    with pytest.raises(ValueError):
        detection.delayed_arm_response(RF, [0.])
