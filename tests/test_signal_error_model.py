"""Error-model choice for the relative detector map (DAG R06b).

theory ≈ gain·measured + offset. "theory" (default) regresses theory on the
measured signal, "detector" regresses the measured signal on theory and
inverts, "both" is Deming with a known variance ratio σ²(measured)/σ²(theory).
"""
import io

import numpy as np
import pytest

from gabes.experimental_alignment import (
    AFFINE_ERROR_MODELS, DEFAULT_AFFINE_ERROR_MODEL, AxisAlignment, _robust_affine,
    affine_error_record, fit_signal_affine)
from gabes.od_measurement import load_measurement, prepare_measurement_upload
from gabes.od_model import ODConditions, evaluate_od_display
from gabes.od_profile_fit import fit_od_profile

GHZ = 2 * np.pi * 1e9


def test_default_is_the_historical_estimator_bit_for_bit():
    rng = np.random.default_rng(1)
    t = .5 + .2 * np.sin(np.linspace(0, 6, 200))
    m = 2 * t - .3 + rng.normal(0, .02, t.size)
    assert DEFAULT_AFFINE_ERROR_MODEL == "theory"
    assert fit_signal_affine(m, t) == _robust_affine(m, t)
    assert fit_signal_affine(m, t, error_model="theory") == _robust_affine(m, t)


def test_review_example_depends_on_the_regression_direction():
    # Track-B R06: z = 2π k/128, t = .5 + .2 sin z, m = t + .08 cos 7z.
    z = 2 * np.pi * np.arange(128) / 128
    t = .5 + .2 * np.sin(z)
    m = t + .08 * np.cos(7 * z)
    gain, offset = fit_signal_affine(m, t)
    assert gain == pytest.approx(.862069, abs=1e-6) and offset == pytest.approx(.068966, abs=1e-6)
    gain, offset = fit_signal_affine(m, t, error_model="detector")
    assert gain == pytest.approx(1.0, abs=1e-12) and offset == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("model,ratio", [("theory", None), ("detector", None), ("both", .7)])
def test_noiseless_limit_agrees_for_every_model(model, ratio):
    t = .4 + .3 * np.exp(-np.linspace(-3, 3, 300) ** 2)
    m = (t - .1) / 1.7                     # theory = 1.7·m + 0.1 exactly
    gain, offset = fit_signal_affine(m, t, error_model=model, variance_ratio=ratio)
    assert gain == pytest.approx(1.7, rel=1e-12) and offset == pytest.approx(.1, abs=1e-12)


def _known_error_sample(sigma_m, sigma_t, n=20000, seed=4):
    rng = np.random.default_rng(seed)
    truth = rng.uniform(.2, .9, n)          # true transmission
    gain, offset = 1.6, -.25                # truth = gain·m_true + offset
    m = (truth - offset) / gain + rng.normal(0, sigma_m, n)
    t = truth + rng.normal(0, sigma_t, n)
    return m, t, gain, offset


def test_detector_noise_biases_the_default_and_the_detector_model_recovers():
    m, t, gain, offset = _known_error_sample(.04, 0.0)
    default_gain, _ = fit_signal_affine(m, t)
    detector_gain, detector_offset = fit_signal_affine(m, t, error_model="detector")
    assert default_gain < .95 * gain                      # attenuation bias (≈ 0.91)
    assert detector_gain == pytest.approx(gain, rel=.01)
    assert detector_offset == pytest.approx(offset, abs=.01)


def test_model_noise_favours_the_default():
    m, t, gain, offset = _known_error_sample(0.0, .06)
    default_gain, default_offset = fit_signal_affine(m, t)
    detector_gain, _ = fit_signal_affine(m, t, error_model="detector")
    assert default_gain == pytest.approx(gain, rel=.01)
    assert detector_gain > 1.05 * gain


def test_deming_with_the_known_ratio_recovers_both_noises():
    sigma_m, sigma_t = .03, .05
    m, t, gain, offset = _known_error_sample(sigma_m, sigma_t)
    g, o = fit_signal_affine(m, t, error_model="both", variance_ratio=sigma_m**2 / sigma_t**2)
    assert g == pytest.approx(gain, rel=.015) and o == pytest.approx(offset, abs=.01)
    # Its limits are the two one-sided models (robust weights are taken on
    # residuals in different units, hence agreement to 1e-3, not roundoff).
    assert fit_signal_affine(m, t, error_model="both", variance_ratio=1e-12) == pytest.approx(
        fit_signal_affine(m, t), rel=1e-3)
    assert fit_signal_affine(m, t, error_model="both", variance_ratio=1e12) == pytest.approx(
        fit_signal_affine(m, t, error_model="detector"), rel=1e-3)


def test_error_model_arguments_are_checked():
    m, t = np.linspace(0, 1, 5), np.linspace(1, 2, 5)
    with pytest.raises(ValueError, match="Unknown signal error model"):
        fit_signal_affine(m, t, error_model="odr")
    with pytest.raises(ValueError, match="needs variance_ratio"):
        fit_signal_affine(m, t, error_model="both")
    with pytest.raises(ValueError, match="only to the 'both'"):
        fit_signal_affine(m, t, error_model="detector", variance_ratio=1.0)
    with pytest.raises(ValueError, match="finite and positive"):
        fit_signal_affine(m, t, error_model="both", variance_ratio=0.0)
    assert set(AFFINE_ERROR_MODELS) == {"theory", "detector", "both"}
    assert affine_error_record() == dict(error_model="theory", variance_ratio=None, default=True)


def _trace(mode, scale=1.0, offset=0.0):
    conditions = ODConditions("Rb (natural)", "D2", 50., 12.5, "od_weak_exact_voigt_transit_v1")
    x = np.linspace(-4.7, 5.3, 401)
    grid = np.linspace(-6., 6., 2001)
    y = np.interp(x, grid, evaluate_od_display(conditions, grid * GHZ).transmission)
    buffer = io.StringIO()
    np.savetxt(buffer, np.column_stack((x, scale * y + offset)), delimiter=",",
               header="native,detector", comments="")
    trace = load_measurement(prepare_measurement_upload(buffer.getvalue().encode("utf-8")),
                             mode=mode, x_unit="arbitrary", denoise=False)
    return conditions, x, trace


def test_profile_fit_records_the_error_model_and_keeps_the_default():
    conditions, x, trace = _trace("relative", .8, .1)
    assert not trace.is_absolute_transmission
    args = (trace, conditions.to_params(), AxisAlignment(), (x[0], x[-1]))
    default = fit_od_profile(*args, theory_range_ghz=(-6., 6.))
    assert default.signal_error_model == dict(error_model="theory", variance_ratio=None, default=True)
    detector = fit_od_profile(*args, theory_range_ghz=(-6., 6.), error_model="detector")
    assert detector.signal_error_model["error_model"] == "detector"
    # Noise-free synthetic data (only interpolation error): the models agree.
    assert detector.alignment.signal_scale == pytest.approx(default.alignment.signal_scale, rel=1e-4)
    assert detector.alignment.signal_offset == pytest.approx(default.alignment.signal_offset, abs=1e-4)
    with pytest.raises(ValueError, match="needs variance_ratio"):
        fit_od_profile(*args, theory_range_ghz=(-6., 6.), error_model="both")


def test_absolute_data_has_no_affine_error_model():
    conditions, x, trace = _trace("fraction")
    assert trace.is_absolute_transmission
    fit = fit_od_profile(trace, conditions.to_params(), AxisAlignment(), (x[0], x[-1]),
                         theory_range_ghz=(-6., 6.), error_model="detector")
    assert fit.signal_error_model is None
    assert (fit.alignment.signal_scale, fit.alignment.signal_offset) == (1.0, 0.0)
