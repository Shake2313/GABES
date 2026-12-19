"""Fit input chosen apart from display smoothing (DAG R07b)."""
import io

import numpy as np
import pytest

from gabes.experimental_alignment import AxisAlignment
from gabes.experimental_csv import (
    CALIBRATION_ABSOLUTE_GAIN_OFFSET, DEFAULT_FIT_INPUT, FIT_INPUTS, FIT_SOURCE_DENOISED,
    FIT_SOURCE_RAW, fit_input_caption, fit_input_signal, load_experimental_csv)
from gabes.od_measurement import load_measurement, prepare_measurement_upload
from gabes.od_model import ODConditions, evaluate_od_display
from gabes.od_profile_fit import fit_od_profile

GHZ = 2 * np.pi * 1e9
ABSOLUTE = dict(calibration_mode=CALIBRATION_ABSOLUTE_GAIN_OFFSET, gain=1.0, offset=0.0)


def _csv(width_samples=None):
    # Review case: broad dip, N(0, .001) noise with seed 0, optional
    # Lorentzian peak .08/[1 + (2x/W)^2] W samples wide.
    x = np.arange(-200., 201.)
    rng = np.random.default_rng(0)
    y = 1 - .3 * np.exp(-.5 * (x / 60) ** 2) + rng.normal(0, .001, x.size)
    if width_samples is not None:
        y = y + .08 / (1 + (2 * x / width_samples) ** 2)
    return ("x,y\n" + "\n".join(f"{float(a)!r},{float(b)!r}" for a, b in zip(x, y))).encode(), x, y


def _retained(fit_input, width, denoise):
    with_peak, x, _ = _csv(width)
    without, _, _ = _csv(None)
    a = fit_input_signal(load_experimental_csv(with_peak, denoise=denoise, **ABSOLUTE), fit_input)[0]
    b = fit_input_signal(load_experimental_csv(without, denoise=denoise, **ABSOLUTE), fit_input)[0]
    center = int(np.flatnonzero(x == 0)[0])
    return (a[center] - b[center]) / .08


@pytest.mark.parametrize("width", [1, 2, 3, 4, 12])
def test_raw_fit_input_keeps_every_peak_width_the_display_trace_smooths(width):
    display = _retained("display", width, denoise=True)
    raw = _retained("raw", width, denoise=True)
    assert raw == pytest.approx(1.0, abs=1e-12)                  # raw samples, exactly
    if width <= 2:
        assert display < .5                                      # review: 45.93 %, 36.45 %
    assert display <= raw + 1e-12


@pytest.mark.parametrize("fit_input", ["raw", "raw_denoised"])
def test_raw_inputs_do_not_follow_the_display_toggle(fit_input):
    payload, _, y = _csv(2)
    on = load_experimental_csv(payload, denoise=True, **ABSOLUTE)
    off = load_experimental_csv(payload, denoise=False, **ABSOLUTE)
    a, record_on = fit_input_signal(on, fit_input)
    b, record_off = fit_input_signal(off, fit_input)
    np.testing.assert_array_equal(a, b)                          # bit for bit
    assert record_on["display_independent"] and record_on["fit_input"] == fit_input
    assert record_on["display_denoise_enabled"] and not record_off["display_denoise_enabled"]
    if fit_input == "raw":
        np.testing.assert_array_equal(a, y)                      # gain 1, offset 0
        assert record_on["source"] == FIT_SOURCE_RAW and record_on["filter"] is None
    else:
        # Same filter as the display trace, chosen for the fit.
        np.testing.assert_array_equal(a, on.transmission)
        assert record_on["source"] == FIT_SOURCE_DENOISED
        assert record_on["smoothing_windows"] == list(on.correction.smoothing_windows)


def test_display_input_is_the_historical_signal_and_default():
    payload, _, _ = _csv(2)
    for denoise in (True, False):
        trace = load_experimental_csv(payload, denoise=denoise)
        values, record = fit_input_signal(trace)
        assert values is trace.transmission and record == trace.transmission_provenance
    assert DEFAULT_FIT_INPUT == "display" and FIT_INPUTS == ("display", "raw", "raw_denoised")
    with pytest.raises(ValueError, match="Unknown fit input"):
        fit_input_signal(trace, "smoothed")


def test_relative_raw_input_is_unclipped_and_differs_only_by_a_positive_affine():
    payload, _, y = _csv(1)
    on = load_experimental_csv(payload, denoise=True)
    off = load_experimental_csv(payload, denoise=False)
    a, record = fit_input_signal(on, "raw")
    b, _ = fit_input_signal(off, "raw")
    assert not record["clipped"]
    slope, intercept = np.polyfit(b, a, 1)
    assert slope > 0 and np.max(np.abs(slope * b + intercept - a)) < 1e-12
    np.testing.assert_allclose(a, on.calibrate_signal(y, clip_relative=False), rtol=0, atol=0)


def test_physical_od_raw_branches_are_unchanged():
    payload, _, y = _csv(2)
    trace = load_experimental_csv(payload, denoise=True, **ABSOLUTE)
    before = [branch.transmission.copy() for branch in trace.branches]
    for fit_input in FIT_INPUTS:
        fit_input_signal(trace, fit_input)
    for branch, old in zip(trace.branches, before):
        np.testing.assert_array_equal(branch.transmission, old)
    np.testing.assert_array_equal(trace.raw_signal, y)


def test_captions_name_the_fit_input():
    assert "chosen for the fit" in fit_input_caption({"source": FIT_SOURCE_RAW})
    assert "independent of display smoothing" in fit_input_caption(
        {"source": FIT_SOURCE_DENOISED, "smoothing_window_max": 7, "hampel_replacements": 0})


def _od_trace(denoise):
    conditions = ODConditions("Rb (natural)", "D2", 50., 12.5, "od_weak_exact_voigt_transit_v1")
    x = np.linspace(-4.7, 5.3, 401)
    grid = np.linspace(-6., 6., 2001)
    y = np.interp(x, grid, evaluate_od_display(conditions, grid * GHZ).transmission)
    y = y + np.random.default_rng(3).normal(0, .002, x.size)
    buffer = io.StringIO()
    np.savetxt(buffer, np.column_stack((x, y)), delimiter=",", header="native,detector", comments="")
    trace = load_measurement(prepare_measurement_upload(buffer.getvalue().encode("utf-8")),
                             mode="fraction", x_unit="arbitrary", denoise=denoise)
    return conditions, x, trace


def test_profile_fit_on_raw_input_ignores_the_display_toggle():
    fits = []
    for denoise in (True, False):
        conditions, x, trace = _od_trace(denoise)
        fit = fit_od_profile(trace, conditions.to_params(), AxisAlignment(), (x[0], x[-1]),
                             {"temp_c": (40., 60.)}, theory_range_ghz=(-6., 6.), fit_input="raw")
        assert fit.input_provenance["fit_input"] == "raw"
        fits.append(fit)
    assert fits[0].condition_values == fits[1].condition_values
    assert fits[0].rmse == fits[1].rmse
    # The default still consumes the display trace.
    conditions, x, trace = _od_trace(True)
    default = fit_od_profile(trace, conditions.to_params(), AxisAlignment(), (x[0], x[-1]),
                             {"temp_c": (40., 60.)}, theory_range_ghz=(-6., 6.))
    assert default.input_provenance == trace.transmission_provenance
    with pytest.raises(ValueError, match="Unknown fit input"):
        fit_od_profile(trace, conditions.to_params(), AxisAlignment(), (x[0], x[-1]),
                       theory_range_ghz=(-6., 6.), fit_input="smooth")
