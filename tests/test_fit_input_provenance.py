"""Display and fitting signal provenance is recorded (DAG R07a)."""
import io

import numpy as np
import pytest

from gabes.experimental_alignment import AxisAlignment
from gabes.experimental_csv import (
    RAW_BRANCH_SOURCE, TRACE_SOURCE_DENOISED, TRACE_SOURCE_RAW, fit_input_caption, load_experimental_csv)
from gabes.od_measurement import load_measurement, prepare_measurement_upload
from gabes.od_model import ODConditions, evaluate_od_display
from gabes.od_profile_fit import fit_od_profile

GHZ = 2 * np.pi * 1e9


def peak_csv(width_samples):
    # Review case: broad dip plus a Lorentzian peak W samples wide, seed 0.
    x = np.arange(-200., 201.)
    rng = np.random.default_rng(0)
    y = 1 - .3 * np.exp(-.5 * (x / 60) ** 2) + rng.normal(0, .001, x.size)
    y = y + .08 / (1 + (2 * x / width_samples) ** 2)
    text = "x,y\n" + "\n".join(f"{float(a)!r},{float(b)!r}" for a, b in zip(x, y))
    return text.encode(), x, y


@pytest.mark.parametrize("width", [1, 2, 12])
def test_denoised_display_trace_is_labelled_and_raw_is_kept(width):
    payload, x, y = peak_csv(width)
    trace = load_experimental_csv(payload)
    record = trace.transmission_provenance
    assert record["source"] == TRACE_SOURCE_DENOISED and record["denoise_enabled"]
    assert record["smoothing_window_max"] >= 1
    assert record["smoothing_windows"] == list(trace.correction.smoothing_windows)
    assert record["raw_samples_preserved"] and record["raw_branch_count"] == len(trace.branches)
    np.testing.assert_array_equal(trace.raw_signal, y)
    np.testing.assert_array_equal(np.concatenate([b.raw_signal for b in trace.branches]), y)
    center = int(np.flatnonzero(x == 0)[0])
    raw_height = trace.calibrate_signal(trace.raw_signal)[center]
    if width == 1:
        # The record matters: smoothing visibly flattens a one-sample peak.
        assert trace.transmission[center] < raw_height - .02
    assert "noise-corrected display trace" in fit_input_caption(record)


def test_raw_display_trace_is_labelled_raw():
    payload, _, y = peak_csv(2)
    trace = load_experimental_csv(payload, denoise=False)
    record = trace.transmission_provenance
    assert record["source"] == TRACE_SOURCE_RAW and not record["denoise_enabled"]
    assert record["filter"] is None and record["smoothing_windows"] == []
    np.testing.assert_array_equal(trace.raw_signal, y)
    assert fit_input_caption(record).startswith("Fit input: the raw samples")


def test_raw_branch_caption_names_the_physical_od_input():
    assert "one acquisition branch" in fit_input_caption({"source": RAW_BRANCH_SOURCE})


@pytest.mark.parametrize("denoise", [True, False])
def test_profile_fit_records_the_signal_it_consumed(denoise):
    conditions = ODConditions("Rb (natural)", "D2", 50., 12.5, "od_weak_exact_voigt_transit_v1")
    x = np.linspace(-4.7, 5.3, 401)
    grid = np.linspace(-6., 6., 2001)
    y = np.interp(x, grid, evaluate_od_display(conditions, grid * GHZ).transmission)
    buffer = io.StringIO()
    np.savetxt(buffer, np.column_stack((x, y)), delimiter=",", header="native,detector", comments="")
    trace = load_measurement(prepare_measurement_upload(buffer.getvalue().encode("utf-8")),
                             mode="fraction", x_unit="arbitrary", denoise=denoise)
    fit = fit_od_profile(trace, conditions.to_params(), AxisAlignment(), (x[0], x[-1]),
                         theory_range_ghz=(-6., 6.))
    assert fit.input_provenance == trace.transmission_provenance
    assert fit.input_provenance["source"] == (TRACE_SOURCE_DENOISED if denoise else TRACE_SOURCE_RAW)
