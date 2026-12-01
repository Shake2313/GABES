"""Numerical and export guards for the SAS-only test calibration."""

import numpy as np
import pytest

from gabes.od_measurement import load_measurement, prepare_measurement_upload
from gabes_lab.tools.sas_frequency_calibration import (
    Anchor, calibrate, fit_axis, transition_marker,
)


def test_rb85_and_rb87_markers_use_one_origin():
    _, rb85_low = transition_marker("D1", "Rb85", 2, 2)
    _, rb85_cross = transition_marker("D1", "Rb85", 2, [2, 3])
    _, rb85_high = transition_marker("D1", "Rb85", 2, 3)
    _, rb87_low = transition_marker("D1", "Rb87", 1, 1)
    assert rb85_high - rb85_low == pytest.approx(361.581)
    assert rb85_cross == pytest.approx((rb85_low + rb85_high) / 2)
    assert rb87_low - rb85_low == pytest.approx(2280.395, abs=0.02)
    with pytest.raises(ValueError, match="dipole-forbidden"):
        transition_marker("D2", "Rb85", 3, 1)


@pytest.mark.parametrize("sign,direction", [(1, "increasing"), (-1, "decreasing")])
def test_holdout_does_not_change_the_axis(sign, direction):
    def exact(t):
        return sign * (100 * t + 2 * t**2)

    anchors = [Anchor(str(t), t, exact(t)) for t in (0, 2, 6)]
    anchors.insert(2, Anchor("check", 4, exact(4) + 7, "holdout"))
    model, report = fit_axis(anchors, 2, direction)
    assert model(np.arange(7)) == pytest.approx(exact(np.arange(7)), abs=1e-10)
    assert report["fit_residual_dof"] == 0
    assert report["anchors"][2]["residual_mhz"] == pytest.approx(-7)
    assert report["anchors"][2]["inside_fit_span"]


def test_rejects_reversal_and_underconstrained_cubic():
    ordered = [Anchor(str(t), t, f) for t, f in [(0, 0), (1, 1), (2, 10), (3, 20)]]
    with pytest.raises(ValueError, match="reverses or flattens"):
        fit_axis(ordered[:3], 2, "increasing")
    with pytest.raises(ValueError, match="at least 5 fit anchors"):
        fit_axis(ordered, 3, "increasing")
    with pytest.raises(ValueError, match="disagree"):
        fit_axis(ordered, 2, "decreasing")


def test_cubic_detects_interior_reversal_even_with_positive_end_slopes():
    times = np.array([-3.0, -2.0, 0.0, 2.0, 3.0])
    frequency = times**3 - times
    anchors = [Anchor(str(t), t, f) for t, f in zip(times, frequency)]
    with pytest.raises(ValueError, match="reverses or flattens"):
        fit_axis(anchors, 3, "increasing")


def test_windowed_scope_export_preserves_signal_and_clips_extrapolation(tmp_path):
    source = tmp_path / "test.csv"
    time = np.arange(-2.0, 12.01, 0.05)
    centers = [-1.0, 8.0, 8.57, 9.1]
    sas = 0.01 * time + sum(np.exp(-((time - center) / 0.14)**2) for center in centers)
    detector = 0.5 + time / 100
    with source.open("w", encoding="utf-8") as stream:
        stream.write("Scope capture\nx-axis,1,2,3,4\nsecond,Volt,Volt,Volt,Volt\n-0.003,,,,\n")
        np.savetxt(stream, np.column_stack((time / 1000, sas, time * 0, detector, time * 0)),
                   delimiter=",")
    config = {
        "line": "D1", "time_column": "x-axis", "time_unit": "s",
        "sas_column": "1", "signal_column": "3", "direction": "increasing",
        "branch_ms": [-2, 12], "export_ms": [-0.5, 11],
        "anchors": [
            {"isotope": "Rb85", "ground_f": 3, "excited_f": 3, "window_ms": [-1.3, -0.7]},
            {"isotope": "Rb85", "ground_f": 2, "excited_f": 2, "window_ms": [7.8, 8.2]},
            {"isotope": "Rb85", "ground_f": 2, "excited_f": [2, 3], "window_ms": [8.4, 8.8]},
            {"isotope": "Rb85", "ground_f": 2, "excited_f": 3, "window_ms": [8.9, 9.3]},
        ],
    }
    output = tmp_path / "out"
    report = calibrate(source, config, 2, output, plot=False)
    assert [a["time_ms"] for a in report["anchors"]] == pytest.approx(centers, abs=0.02)
    assert report["fit_residual_dof"] == 0
    assert report["export_ms"][0] == pytest.approx(-0.5)
    assert report["export_ms"][1] <= report["fit_span_ms"][1] < 11
    axis = np.loadtxt(output / "axis.csv", delimiter=",", skiprows=1)
    assert axis[:, 3] == pytest.approx(0.5 + axis[:, 0] / 100)
    exported = output / "od_input.csv"
    upload = prepare_measurement_upload(exported.read_bytes())
    assert upload.x_unit == "GHz"
    parsed = load_measurement(upload, denoise=False)
    assert parsed.detuning == pytest.approx(axis[:, 1])
    assert parsed.raw_signal == pytest.approx(axis[:, 3])
    assert not parsed.is_absolute_transmission
