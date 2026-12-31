"""Balanced-detector section of the SABES page (BD08), driven through the real app.

    python -m pytest -q tests/test_sabes_bpd_ui.py
"""
import re
from pathlib import Path

import numpy as np
import pytest

from gabes import spectrum_analyzer as sa
from gabes_ui.sabes import balanced_detector as ui
from gabes_ui.sabes import page
from sabes import bridge
from sabes.balanced_detector import (BalancedPhotodetector, DiodeArm, MeasuredDetector,
                                     SpectrumTable)
from sabes.calibration import default_calibration
from sabes.detection import DetectionSettings
from sabes.presets import PAPER_PROFILE, profile_settings

ROOT = Path(__file__).resolve().parents[1]
SIM = (111e-6, 109e-6)


@pytest.fixture(scope="module")
def opened():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=300)
    app.query_params["app"] = "sabes"
    app.run()
    assert not app.exception
    return app


def _table(app):
    return next(item.value for item in app.markdown if "| Gain | −3 dB |" in item.value)


def _metric_text(app):
    return " ".join(item.value for item in app.markdown if "Detector clearance" in item.value)


def _rows(text):
    return [[cell.strip() for cell in line.strip("| ").split("|")] for line in text.splitlines()[2:]]


def test_opening_the_page_keeps_the_gain_and_every_solver_input(opened, monkeypatch):
    stored = {name: opened.session_state[page._key(name)] for name in page._defaults()}
    assert stored == page._defaults(PAPER_PROFILE)
    monkeypatch.setattr(page.st, "session_state",
                        {page._key(name): value for name, value in stored.items()})
    settings, detection = page._current()
    assert detection.bpd_gain_v_per_a == 1e5
    keys = [bridge.solve_key(bridge.run(settings, None, d, solve=False).params) for d in (
        detection, profile_settings(PAPER_PROFILE)[1], DetectionSettings(bpd_gain_v_per_a=1e6))]
    assert keys[0] == keys[1]
    group = next(item for item in opened.expander if item.label == "Balanced detector")
    assert group.proto.expanded is False


def test_the_group_shows_five_gains_one_label_and_no_caveat(opened):
    rows = _rows(_table(opened))
    assert [row[0] for row in rows] == ["10³ V/A", "10⁴ V/A", "**10⁵ V/A**", "10⁶ V/A", "10⁷ V/A"]
    assert [row[1] for row in rows] == ["150 MHz", "45 MHz", "4 MHz", "300 kHz", "100 kHz"]
    captions = [item.value for item in opened.caption]
    assert captions.count("Detector values: data sheet") == 1
    source = (ROOT/"gabes_ui/sabes/balanced_detector.py").read_text(encoding="utf-8")
    shown = " ".join(re.findall(r'"([^"]*)"', source)).lower()
    for absent in ("assum", "unknown", "not measured", "estimate", "caution", "ndicative"):
        assert absent not in shown


def test_the_gain_switch_moves_the_clearance_the_window_and_the_mark(opened):
    app = opened
    before, clearance = _table(app), _metric_text(app)
    app.selectbox(key=page._widget_key("bpd_gain_v_per_a")).select(1e6).run()
    assert not app.exception
    after = _table(app)
    # The mark moves; the windows of the five gains are those of the same light.
    assert "**10⁶ V/A**" in after and "**10⁵ V/A**" not in after
    assert after.replace("**", "") == before.replace("**", "")
    assert _metric_text(app) != clearance
    assert any("gain switch 10⁶ V/A" in item.value for item in app.caption)

    # Judged at 100 kHz the slower gains are fast enough.
    assert _rows(after)[3][5] == "too slow"
    app.number_input(key=page._widget_key("bpd_analysis_mhz")).set_value(0.1).run()
    assert _rows(_table(app))[3][5] != "too slow"

    next(button for button in app.button if button.label == "Reset").click().run()
    assert not app.exception and _table(app) == before and _metric_text(app) == clearance
    assert app.selectbox(key=page._widget_key("bpd_gain_v_per_a")).value == 1e5


def test_the_table_judges_the_published_powers():
    calibration = default_calibration()
    own = BalancedPhotodetector.from_calibration(calibration)
    header, rows = ui.window_table(own, SIM, 1e6, calibration)
    assert header[2] == "10 dB clearance from" and header[5] == "Now, 220 µW"
    assert [row[5] for row in rows] == [
        "electronics too high", "electronics too high", "usable", "too slow", "too slow"]
    # 10 dB at 1 MHz needs 56 uW with the A + B f^2 electronics (197 uW with a flat noise).
    assert rows[2][2:5] == ("55.95 µW", "1.811 mW", "probe Monitor output")
    slow = ui.window_table(own, SIM, 5e4, calibration)[1]
    assert [row[5] for row in slow][2:] == ["usable", "usable", "over the limit"]


def test_the_spectrum_ends_where_a_measured_table_ends():
    own = BalancedPhotodetector.from_calibration()
    trace = ui.spectrum(own, SIM)
    low = [values[0] for values in trace.series.values()]
    assert 20*np.log10(low[0]/low[1]) == pytest.approx(own.clearance_db([4e3], SIM)[0], abs=1e-9)
    assert all(ord(char) < 128 for char in trace.y_label+trace.y_unit+trace.x_unit)
    table = SpectrumTable((1e5, 2e6), (4e-14, 5e-14))
    seen = BalancedPhotodetector.from_calibration(measured=MeasuredDetector(1e5, "bench", table))
    dark = ui.spectrum(seen, SIM).series["electronics"]
    assert np.isnan(dark[0]) and np.isnan(dark[-1]) and np.isfinite(dark).any()
    assert ui.route_text(seen) == "Detector values: measured + data sheet"
    assert ui.route_text(BalancedPhotodetector.from_calibration(
        probe=DiodeArm(responsivity_a_per_w=0.6))) == "Detector values: given values + data sheet"


def test_the_power_test_takes_the_dark_at_the_marker(opened, monkeypatch):
    seen = {}
    integrate = sa.three_power_integrated_pw

    def spy(three_power, settings, marker_hz, responsivity):
        seen.update(dark=three_power.dark_case.dark_psd_a2_per_hz, marker_hz=marker_hz)
        return integrate(three_power, settings, marker_hz, responsivity)

    monkeypatch.setattr(sa, "three_power_integrated_pw", spy)
    key = page._widget_key
    opened.selectbox(key=key("instrument")).select("Spectrum analyser").run()
    opened.radio(key=key("sa_mode")).set_value("Bench").run()
    detector = BalancedPhotodetector.from_calibration()
    for marker_mhz in (0.15, 3.5):
        opened.number_input(key=key("sa_bench_marker_mhz")).set_value(marker_mhz).run()
        assert not opened.exception
        assert seen["marker_hz"] == pytest.approx(marker_mhz * 1e6)
        assert seen["dark"] == pytest.approx(float(detector.dark_psd(marker_mhz * 1e6)), rel=1e-12, abs=0)
