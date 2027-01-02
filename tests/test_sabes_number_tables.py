"""Rounding and grouping on the SABES screen change no number and hide none (R4, D42).

    python -m pytest -q tests/test_sabes_number_tables.py
"""
import json
from pathlib import Path

import pytest

from gabes_ui.sabes import page
from sabes import bridge, detection
from sabes.apparatus import default_apparatus
from sabes.calibration import default_calibration
from sabes.presets import PAPER_PROFILE
from sabes.session_export import session_json

ROOT = Path(__file__).resolve().parents[1]
GROUPED = {
    "Model and evidence": ("Atomic source status", "Noise model", "Noise evidence", "Gain model",
                           "Gain basis", "Gain evidence", "Gain calibration", "Calculated NF [dB]",
                           "NF (linear)", "Algebraic detection floor"),
    "Beam geometry": ("Cell output end → D-mirror", "Gaussian propagation origin",
                      "Twin radius at D-mirrors", "Pump–twin separation", "Separation margin"),
    "Unwanted EOM light": ("Effective unwanted-mode RIN", "Unwanted-mode fractional RMS",
                           "Unwanted EOM power at detector", "Classical EOM RIN excess",
                           "Shot-noise-only diagnostic", "RIN-loaded diagnostic"),
}
OPEN = ("Noise status", "Margin above electronic noise", "Total power on the detector",
        "Mean post-cell transmission", "Pump leakage input (assumed until measured)",
        "Post-cell transmission", "Power", "Spot radius", "Power density", "Residual pump")


@pytest.fixture(scope="module")
def solved():
    return bridge.run(solve=False)


@pytest.fixture(scope="module")
def app():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=300)
    app.query_params["app"] = "sabes"
    app.run()
    assert not app.exception
    return app


def _rows(block):
    return [line.strip("| ").split(" | ") for item in block.markdown
            for line in item.value.splitlines() if line.startswith("| ")]


def test_the_screen_rounds_and_the_session_file_does_not(solved):
    budget = solved.chain.budget_rows()
    shown = [line.split(" | ")[2] for line in page._budget_table(solved.chain).splitlines()[2:]]
    assert len(shown) == len(budget)
    for text, (_path, _stage, power, _waist) in zip(shown, budget):
        digits = text.split()[0].replace(".", "").lstrip("0")
        assert len(digits) <= 4 or digits[4:].strip("0") == "", text
        assert float(text.split()[0]) == pytest.approx(
            power * (1e3 if text.endswith("mW") else 1e6), rel=6e-4, abs=0)
    saved = json.loads(session_json(
        solved, detection.DetectionSettings(), default_calibration(), default_apparatus(),
        PAPER_PROFILE))["source_power_budget"]
    assert [row["power_w"] for row in saved] == [power for _path, _stage, power, _waist in budget]
    assert any(float(text.split()[0]) * 1e-3 != power
               for text, (_path, _stage, power, _waist) in zip(shown, budget))


def test_detection_keeps_every_row_and_closes_the_background(app):
    tab = next(tab for tab in app.tabs if tab.label == "Detection")
    groups = {group.label: group for group in tab.expander}
    inside = []
    for name, labels in GROUPED.items():
        assert not groups[name].proto.expanded
        names = [row[0] for row in _rows(groups[name])]
        assert set(labels) <= set(names), name
        inside += names
    everything = [row[0] for row in _rows(tab)]
    for label in OPEN:
        assert label in everything and label not in inside
    arms = next(row for row in _rows(tab) if row[0] == "Arm")
    assert arms == ["Arm", "Probe", "Conjugate"]


def test_a_warning_stands_outside_the_tabs_and_the_groups(app):
    """Above the tabs, so that neither a tab nor a closed group can hide it."""
    key = page._key("pump_leakage_dbm")
    before = app.session_state[key]
    app.session_state[key] = 0.0
    app.run()
    assert not app.exception
    everywhere = [item.value for item in app.warning if "residual pump" in item.value]
    assert everywhere
    assert not [item for tab in app.tabs for item in tab.warning
                if "residual pump" in item.value]
    assert all(text[0].isupper() for text in everywhere)
    app.session_state[key] = before
    app.run()


@pytest.mark.parametrize("gain, words", ((0.1, "5.6 dB below the amplifier noise"),
                                         (1.0, "4.3 dB above the amplifier noise")))
def test_clearance_says_below_when_it_is_below(solved, gain, words):
    readout = detection.readout(solved.geometry, solved.chain, (gain, gain), solved.settings,
                                detection.DetectionSettings(pump_leakage_dbm=-200.0),
                                default_calibration())
    assert (readout.clearance_db < 0) == ("below" in words)
    assert [words in text for text in readout.warnings if "amplifier noise" in text] == [True]


def test_a_wide_table_scrolls_in_its_frame_and_touch_targets_are_44_px():
    """Checked in a browser at 390 px; this only keeps the rules from getting lost."""
    from gabes_ui.paths import asset_text
    css = asset_text("ui/sabes.css")
    assert '[data-testid="stMarkdownContainer"]:has(> table) { max-width: 100%; overflow-x: auto; }' in css
    phone = css[css.rindex("@media (max-width: 640px)"):]
    assert "position: sticky" in phone and "min-height: 44px" in phone
    for part in ("stTab", "stRadioOption", "stExpander", "stNumberInputContainer", "stSelectbox"):
        assert part in phone
    frame = (ROOT / "gabes_ui/sabes/components/frontend/index.html").read_text(encoding="utf-8")
    assert "min-width: 44px; min-height: 44px" in frame
