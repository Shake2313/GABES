"""The SVG default route stays figureless until a figure-backed view is selected."""
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("startup", ["cold", "preloaded-pyplot"])
def test_default_and_legacy_od_routes_remain_figureless(startup):
    # Other tests import pyplot during collection. Measure the normal app entry
    # in a fresh interpreter and stub only the browser's custom-component mount.
    script = """
import sys
from unittest.mock import patch

if sys.argv[1] == "preloaded-pyplot":
    # Use a different noninteractive backend to exercise import order without
    # creating a native window on a Streamlit or pytest thread.
    import matplotlib
    matplotlib.use("svg")
    import matplotlib.pyplot as plt
    assert plt.get_backend().lower() == "svg"

import streamlit as st
from streamlit.testing.v1 import AppTest

with patch.object(st.components.v2, "component", return_value=lambda *a, **kw: {}):
    default = AppTest.from_file("streamlit_app.py", default_timeout=60).run()
    assert not default.exception and not default.error
    assert any(button.label == "Result bundle (JSON)" for button in default.get("download_button"))
    if sys.argv[1] == "cold":
        assert "matplotlib" not in sys.modules

    detail = AppTest.from_file("streamlit_app.py", default_timeout=60)
    detail.query_params["compare"] = "0"
    detail.run()
    assert not detail.exception and not detail.error
    assert not any(widget.label == "Measurement CSV" for widget in detail.get("file_uploader"))
    assert not any(button.label == "Spectrum view" for button in detail.get("button_group"))
    assert detail.button(key="sas_open_csv").label == "Open CSV..."
    if sys.argv[1] == "cold":
        assert "matplotlib" not in sys.modules
    else:
        assert sys.modules["matplotlib"].get_backend().lower() == "agg"
"""
    subprocess.run([sys.executable, "-c", script, startup], cwd=Path(__file__).resolve().parents[1],
                   check=True, timeout=150)


def test_legacy_details_expand_below_spectra_without_replacing_main_export():
    script = """
from unittest.mock import patch
import streamlit as st
from streamlit.testing.v1 import AppTest

with patch.object(st.components.v2, "component", return_value=lambda *a, **kw: {}):
    app = AppTest.from_file("streamlit_app.py", default_timeout=60)
    app.query_params["scheme"] = "lambda"
    app.run()

    def inspect(opened):
        assert not app.error and not app.exception
        groups = app.get("button_group")
        assert not any(g.label == "Spectrum view" for g in groups)
        # AppTest represents single-selection buttons as lists on rerun.
        for group in groups:
            group.set_value([group.value] if group.value is not None else [])
        details, = [g for g in groups if g.key == "lambda___details"]
        assert details.options[0].content == "Single-condition details (legacy)"
        bundles = [b.proto.id for b in app.get("download_button") if b.label == "Result bundle (JSON)"]
        assert len(bundles) == 1 + opened
        assert bundles[0].endswith("download_bundle_lambda")
        if opened:
            assert bundles[1].endswith("download_bundle_lambda_single-condition")
        return details

    button = inspect(False)
    button.set_value([button.options[0].content]).run()
    inspect(True).set_value([]).run()
    inspect(False)
    linked = AppTest.from_file("streamlit_app.py", default_timeout=60)
    linked.query_params.update(scheme="lambda", compare="0")
    app = linked.run()
    inspect(True).set_value([]).run()
    inspect(False)
    assert "compare" not in app.query_params
"""
    subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[1],
                   check=True, timeout=150)
