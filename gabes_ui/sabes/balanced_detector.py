"""Balanced-detector section of the Detection tab: gain switch, power window, spectra.

Every number comes from `sabes.balanced_detector`. The page owns the session state, as
for the sections of the Power budget tab.
"""
import numpy as np
import streamlit as st

from sabes.balanced_detector import ANALYSIS_FREQUENCY_HZ, GAIN_SETTINGS, gain_map
from sabes.instruments.base import Trace

ROUTE_NAMES = {"measured": "measured", "declared": "given values", "datasheet": "data sheet"}
CLEARANCE_DB = 10.0
#: The gain itself belongs to the detection settings of the page.
DEFAULTS = {"bpd_analysis_mhz": ANALYSIS_FREQUENCY_HZ / 1e6}
GAINS = {gain: f"10{'³⁴⁵⁶⁷'[index]} V/A" for index, gain in enumerate(GAIN_SETTINGS)}


def _power(watts):
    if not np.isfinite(watts):
        return "—"
    scale, unit = (1e3, "mW") if watts >= 1e-3 else (1e6, "µW")
    return f"{watts * scale:.4g} {unit}"


def _frequency(hertz):
    return f"{hertz / 1e6:.4g} MHz" if hertz >= 1e6 else f"{hertz / 1e3:.4g} kHz"


def window_table(detector, powers_w, analysis_hz, calibration):
    """(header, rows): the usable total power at every gain, for the present power split."""
    total, rows = sum(powers_w), []
    for window in gain_map(detector, powers_w, calibration, analysis_frequency_hz=analysis_hz,
                           clearance_db=CLEARANCE_DB):
        at = detector.at_gain(window.gain_v_per_a, calibration)
        if not window.in_band:
            state = "too slow"
        elif total < window.floor_w:
            state = "electronics too high"
        elif window.first_limit.exceeded:
            state = "over the limit"
        else:
            state = "usable"
        name = GAINS[window.gain_v_per_a]
        rows.append((f"**{name}**" if at.setting == detector.setting else name,
                     _frequency(at.corner_hz), _power(window.floor_w), _power(window.ceiling_w),
                     window.first_limit.name, state))
    return ("Gain", "−3 dB", f"{CLEARANCE_DB:.0f} dB clearance from", "Limit at", "First limit",
            f"Now, {_power(total)}"), rows


def spectrum(detector, powers_w):
    """Noise density at the RF output into a high impedance, light and electronics apart."""
    # The band of the present gain and a little beyond; a table of the bench ends earlier.
    frequency = np.geomspace(1e-3, 2.5, 200) * detector.corner_hz
    gain = detector.power_gain(frequency)
    shot = np.sqrt(gain * detector.shot_psd(frequency, powers_w)) * 1e9
    dark = np.sqrt(gain * detector.dark_psd(frequency)) * 1e9
    unit, scale = ("MHz", 1e-6) if detector.corner_hz >= 1e6 else ("kHz", 1e-3)
    return Trace(x=frequency * scale, series={"shot noise": shot, "electronics": dark},
                 x_label="Frequency", x_unit=unit,
                 y_label="RF output noise", y_unit="nV/sqrt(Hz)")


def route_text(detector):
    return "Detector values: " + " + ".join(
        ROUTE_NAMES[name] for name in detector.route_label.split(" + "))


def render(session, detector, powers_w, calibration, *, table, draw):
    """The closed group. ``table`` and ``draw`` are the page's own renderers."""
    with st.expander("Balanced detector", expanded=False):
        left, right, _ = st.columns([1.0, 1.0, 2.0])
        left.selectbox("Gain switch", tuple(GAINS), format_func=GAINS.get,
                       help="Transimpedance of the RF output into a high impedance.",
                       **session.bind("bpd_gain_v_per_a"))
        right.number_input(
            "Analysis frequency [MHz]", min_value=0.001, max_value=150.0, step=0.1, format="%.6g",
            help="Clearance and bandwidth are judged here.",
            **session.bind("bpd_analysis_mhz", float(session.get("bpd_analysis_mhz"))))
        if any(power > 0.0 for power in powers_w):
            st.markdown(table(*window_table(
                detector, powers_w, 1e6 * session.get("bpd_analysis_mhz"), calibration)))
            draw(spectrum(detector, powers_w))
        st.caption(route_text(detector))
