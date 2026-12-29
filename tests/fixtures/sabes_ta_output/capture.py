"""Rewrite output.json from the current code. Run by hand, only for a decided value change:

    python -m tests.fixtures.sabes_ta_output.capture
"""
import json
from pathlib import Path

# One current below the threshold, and no light at the input.
CURRENT_A = (0.4, 1.0, 2.5, 3.2)
INPUT_W = (0.0, 0.001, 0.02, 0.038)
CROSSED_DEG = 30.0


def amplifier(current_a):
    """The amplifier of the default source chain at another current."""
    from sabes.calibration import default_calibration
    from sabes.devices import TaperedAmplifier

    value = default_calibration().value
    return TaperedAmplifier(
        current_a=current_a, threshold_a=value("ta_threshold_a"),
        slope_w_per_a=value("ta_slope_w_per_a"), saturation_w=value("ta_saturation_w"),
        m2_out=value("ta_m2_out"), ase_fraction=value("ta_ase_fraction"))


def applied_w(amplifier_, input_w, angle_deg):
    """Output of the stage, whose input polariser passes part of a turned beam."""
    from sabes.beamstate import linear_jones, monochromatic

    beam = monochromatic(input_w, 795e-9, 5e-4).with_jones(linear_jones(angle_deg))
    return amplifier_.apply(beam).total_power_w


def record():
    cases = []
    for current_a in CURRENT_A:
        amp = amplifier(current_a)
        cases.append(dict(
            current_a=current_a, max_power_w=amp.max_power_w,
            line_w=[amp.gain_output_w(p) for p in INPUT_W],
            applied_w=[applied_w(amp, p, 0.0) for p in INPUT_W],
            turned_w=[applied_w(amp, p, CROSSED_DEG) for p in INPUT_W]))
    return cases


if __name__ == "__main__":
    target = Path(__file__).with_name("output.json")
    target.write_bytes((json.dumps(dict(
        source="SABES TaperedAmplifier with the default calibration, public main 5da9e6d",
        input_w=INPUT_W, turned_deg=CROSSED_DEG, cases=record()), indent=1)
        + "\n").encode("ascii"))
