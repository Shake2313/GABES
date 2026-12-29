"""Saturated amplifier, its laws and its spontaneous emission.

    python -m pytest -q tests/test_optical_amplifier.py

Constraint numbers are those of docs/sabes_ta/design.md, section 4. The values of
`reference_values.json` were calculated with mpmath to 30 digits, without SciPy.
"""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from gabes import constants
from gabes import optical_amplifier as oa

REFERENCE = json.loads(
    (Path(__file__).resolve().parents[1] / "references" / "tapered_amplifiers"
     / "reference_values.json").read_text(encoding="utf-8"))
NU = constants.C_LIGHT / 794.979e-9
# The default numbers of the SABES chain, used here as an example.
ONE_POLE = oa.OnePoleLaw(0.5, 1.05, 0.020)
CURRENT = 2.5


def _distributed(gain, saturation_w, current=2.5, transparency=0.5):
    """A distributed law with this small-signal gain at ``current``."""
    slope = saturation_w * math.log(gain) / (current - transparency)
    return oa.DistributedLaw(transparency, slope, saturation_w)


# ---------------------------------------------------------------- laws

@pytest.mark.parametrize("law", (ONE_POLE, _distributed(100.0, 0.35)))
def test_c01_output_rises_and_is_concave(law):
    inputs = np.geomspace(1e-6, 1.0, 60)
    outputs = np.array([law.output_w(CURRENT, p) for p in inputs])
    assert law.output_w(CURRENT, 0.0) == 0.0
    assert np.all(np.diff(outputs) > 0.0)
    slopes = np.diff(outputs) / np.diff(inputs)
    assert np.all(np.diff(slopes) < 0.0)


def test_c01_each_law_keeps_its_own_limit():
    one, other = ONE_POLE, _distributed(100.0, 0.35)
    for power in (1e-4, 0.02, 1.0, 50.0):
        assert one.output_w(CURRENT, power) < one.max_power_w(CURRENT)
        assert other.output_w(CURRENT, power) - power < other.max_added_power_w(CURRENT)
    # The distributed output itself has no upper limit.
    assert other.output_w(CURRENT, 50.0) > other.max_added_power_w(CURRENT)
    assert other.output_w(CURRENT, 50.0) - 50.0 == pytest.approx(
        other.max_added_power_w(CURRENT), rel=0.01)


def test_below_threshold_and_transparency():
    assert ONE_POLE.output_w(0.4, 0.02) == 0.0
    assert ONE_POLE.current_sensitivity(0.4, 0.02) == math.inf
    absorbing = _distributed(100.0, 0.35)
    assert 0.0 < absorbing.output_w(0.2, 0.02) < 0.02
    assert absorbing.output_w(0.5, 0.02) == pytest.approx(0.02, rel=1e-14)


def test_c02_one_photon_per_electron():
    assert oa.power_per_current_limit(NU) == pytest.approx(
        REFERENCE["power_per_current_limit_w_per_a"], rel=1e-12)
    assert ONE_POLE.slope_w_per_a / oa.power_per_current_limit(NU) == pytest.approx(
        0.67, abs=0.005)


def test_c03_small_signal_gain():
    gain = ONE_POLE.small_signal_gain(CURRENT)
    assert gain == pytest.approx(105.0) and 10 * math.log10(gain) == pytest.approx(20.2, abs=0.02)
    for law in (ONE_POLE, _distributed(100.0, 0.35)):
        assert law.output_w(CURRENT, 1e-12) / 1e-12 == pytest.approx(
            law.small_signal_gain(CURRENT), rel=1e-6)


@pytest.mark.parametrize("row", REFERENCE["saturation"], ids=lambda row: row["id"])
def test_c04_distributed_law_equals_the_30_digit_values(row):
    law = _distributed(row["small_signal_gain"], row["saturation_output_mw"] * 1e-3)
    assert law.output_w(CURRENT, row["input_mw"] * 1e-3) == pytest.approx(
        row["output_mw"] * 1e-3, rel=1e-12)


def test_distributed_law_obeys_its_equation_far_from_the_reference_range():
    for gain, power in ((3.0, 1e-9), (1e4, 1e-6), (1e4, 10.0), (0.3, 0.1)):
        law = oa.DistributedLaw(2.0, abs(0.7 * math.log(gain)), 0.35)
        current = 2.5 if gain > 1.0 else 1.5
        assert law.small_signal_gain(current) == pytest.approx(gain, rel=1e-12)
        out = law.output_w(current, power)
        left = math.log(gain * power / out)
        assert left == pytest.approx((out - power) / 0.35, rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("saturation_mw, expected", (
    (6.71, (9.1, 13.1, 15.2, 10.5, -13.7)), (20.0, (1.7, 2.9, 4.5, 4.1, -8.8))))
def test_c04_the_two_laws_differ_by_up_to_fifteen_percent(saturation_mw, expected):
    """Equal small-signal gain of 100 and equal output at 20 mW."""
    saturation = saturation_mw * 1e-3
    one = oa.OnePoleLaw(0.5, 100.0 * saturation / 2.0, saturation)
    out = one.output_w(CURRENT, 0.020)
    other = _distributed(100.0, (out - 0.020) / math.log(100.0 * 0.020 / out))
    assert other.output_w(CURRENT, 0.020) == pytest.approx(out, rel=1e-12)
    for power, percent in zip((1e-3, 2e-3, 5e-3, 10e-3, 40e-3), expected):
        ratio = one.output_w(CURRENT, power) / other.output_w(CURRENT, power)
        assert 100.0 * (ratio - 1.0) == pytest.approx(percent, abs=0.06)


# ---------------------------------------------------------------- two points

def test_c05_two_inputs_give_the_saturation_of_published_chips():
    saturation, top = oa.one_pole_from_two_points(0.012, 0.404, 0.020, 0.467)
    assert (saturation, top) == (pytest.approx(6.11e-3, abs=6e-6), pytest.approx(0.610, abs=1e-3))
    # 20 dB for weak light, 14 dB at 20 mW: the gain ratio alone gives P_sat.
    ratio = 10 ** 0.6
    saturation = 0.020 / (ratio - 1.0)
    assert (saturation, 100.0 * saturation) == (
        pytest.approx(6.71e-3, abs=6e-6), pytest.approx(0.671, abs=1e-3))


@pytest.mark.parametrize("p1, p2", ((1e-3, 4e-2), (0.012, 0.020), (0.040, 0.002)))
def test_c05_inversions_return_what_made_the_points(p1, p2):
    outputs = [ONE_POLE.output_w(CURRENT, p) for p in (p1, p2)]
    assert oa.one_pole_from_two_points(p1, outputs[0], p2, outputs[1]) == (
        pytest.approx(0.020, rel=1e-12), pytest.approx(2.1, rel=1e-12))
    law = _distributed(100.0, 0.35)
    outputs = [law.output_w(CURRENT, p) for p in (p1, p2)]
    assert oa.distributed_from_two_points(p1, outputs[0], p2, outputs[1]) == (
        pytest.approx(0.35, rel=1e-12), pytest.approx(100.0, rel=1e-12))


def test_c05_inversions_refuse_points_without_saturation():
    for invert in (oa.one_pole_from_two_points, oa.distributed_from_two_points):
        with pytest.raises(ValueError, match="gain does not fall"):
            invert(0.01, 0.1, 0.02, 0.2)
        with pytest.raises(ValueError, match="gain does not fall"):
            invert(0.01, 0.1, 0.02, 0.25)
        for points in ((0.01, 0.1, 0.01, 0.2), (0.01, 0.2, 0.02, 0.1), (0.0, 0.0, 0.02, 0.1)):
            with pytest.raises(ValueError, match="two different inputs"):
                invert(*points)
    with pytest.raises(ValueError, match="added power does not rise"):
        oa.distributed_from_two_points(0.01, 0.1, 0.02, 0.105)


# ---------------------------------------------------------------- sensitivities

def test_c06_share_of_an_input_change_that_passes():
    share = ONE_POLE.input_sensitivity(CURRENT, 0.038)
    assert share == pytest.approx(0.345, abs=5e-4)
    assert 20 * math.log10(share) == pytest.approx(-9.25, abs=0.01)
    published = oa.OnePoleLaw(0.5, 1.0, 6.4e-3).input_sensitivity(CURRENT, 0.038)
    assert published == pytest.approx(0.144, abs=5e-4)
    assert 20 * math.log10(published) == pytest.approx(-16.8, abs=0.05)


@pytest.mark.parametrize("law", (ONE_POLE, _distributed(100.0, 0.35), _distributed(3.0, 0.1)))
@pytest.mark.parametrize("current, power", ((0.9, 1e-3), (2.5, 0.038), (3.0, 0.2)))
def test_sensitivities_are_the_derivatives_of_the_output(law, current, power):
    step = 1e-5
    by_input = (math.log(law.output_w(current, power * math.exp(step)))
                - math.log(law.output_w(current, power * math.exp(-step)))) / (2 * step)
    by_current = (math.log(law.output_w(current + step, power))
                  - math.log(law.output_w(current - step, power))) / (2 * step)
    assert law.input_sensitivity(current, power) == pytest.approx(by_input, rel=1e-7)
    assert law.current_sensitivity(current, power) == pytest.approx(by_current, rel=1e-7)


def test_c07_current_noise():
    for asd, level in ((1e-6, -126.0), (1e-7, -146.0), (1e-8, -166.0)):
        rin = (asd * ONE_POLE.current_sensitivity(CURRENT, 0.038)) ** 2
        assert 10 * math.log10(rin) == pytest.approx(level, abs=0.03)


def test_c08_one_input_power_leaves_saturation_and_slope_open():
    """Two very different amplifiers with one output curve at 38 mW."""
    share = 0.038 / (0.038 + 0.020)
    slope = 1.05 * share * (0.038 + 6.4e-3) / 0.038
    other = oa.OnePoleLaw(0.5, slope, 6.4e-3)
    assert slope == pytest.approx(0.804, abs=1e-3)
    for current in (0.7, 1.5, 2.5):
        assert other.output_w(current, 0.038) == pytest.approx(
            ONE_POLE.output_w(current, 0.038), rel=1e-12)
    kept = [law.output_w(CURRENT, 0.019) / law.output_w(CURRENT, 0.038)
            for law in (ONE_POLE, other)]
    assert kept == [pytest.approx(0.744, abs=1e-3), pytest.approx(0.874, abs=1e-3)]


@pytest.mark.parametrize("arguments", ((0.5, 0.0, 0.02), (0.5, 1.0, 0.0), (-0.1, 1.0, 0.02),
                                       (0.5, math.nan, 0.02), (math.nan, 1.0, 0.02)))
def test_laws_refuse_impossible_numbers(arguments):
    for law in (oa.OnePoleLaw, oa.DistributedLaw):
        with pytest.raises(ValueError):
            law(*arguments)
