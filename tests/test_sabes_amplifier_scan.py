"""Fits of amplifier measurements on synthetic data (TA09).

    python -m pytest -q tests/test_sabes_amplifier_scan.py

All data here are made up. Acceptance on a real scan belongs to the calibration campaign.
Constraint numbers are those of docs/sabes_ta/design.md, section 4.
"""
import math

import numpy as np
import pytest

from gabes import optical_amplifier as oa
from sabes.amplifier_scan import (OutputScan, fit_output, read_output_scan, residual_share,
                                  saturation_test)
from sabes.calibration import default_calibration
from sabes.etalon_scan import Estimate, ScanRefused

CURRENTS = (0.8, 1.2, 1.6, 2.0, 2.4)
INPUTS = (0.002, 0.010, 0.040)
TRUE = {"one-pole": oa.OnePoleLaw(0.5, 1.05, 0.0064),
        "distributed": oa.DistributedLaw(0.5, 1.05, 0.35)}


def _numbers(law):
    if isinstance(law, oa.OnePoleLaw):
        return law.threshold_a, law.slope_w_per_a, law.saturation_input_w
    return law.transparency_a, law.slope_w_per_a, law.saturation_output_w


def _scan(law, seed, noise=0.02, currents=CURRENTS, inputs=INPUTS, bend=0.0):
    grid = [(i, p) for i in currents for p in inputs]
    clean = np.array([law.output_w(i - bend * i ** 3, p) for i, p in grid])
    draw = np.random.default_rng(seed).normal(0.0, noise, clean.size)
    current, power = np.array(grid).T
    return OutputScan(current, power, clean * (1.0 + draw), noise * clean)


# ---------------------------------------------------------------- both laws

@pytest.mark.parametrize("name", TRUE)
def test_c05_pulls_of_every_number(name):
    truth = _numbers(TRUE[name])
    pulls = []
    for seed in range(100):
        fit = fit_output(_scan(TRUE[name], seed)).fits[name]
        assert fit.describes_the_data or seed  # one in a thousand may fail
        pulls.append([(e.value - t) / e.sigma for e, t in zip(
            (fit.start_a, fit.slope, fit.saturation_w), truth)])
    mean, spread = np.mean(pulls, axis=0), np.std(pulls, axis=0, ddof=1)
    assert np.all(np.abs(mean) < 0.3), mean
    assert np.all((spread > 0.8) & (spread < 1.2)), spread


@pytest.mark.parametrize("name", TRUE)
def test_a_clean_scan_returns_its_law(name):
    fit = fit_output(_scan(TRUE[name], 0, noise=1e-7)).fits[name]
    assert _numbers(fit.law) == tuple(pytest.approx(v, rel=1e-5) for v in _numbers(TRUE[name]))
    assert fit.slope_at_input is None


def test_c05_two_inputs_agree_with_the_inversion():
    law = TRUE["one-pole"]
    scan = _scan(law, 0, noise=1e-7, inputs=(0.012, 0.020))
    saturation, _ = oa.one_pole_from_two_points(
        0.012, law.output_w(1.2, 0.012), 0.020, law.output_w(1.2, 0.020))
    assert fit_output(scan).fits["one-pole"].saturation_w.value == pytest.approx(
        saturation, rel=1e-4)


# ---------------------------------------------------------------- one input power

def test_c08_one_input_power_gives_only_the_product():
    """Two amplifiers with one curve at 38 mW: the fit must not choose between them."""
    share = 0.038 / 0.058
    laws = (oa.OnePoleLaw(0.5, 1.05, 0.020),
            oa.OnePoleLaw(0.5, 1.05 * share * (0.038 + 0.0064) / 0.038, 0.0064))
    found = [fit_output(_scan(law, 3, inputs=(0.038,))) for law in laws]
    for result in found:
        fit = result.fits["one-pole"]
        assert fit.saturation_w is None and fit.slope is None and fit.law is None
        assert fit.proposal("example") == {}
        assert fit.slope_at_input.value == pytest.approx(1.05 * share, rel=0.03)
        assert result.test.verdict == "not decided" and "input powers" in result.test.reason
    first, second = (result.fits["one-pole"].slope_at_input.value for result in found)
    assert first == pytest.approx(second, rel=1e-9)


def test_inputs_within_a_percent_are_one():
    scan = OutputScan((1, 1.5, 2, 2.5), (0.038, 0.0381, 0.0379, 0.0382), (0.3, 0.6, 1, 1.3), 0.01)
    assert len(scan.inputs) == 1
    assert fit_output(scan).fits["one-pole"].saturation_w is None


# ---------------------------------------------------------------- which law

@pytest.mark.parametrize("inputs, raised", ((INPUTS, 111.0), ((0.010, 0.020, 0.040), 9.0)))
def test_chi_square_of_the_wrong_law_at_one_current(inputs, raised):
    """Gain 100, 14 dB at 20 mW, 1 % noise. The noise is known but not added here."""
    gain = 10 ** 1.4
    saturation = 0.020 * (gain - 1.0) / math.log(100.0 / gain)
    law = oa.DistributedLaw(0.5, saturation * math.log(100.0) / 2.0, saturation)
    outputs = np.array([law.output_w(2.5, p) for p in inputs])
    test = saturation_test(OutputScan(np.full(3, 2.5), inputs, outputs, 0.01 * outputs))
    assert test.freedom == 1
    assert test.chi_square["distributed"] < 1e-9
    assert test.chi_square["one-pole"] == pytest.approx(raised, rel=0.06)
    assert test.saturation_w["distributed"] == pytest.approx(saturation, rel=1e-4)
    assert test.verdict == ("distributed" if raised > 100 else "not decided")


@pytest.mark.parametrize("name", TRUE)
def test_the_right_law_is_found(name):
    verdicts = [saturation_test(_scan(TRUE[name], seed)).verdict for seed in range(40)]
    assert verdicts.count(name) >= 38
    assert "one-pole distributed".replace(name, "").strip() not in verdicts


def test_a_law_is_named_only_where_the_inputs_can_tell():
    narrow = saturation_test(_scan(TRUE["distributed"], 1, inputs=(0.010, 0.020, 0.040)))
    assert narrow.verdict == "not decided" and "factor of 4" in narrow.reason
    high = saturation_test(_scan(TRUE["one-pole"], 1, inputs=(0.020, 0.060, 0.200)))
    assert high.verdict == "not decided" and "below the saturation power" in high.reason
    noisy = saturation_test(_scan(TRUE["distributed"], 1, noise=0.3))
    assert noisy.verdict == "not decided" and "within their noise" in noisy.reason


def test_a_bent_current_dependence_is_not_taken_for_the_wrong_saturation():
    """Heating takes output at high current: the saturation test does not mind."""
    for name, law in TRUE.items():
        result = fit_output(_scan(law, 5, noise=0.005, bend=0.03))
        assert result.test.verdict == name
        assert not result.fits[name].describes_the_data


# ---------------------------------------------------------------- residual light

def test_c26_light_behind_an_opaque_cell():
    for share, depth in ((0.03, 8.0), (0.002, 12.0), (0.03, 5.0)):
        seen = share + (1.0 - share) * math.exp(-depth)
        found = residual_share(Estimate(seen, 1e-4), depth)
        assert found.share.value == pytest.approx(share, rel=1e-9)
        assert abs(seen - share) < found.line_left == math.exp(-depth)
    with pytest.raises(ScanRefused, match="optical depth of 3"):
        residual_share(Estimate(0.03, 1e-4), 3.0)


# ---------------------------------------------------------------- data in, proposals out

def test_proposals_change_no_calibration():
    names = ("ta_threshold_a", "ta_slope_w_per_a", "ta_saturation_w", "ta_ase_fraction")
    before = [default_calibration().value(name) for name in names]
    fits = fit_output(_scan(TRUE["one-pole"], 2)).fits
    records = fits["one-pole"].proposal("example")
    records.update(residual_share(Estimate(0.02, 1e-3), 9.0).proposal("example"))
    assert set(records) == set(names)
    for record in records.values():
        assert record.evidence["role"] == "proposal" and record.provenance == "fitted"
        assert record.evidence["applicability"]["status"] == "unknown"
    assert fits["distributed"].proposal("example") == {}
    assert [default_calibration().value(name) for name in names] == before


def test_reading_a_scan_and_its_table():
    text = "A;mW in;mW out\n1.0;10;100\n1.0;20;150\n2.0;10;300\n2.0;20;450\n"
    scan = read_output_scan(text, 0.02)
    np.testing.assert_allclose(scan.sigma, [0.002, 0.003, 0.006, 0.009])
    table = scan.as_table("example")
    assert table.output_w(1.5, 0.015) == pytest.approx(0.25)
    with pytest.raises(ScanRefused, match="every current with every input"):
        read_output_scan("1,10,100\n1,20,150\n2,10,300", 0.02).as_table("example")
    with pytest.raises(ScanRefused, match="three columns"):
        read_output_scan("1,10\n2,20", 0.02)


@pytest.mark.parametrize("arguments, text", (
    (((1, 2), (0.01, 0.01), (0.1, 0.2), 0.0), "positive standard deviation"),
    (((1, 2), (0.0, 0.01), (0.1, 0.2), 0.01), "inputs must be positive"),
    (((1, 2), (0.01,), (0.1, 0.2), 0.01), "its current and its input"),
    (((1, 1, 2), (0.01, 0.02, 0.01), (0.1, 0.2, 0.3), 0.01), "three or more currents"),
    (((1, 2, 3), (0.01,) * 3, (0.1,) * 3, 0.01), "does not change")))
def test_scans_that_cannot_answer_are_refused(arguments, text):
    with pytest.raises(ScanRefused, match=text):
        fit_output(OutputScan(*arguments))
