"""Fits of modulator measurements on synthetic data (EO09).

    python -m pytest -q tests/test_sabes_eom_scan.py

All data here are made up. Acceptance on real scans belongs to the calibration
campaign.
"""
import math

import numpy as np
import pytest

from gabes import electro_optic as eo
from sabes.calibration import default_calibration
from sabes.eom_scan import (DriveScan, fit_drive_scan, fit_line_powers, read_drive_scan)
from sabes.etalon_scan import Estimate, ScanRefused

F_EOM = 3.0277e9
TRUE = eo.DriveScale(3.4, F_EOM, "port", 0.0)
TOP_DBM = TRUE.reading_dbm(eo.FIRST_ORDER_MAXIMUM)
LOSS_DB = 4.0
INPUT = Estimate(5.0, 0.0)


def _scan(low_db, high_db, seed, points=9, noise=0.02):
    reading = TOP_DBM + np.linspace(low_db, high_db, points)
    power = np.array([INPUT.value * 10 ** (-LOSS_DB / 10)
                      * eo.bessel_j(1, TRUE.index(value)) ** 2 for value in reading])
    draw = np.random.default_rng(seed).normal(0.0, noise, points)
    return DriveScan(reading, power * (1 + draw), noise * power, F_EOM, "bench")


def _pulls(found, truth):
    pulls = [[(e.value - t) / e.sigma for e, t in zip(row, truth)] for row in found]
    return np.mean(pulls, axis=0), np.std(pulls, axis=0, ddof=1)


# ---------------------------------------------------------------- drive scan

@pytest.mark.parametrize("window, relative", (((-10.0, -3.0), 0.028), ((-6.0, 3.0), 0.0046)))
def test_c25_pulls_and_error_of_the_half_wave_voltage(window, relative):
    fits = [fit_drive_scan(_scan(*window, seed), input_power=INPUT) for seed in range(100)]
    mean, spread = _pulls([(f.v_pi_v, f.loss_db) for f in fits], (3.4, LOSS_DB))
    assert np.all(np.abs(mean) < 0.3), mean
    assert np.all((spread > 0.8) & (spread < 1.2)), spread
    error = np.median([f.v_pi_v.sigma / f.v_pi_v.value for f in fits])
    assert error == pytest.approx(relative, rel=0.1)
    assert all(f.turned == (window[1] > 0) for f in fits)


def test_a_drive_scan_gives_a_scale_that_the_chain_can_use():
    fit = fit_drive_scan(_scan(-6.0, 3.0, 1, noise=1e-6))
    assert fit.scale.source == "scan" and fit.scale.chain == "bench"
    assert fit.scale.index(TOP_DBM) == pytest.approx(eo.FIRST_ORDER_MAXIMUM, rel=1e-5)
    assert fit.scale.sigma_db == pytest.approx(
        20 / math.log(10) * fit.v_pi_v.sigma / fit.v_pi_v.value, rel=1e-9)
    assert fit.top_power.value == pytest.approx(
        INPUT.value * 10 ** (-LOSS_DB / 10) * 0.338567, rel=1e-5)
    assert fit.loss_db is None


def test_a_proposal_changes_no_calibration():
    before = default_calibration().value("eom_v_pi_v")
    records = fit_drive_scan(_scan(-6.0, 3.0, 2), input_power=INPUT).proposal("example")
    assert set(records) == {"eom_v_pi_v", "eom_insertion_loss_db"}
    for record in records.values():
        assert record.evidence["role"] == "proposal"
        assert record.evidence["applicability"]["status"] == "unknown"
    assert default_calibration().value("eom_v_pi_v") == before


def test_drive_scans_that_cannot_answer_are_refused():
    with pytest.raises(ScanRefused, match="does not bend"):
        fit_drive_scan(_scan(-45.0, -38.0, 0))
    with pytest.raises(ScanRefused, match="four or more"):
        fit_drive_scan(_scan(-3.0, 3.0, 0, points=3))
    with pytest.raises(ScanRefused, match="positive standard deviation"):
        fit_drive_scan(DriveScan(np.arange(6.0), np.arange(1.0, 7.0), 0.0, F_EOM))
    # An amplifier that compresses by 1.5 dB at the end of the scan.
    clean = _scan(-6.0, 3.0, 0)
    squeezed = clean.reading_dbm + np.linspace(0.0, 1.5, 9) ** 2 / 1.5
    with pytest.raises(ScanRefused, match="compressed amplifier"):
        fit_drive_scan(DriveScan(squeezed, clean.power, 0.2 * clean.sigma, F_EOM))


def test_reading_a_drive_scan():
    text = "dBm;uW\n10.0;1.0\n12.0;1.5\n14.0;2.0\n"
    scan = read_drive_scan(text, F_EOM, relative_sigma=0.02, chain="bench")
    assert scan.reading_dbm.tolist() == [10.0, 12.0, 14.0]
    np.testing.assert_allclose(scan.sigma, [0.02, 0.03, 0.04])
    assert read_drive_scan("1,2,0.1\n3,4,0.2", F_EOM).sigma.tolist() == [0.1, 0.2]
    with pytest.raises(ScanRefused, match="noise per point"):
        read_drive_scan(text, F_EOM)


# ---------------------------------------------------------------- line powers

ORDERS = (-3, -2, -1, 0, 1, 2, 3)


def _lines(lines, seed, orders=ORDERS, noise=0.02):
    draw = np.random.default_rng(seed)
    powers = {n: 7.3 * lines.powers[n] for n in orders}
    sigma = {n: noise * value + 1e-4 for n, value in powers.items()}
    return {n: powers[n] + draw.normal(0.0, sigma[n]) for n in orders}, sigma


@pytest.mark.parametrize("degrees", (60.0, 120.0))
@pytest.mark.parametrize("extinction", (None, 20.0))
def test_c16_line_powers_tell_two_arms_from_one_path(degrees, extinction):
    actual = math.inf if extinction is None else extinction
    arms = eo.two_arm_lines(1.3, -1.3, math.radians(degrees), actual)
    found = []
    for seed in range(100):
        test = fit_line_powers(*_lines(arms, seed), extinction_db=extinction)
        assert test.compatible == ("opposite arms",) and not test.is_phase_modulator
        fit = test.fits["opposite arms"]
        assert fit.apparent == (extinction is None)
        found.append((fit.beta, fit.phase_difference))
    mean, spread = _pulls(found, (1.3, math.radians(degrees)))
    assert np.all(np.abs(mean) < 0.3), mean
    assert np.all((spread > 0.8) & (spread < 1.2)), spread


def test_a_phase_modulator_is_recognised_with_its_index():
    fits = [fit_line_powers(*_lines(eo.phase_lines(1.3), seed)) for seed in range(100)]
    assert all(test.is_phase_modulator for test in fits)
    mean, spread = _pulls([(test.fits["phase"].beta,) for test in fits], (1.3,))
    assert abs(mean[0]) < 0.3 and 0.8 < spread[0] < 1.2
    # Half transmission looks the same, so opposite arms stay possible.
    assert all("opposite arms" in test.compatible for test in fits)
    at_null = fit_line_powers(*_lines(eo.phase_lines(eo.CARRIER_NULL), 0))
    assert at_null.fits["phase"].beta.value == pytest.approx(eo.CARRIER_NULL, abs=0.05)


def test_a_single_driven_arm_needs_the_third_order():
    arm = eo.two_arm_lines(1.6, 0.0, 1.0)
    assert fit_line_powers(*_lines(arm, 0)).compatible == ("single arm",)
    short = fit_line_powers(*_lines(arm, 0, orders=(-2, -1, 0, 1, 2)))
    assert {"opposite arms", "single arm"} <= set(short.compatible)


def test_lines_that_fit_no_modulator_are_reported():
    # A strong harmonic makes the two sides differ.
    uneven = eo.two_tone_lines(1.3, eo.harmonic_index(1.3, -15.0), 0.0)
    assert fit_line_powers(*_lines(uneven, 0)).compatible == ()
    with pytest.raises(ScanRefused, match="order 0, 1 and 2"):
        fit_line_powers({0: 1.0, 1: 0.5}, {0: 0.1, 1: 0.1})
