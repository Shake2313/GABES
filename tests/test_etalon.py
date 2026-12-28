"""Etalon optics against the constraints in docs/sabes_etalon/design.md, section 4.

    python -m pytest -q tests/test_etalon.py

Each test name carries the constraint it checks (C01-C26).
"""
import math

import numpy as np
import pytest

from gabes import etalon
from sabes import devices

ONE_FSR = np.linspace(-np.pi / 2, np.pi / 2, 20001)


def _equal(reflectivity):
    return etalon.MirrorPair(reflectivity, reflectivity)


def _numeric_width(x, y):
    """Full width at half of the largest value, by interpolation."""
    top = int(np.argmax(y))
    half = y[top] / 2
    return (np.interp(-half, -y[top:], x[top:])
            - np.interp(half, y[:top + 1], x[:top + 1]))


# ---------------------------------------------------------------- shared core

@pytest.mark.parametrize("r", [0.01, 0.3, 0.805, 0.85, 0.9, 0.99])
def test_c01_extremes_and_general_field_agree_with_the_airy_profile(r):
    transmitted = _equal(r).powers(ONE_FSR).transmitted
    assert transmitted.max() == pytest.approx(1.0, rel=1e-9)
    assert transmitted.min() == pytest.approx(((1 - r) / (1 + r)) ** 2, rel=1e-9)
    np.testing.assert_allclose(
        transmitted, etalon.airy(ONE_FSR, _equal(r).coefficient), rtol=1e-9)


@pytest.mark.parametrize("r1, r2", [(0.85, 0.85), (0.7, 0.95), (0.95, 0.7), (0.0, 0.9)])
def test_c02_lossless_etalon_conserves_energy(r1, r2):
    split = etalon.MirrorPair(r1, r2).powers(ONE_FSR)
    np.testing.assert_allclose(split.transmitted + split.reflected, 1.0, atol=1e-12)


def test_c02_loss_absorbs_and_sets_the_peak():
    pair = etalon.MirrorPair(0.9, 0.88, 0.002, 0.004, 0.999)
    split = pair.powers(ONE_FSR)
    assert split.absorbed.min() > 0.0
    assert split.transmitted.max() == pytest.approx(pair.peak_transmission, rel=1e-9)
    # The transmitted power does not depend on the side the light enters.
    other = etalon.MirrorPair(0.88, 0.9, 0.004, 0.002, 0.999).powers(ONE_FSR)
    np.testing.assert_allclose(split.transmitted, other.transmitted, rtol=1e-12)


@pytest.mark.parametrize("r", [0.3, 0.805, 0.85, 0.9])
def test_c03_finesse_is_the_width_of_the_exact_profile(r):
    phase = np.linspace(-np.pi / 2, np.pi / 2, 400001)
    width = _numeric_width(phase, _equal(r).powers(phase).transmitted)
    assert etalon.finesse(r) == pytest.approx(np.pi / width, rel=1e-5)
    assert etalon.finesse(r) == pytest.approx(
        math.pi / (2 * math.asin((1 - r) / (2 * math.sqrt(r)))), rel=1e-12)


def test_c03_reflectivity_coefficient_and_width_convert_back_and_forth():
    assert etalon.finesse(0.85) == pytest.approx(19.288, abs=1e-3)
    for r in (0.0, 1e-9, 0.18, 0.5, 0.85, 0.999):
        assert etalon.reflectivity_from_coefficient(
            etalon.coefficient_from_reflectivity(r)) == pytest.approx(r, rel=1e-12)
    for fwhm in (0.01e9, 0.95e9, 8e9, 16.9e9):
        coefficient = etalon.coefficient_from_fwhm(fwhm, 17e9)
        assert etalon.fwhm_from_coefficient(coefficient, 17e9) == pytest.approx(
            fwhm, rel=1e-7)


def test_c04_width_is_refused_where_no_half_maximum_exists():
    assert etalon.FWHM_MIN_REFLECTIVITY == pytest.approx(0.171573, abs=1e-6)
    with pytest.raises(ValueError, match="no half maximum"):
        etalon.finesse(0.17)
    assert etalon.finesse(0.1716) == pytest.approx(1.0, abs=0.01)
    assert _equal(0.17).powers(np.pi / 2).transmitted > 0.5


@pytest.mark.parametrize("r", [0.3, 0.85, 0.99])
def test_c05_mean_over_one_free_spectral_range(r):
    mean = _equal(r).powers(ONE_FSR[:-1]).transmitted.mean()
    assert mean == pytest.approx((1 - r) / (1 + r), rel=1e-6)


@pytest.mark.parametrize("r", [0.1, 0.85, 0.99])
def test_c06_airy_is_the_sum_of_all_lorentzian_orders(r):
    half = math.log(1 / r) / 2
    orders = np.arange(-20000, 20001) * np.pi
    for phase in (0.0, 0.37, 1.4):
        summed = (1 - r) / (1 + r) * np.sum(half / ((phase - orders) ** 2 + half ** 2))
        assert summed == pytest.approx(
            etalon.airy(phase, etalon.coefficient_from_reflectivity(r)), rel=1e-4)


@pytest.mark.parametrize("r", [0.3, 0.85, 0.95])
def test_c19_phase_slope_at_the_peak(r):
    step = 1e-6
    t, _ = _equal(r).fields(np.array([-step, step]))
    slope = np.angle(t[1] / t[0]) / (2 * step)
    assert slope == pytest.approx((1 + r) / (1 - r), rel=1e-6)


def test_c20_log_slope():
    fsr, fwhm = 17e9, 0.95e9
    coefficient = etalon.coefficient_from_fwhm(fwhm, fsr)
    assert etalon.log_slope(0.0, fsr, coefficient) == 0.0
    # Red side of the half maximum: transmission rises with frequency.
    assert etalon.log_slope(-fwhm / 2, fsr, coefficient) * 1e9 == pytest.approx(
        2.10, abs=0.01)
    detuning = np.linspace(-8.4e9, 8.4e9, 57)
    log_t = lambda nu: np.log(etalon.airy(np.pi * nu / fsr, coefficient))
    numeric = (log_t(detuning + 1e4) - log_t(detuning - 1e4)) / 2e4
    np.testing.assert_allclose(
        etalon.log_slope(detuning, fsr, coefficient), numeric, rtol=1e-5, atol=1e-14)


def test_c22_sabes_filter_uses_this_core():
    """Bit equality with the stored chain is in tests/test_sabes_optics.py."""
    stage = devices.EtalonFilter(17e9, 0.95e9, peak_transmission=1.0)
    rho = etalon.reflectivity_from_coefficient(stage.coefficient_of_finesse)
    offsets = np.linspace(-20e9, 20e9, 401)
    np.testing.assert_allclose(
        [stage.transmission(offset) for offset in offsets],
        _equal(rho).powers(np.pi * offsets / 17e9).transmitted, rtol=1e-9)


@pytest.mark.parametrize("arguments", [
    (1.0, 0.9), (-0.1, 0.9), (0.9, 0.9, 0.2), (0.9, 0.9, -0.01), (0.9, 0.9, 0, 0, 0.0),
    (0.9, 0.9, 0, 0, 1.1)])
def test_impossible_mirrors_are_refused(arguments):
    with pytest.raises(ValueError):
        etalon.MirrorPair(*arguments)
