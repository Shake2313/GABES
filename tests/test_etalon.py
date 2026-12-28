"""Etalon optics against the constraints in docs/sabes_etalon/design.md, section 4.

    python -m pytest -q tests/test_etalon.py

Each test name carries the constraint it checks (C01-C26).
"""
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import pytest

from gabes import etalon
from gabes.constants import C_LIGHT
from gabes.etalon import (CASCADE_RULES, FUSED_SILICA, N_BK7, CascadeStage, MirrorPair, Passband,
                          PhaseSpread, Spacer, air_gap, cascade)
from sabes import devices
from sabes.beamline import build_source_chain

READINGS = {
    row["id"]: row for row in json.loads(
        (Path(__file__).parents[1] / "references" / "etalon_optics"
         / "calculator_readings.json").read_text(encoding="utf-8"))["readings"]}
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


# ---------------------------------------------------------------- materials and tuning

GHZ_PER_DEG2 = (math.pi / 180) ** 2 / 1e9
NU_D1 = C_LIGHT / 794.979e-9
CASES = [("default_951nm", 951e-9, 4.1e-3), ("rb_d1_6mm_r80p5", 794.979e-9, 6.0e-3)]


def test_c07_fused_silica_index_agrees_with_an_independent_measurement():
    """Leviton and Frey, arXiv:0805.0091, table 4: 1.45373 at 0.8 µm and 295 K."""
    assert FUSED_SILICA.index(C_LIGHT / 0.8e-6) == pytest.approx(1.45373, abs=5e-4)
    assert FUSED_SILICA.index(NU_D1) == pytest.approx(1.4534, abs=1e-4)
    assert FUSED_SILICA.group_index(NU_D1) == pytest.approx(1.46731, abs=1e-5)


@pytest.mark.parametrize("material", [FUSED_SILICA, N_BK7])
def test_c07_group_index_is_the_numerical_derivative(material):
    step = NU_D1 * 1e-5
    slope = (material.index(NU_D1 + step) - material.index(NU_D1 - step)) / (2 * step)
    assert material.group_index(NU_D1) == pytest.approx(
        material.index(NU_D1) + NU_D1 * slope, rel=1e-8)


def test_n_bk7_constants_follow_the_schott_data_sheet():
    """Index at 852.1 nm, and dn/dT from the data-sheet formula at 20 °C."""
    assert N_BK7.index(C_LIGHT / 852.1e-9) == pytest.approx(1.50980, abs=1e-5)
    for wavelength in (633e-9, 794.979e-9, 951e-9):
        n = N_BK7.index(C_LIGHT / wavelength)
        sheet = ((n * n - 1) / (2 * n)
                 * (1.86e-6 + 4.34e-7 / ((wavelength * 1e6) ** 2 - 0.170 ** 2)))
        assert N_BK7.dn_dt(C_LIGHT / wavelength) == pytest.approx(sheet, rel=2e-3)


@pytest.mark.parametrize("reading, wavelength, thickness", CASES)
def test_c08_to_c10_reproduce_the_vendor_calculator(reading, wavelength, thickness):
    shown = READINGS[reading]["outputs"]
    spacer, nu = Spacer(FUSED_SILICA, thickness), C_LIGHT / wavelength
    assert spacer.free_spectral_range(nu) / 1e9 == pytest.approx(
        shown["fsr_GHz"], rel=5e-4)
    assert spacer.temperature_rate(nu).value / 1e6 == pytest.approx(
        shown["temperature_tuning_MHz_per_degC"], rel=1e-3)
    assert spacer.angle_rate(nu) * GHZ_PER_DEG2 * 1e3 == pytest.approx(
        shown["angle_tuning_MHz_per_deg2"], rel=2e-3)


def test_c08_thickness_rate_reproduces_the_vendor_piezo_rate():
    spacer = Spacer(FUSED_SILICA, 4.1e-3)
    assert spacer.thickness_rate(C_LIGHT / 951e-9) * 1e-12 == pytest.approx(
        READINGS["default_951nm"]["outputs"]["piezo_tuning_MHz_per_um"], rel=1e-3)


@pytest.mark.parametrize("material", [FUSED_SILICA, N_BK7, air_gap(0.02e-6)])
@pytest.mark.parametrize("wavelength, thickness", [case[1:] for case in CASES])
def test_c08_to_c10_rates_track_the_exact_peak(material, wavelength, thickness):
    spacer, nu = Spacer(material, thickness), C_LIGHT / wavelength
    start, order = spacer.peak(nu)
    assert spacer.phase(start) / math.pi == pytest.approx(order, abs=1e-9)
    assert abs(start - nu) <= 0.51 * spacer.free_spectral_range(nu)
    following, _ = spacer.peak(nu, order + 1)
    assert following - start == pytest.approx(spacer.free_spectral_range(nu), rel=1e-3)

    heated, _ = spacer.peak(nu, order, temperature_change_k=0.1)
    rate = spacer.temperature_rate(nu)
    assert (heated - start) / 0.1 == pytest.approx(rate.value, rel=1e-3)
    assert heated < start and rate.origin == "calculated"

    angle = math.radians(0.2)
    tilted, _ = spacer.peak(nu, order, angle_rad=angle)
    assert (tilted - start) / angle ** 2 == pytest.approx(spacer.angle_rate(nu), rel=1e-3)
    assert tilted > start

    thicker = Spacer(material, thickness + 1e-9)
    moved, _ = thicker.peak(nu, order)
    assert (moved - start) / 1e-9 == pytest.approx(spacer.thickness_rate(nu), rel=1e-3)


def test_c08_spacing_uses_the_group_index_not_the_phase_index():
    spacer = Spacer(FUSED_SILICA, 6e-3)
    phase_index_spacing = C_LIGHT / (2 * FUSED_SILICA.index(NU_D1) * 6e-3)
    assert spacer.free_spectral_range(NU_D1) / phase_index_spacing == pytest.approx(
        0.9905, abs=1e-3)
    assert Spacer.from_free_spectral_range(
        FUSED_SILICA, 17e9, NU_D1).thickness_m == pytest.approx(6.0093e-3, rel=1e-4)


def test_c09_published_measured_rates():
    """The first is a 795 nm filter (arXiv:2205.13091), its material not stated.

    The two N-BK7 cavities differ by 17 %. The calculated rate shows that as its
    range and is tuned to neither.
    """
    silica = Spacer(FUSED_SILICA, 6e-3).temperature_rate(NU_D1)
    assert silica.value == pytest.approx(-2.4e9, rel=0.05)
    glass = Spacer(N_BK7, 5e-3)
    at_d1, at_780 = (glass.temperature_rate(C_LIGHT / w) for w in (794.979e-9, 780.24e-9))
    assert at_d1.value == pytest.approx(-2.92e9, rel=1e-3)
    assert at_d1.low < -2.88e9 < at_d1.high
    assert at_780.low < -3.36e9 < at_780.high


def test_a_measured_rate_replaces_the_calculated_one():
    rate = Spacer(N_BK7, 5e-3).temperature_rate(NU_D1, measured_hz_per_k=-3.1e9)
    assert (rate.value, rate.low, rate.high, rate.origin) == (
        -3.1e9, -3.1e9, -3.1e9, "measured")


def test_properties_are_refused_outside_the_range_of_their_data():
    with pytest.raises(ValueError, match="outside"):
        FUSED_SILICA.index(C_LIGHT / 1064e-9)
    with pytest.raises(ValueError, match="positive"):
        Spacer(FUSED_SILICA, 0.0)


# ---------------------------------------------------------------- real surfaces and beams

SPREADS = [dict(uniform_widths=(0.2,)), dict(sigma=0.05),
           dict(uniform_widths=(0.03, 0.1), sigma=0.02)]


@pytest.mark.parametrize("spread", SPREADS)
def test_c05_c13_spread_keeps_the_mean_lowers_the_peak_and_raises_the_trough(spread):
    curve = PhaseSpread(**spread).transmission(_equal(0.9), ONE_FSR)
    ideal = _equal(0.9).powers(ONE_FSR).transmitted
    assert curve.total[:-1].mean() == pytest.approx(0.1 / 1.9, rel=1e-6)
    assert curve.total.max() < ideal.max() and curve.total.min() >= ideal.min()
    assert np.all(curve.fibre <= curve.total + 1e-14)


def test_no_spread_returns_the_plane_wave():
    for pair in (_equal(0.85), etalon.MirrorPair(0.8, 0.9, 0.003, 0.001, 0.999)):
        curve = PhaseSpread().transmission(pair, ONE_FSR)
        plane = pair.powers(ONE_FSR).transmitted
        np.testing.assert_allclose(curve.total, plane, rtol=1e-11)
        np.testing.assert_allclose(curve.fibre, plane, rtol=1e-11)


def _broadened(width_ratio, uniform):
    """(exact, quadrature) finesse at R = 0.9, defect finesse = ratio x mirror finesse."""
    mirror = etalon.finesse(0.9)
    full_width = math.pi / (width_ratio * mirror)
    spread = (PhaseSpread(uniform_widths=(full_width,)) if uniform
              else PhaseSpread(sigma=full_width / math.sqrt(8 * math.log(2))))
    phase = np.linspace(-np.pi / 2, np.pi / 2, 20001)
    exact = np.pi / _numeric_width(phase, spread.transmission(_equal(0.9), phase).total)
    return exact, etalon.quadrature_finesse(mirror, width_ratio * mirror)


@pytest.mark.parametrize("ratio", [0.25, 0.5, 1.0, 2.0])
def test_c12_quadrature_finesse_is_a_diagnostic(ratio):
    exact, quadrature = _broadened(ratio, uniform=True)
    assert quadrature == pytest.approx(exact, rel=5e-3)
    exact, quadrature = _broadened(ratio, uniform=False)
    assert 0.089 < quadrature / exact - 1.0 < 0.161


@pytest.mark.parametrize("reflectivity, reading", [(0.805, "rb_d1_6mm_r80p5"),
                                                   (0.90, "rb_d1_6mm_r90_tilt1deg")])
def test_c11_vendor_finesse_budget(reflectivity, reading):
    shown = READINGS[reading]["outputs"]
    parts = etalon.defect_finesses(
        Spacer(FUSED_SILICA, 6e-3), NU_D1, aperture_m=2.5e-3, sphere_pv_m=0.005 * 633e-9,
        wedge_rad=math.radians(0.05 / 3600), irregularity_rms_m=1.5e-9)
    if reading == "rb_d1_6mm_r80p5":
        for ours, theirs in (("aperture", "finesse_aperture"), ("sphere", "finesse_power"),
                             ("wedge", "finesse_tilt"),
                             ("irregularity", "finesse_irregularity")):
            assert parts[ours] == pytest.approx(shown[theirs], rel=1e-3)
    mirror = math.pi * math.sqrt(reflectivity) / (1 - reflectivity)
    assert etalon.quadrature_finesse(mirror, *parts.values()) == pytest.approx(
        shown["net_finesse"], rel=0.01)


def test_c14_spread_cannot_make_the_fitted_floor_at_the_same_width():
    """Carrier over peak with the width held at 0.95 GHz of 17 GHz."""
    fsr, fwhm, carrier = 17e9, 0.95e9, 3.027732439e9
    phase = np.linspace(0.0, np.pi / 2, 1001)
    ratios = []
    for r in np.linspace(0.84, 0.98, 8):
        low, high = 0.0, 0.2
        for _ in range(20):
            sigma = (low + high) / 2
            curve = PhaseSpread(sigma=sigma).transmission(_equal(r), phase).total
            half_width = np.interp(-curve[0] / 2, -curve, phase)
            low, high = (sigma, high) if half_width < np.pi * fwhm / fsr / 2 else (low, sigma)
        ratios.append(np.interp(np.pi * carrier / fsr, phase, curve) / curve[0])
    assert max(ratios) < 0.0272
    stage = build_source_chain().etalon_filters[0]
    assert stage.transmission(0.0) / stage.peak_transmission == pytest.approx(0.1196, abs=1e-3)


def test_c15_wide_beam_is_a_plane_wave():
    beam = PhaseSpread.gaussian_beam(Spacer(FUSED_SILICA, 6e-3), NU_D1, 5e-3)
    peak, _ = beam.peak(_equal(0.85))
    assert peak.total == pytest.approx(1.0, abs=1e-4)
    assert peak.fibre == pytest.approx(1.0, abs=1e-4)


def test_plane_wave_needs_no_harmonics_at_any_reflectivity():
    phases = np.linspace(-1.5, 1.5, 31)
    nearly_plane = PhaseSpread(sigma=1e-9)
    mirrors = etalon.MirrorPair(0.80, 0.90, 0.02, 0.01)
    plane, summed = (spread.transmission(mirrors, phases)
                     for spread in (PhaseSpread(), nearly_plane))
    np.testing.assert_allclose(plane.total, summed.total, rtol=1e-12)
    np.testing.assert_allclose(plane.fibre, summed.fibre, rtol=1e-12)
    sharp = _equal(0.999999)
    peak, _ = PhaseSpread().peak(sharp)
    assert peak.total == pytest.approx(1.0, abs=1e-9)
    with pytest.raises(ValueError, match="too close to one"):
        nearly_plane.transmission(sharp, phases)


def _walk_off(waist, angle_deg, r=0.85, thickness=6e-3):
    spacer, angle = Spacer(FUSED_SILICA, thickness), math.radians(angle_deg)
    peak, _ = PhaseSpread.gaussian_beam(spacer, NU_D1, waist, angle).peak(_equal(r))
    ratio = 2 * thickness * angle / (FUSED_SILICA.index(NU_D1) * waist)
    return 1 - peak.total, 1 - peak.fibre, ratio


def test_c16_walk_off_and_the_domain_of_its_closed_form():
    power, fibre, ratio = _walk_off(2e-3, 0.1)
    assert etalon.walk_off_loss(0.85, ratio) == pytest.approx(power, rel=0.02)
    assert fibre / power == pytest.approx(2.0, rel=0.25)
    limit = 0.2 * 0.15 / math.sqrt(0.85)
    angle = math.degrees(limit * FUSED_SILICA.index(NU_D1) * 2e-3 / (2 * 6e-3))
    power, _, ratio = _walk_off(2e-3, angle * 0.9999)
    assert etalon.walk_off_loss(0.85, ratio) == pytest.approx(power, rel=0.12)
    with pytest.raises(ValueError, match="too large"):
        etalon.walk_off_loss(0.85, 1.001 * limit)


def test_c16_large_walk_off_loses_twice_in_different_amounts():
    power, fibre, _ = _walk_off(0.5e-3, 0.25)
    assert power == pytest.approx(0.133, abs=0.005)
    assert fibre == pytest.approx(0.231, abs=0.005)


@pytest.mark.parametrize("waist, angle_deg", [(0.5e-3, 0.25), (0.3e-3, 1.0), (0.3e-3, 0.0)])
def test_beam_average_equals_a_sum_over_plane_waves(waist, angle_deg):
    spacer, pair = Spacer(FUSED_SILICA, 6e-3), _equal(0.85)
    n, k = FUSED_SILICA.index(NU_D1), 2 * np.pi * NU_D1 / C_LIGHT
    angle = math.radians(angle_deg)
    q = np.linspace(-6, 6, 1501) / waist
    weight = np.exp(-(q * waist) ** 2 / 2)
    weight /= weight.sum()
    qy = q[::15]
    weight_y = np.exp(-(qy * waist) ** 2 / 2)
    weight_y /= weight_y.sum()
    square = ((np.sin(angle) + q / k * np.cos(angle))[:, None] ** 2
              + (qy / k)[None, :] ** 2)
    extra = k * n * 6e-3 * (np.sqrt(1 - square / n ** 2)
                            - math.sqrt(1 - (math.sin(angle) / n) ** 2))
    weights = weight[:, None] * weight_y[None, :]
    beam = PhaseSpread.gaussian_beam(spacer, NU_D1, waist, angle)
    for phase in (-0.05, 0.0, 0.01, 0.6):
        t, _ = pair.fields(phase + extra)
        ours = beam.transmission(pair, phase)
        assert ours.total == pytest.approx((weights * abs(t) ** 2).sum(), abs=1e-6)
        assert ours.fibre == pytest.approx(
            abs((weights * t * np.exp(-1j * extra)).sum()) ** 2, abs=1e-6)


def test_c25_total_and_fibre_peak_for_random_figure_error():
    peak, _ = PhaseSpread(sigma=0.03).peak(_equal(0.85))
    assert peak.total == pytest.approx(0.8990, abs=1e-3)
    assert peak.fibre == pytest.approx(0.8076, abs=1e-3)
    draws = np.random.default_rng(20261228).normal(0.0, 0.03, 400_000)
    t, _ = _equal(0.85).fields(draws)
    assert peak.total == pytest.approx((abs(t) ** 2).mean(), rel=2e-3)
    assert peak.fibre == pytest.approx(abs(t.mean()) ** 2, rel=2e-3)


def test_one_evaluation_is_fast():
    beam = PhaseSpread.gaussian_beam(Spacer(FUSED_SILICA, 6e-3), NU_D1, 0.5e-3, 4e-3)
    beam.transmission(_equal(0.85), 0.1)
    start = time.perf_counter()
    for _ in range(10):
        beam.transmission(_equal(0.85), 0.1)
    assert (time.perf_counter() - start) / 10 < 0.05


# ---------------------------------------------------------------- stages in a row

SUPPRESSED = CascadeStage.lossless(0.026555)
LOSSY = [etalon.MirrorPair(0.84, 0.86, 0.01, 0.02, 0.995).stage(phase)
         for phase in (0.55, 0.2, 0.7)]


@pytest.mark.parametrize("count, narrowing", [(2, 0.6436), (3, 0.5098)])
def test_c17_isolated_stages_narrow_the_line(count, narrowing):
    phase = np.linspace(-0.2, 0.2, 200001)
    single = etalon.airy(phase, etalon.coefficient_from_reflectivity(0.99))
    assert _numeric_width(phase, single ** count) / _numeric_width(
        phase, single) == pytest.approx(narrowing, rel=1e-3)


def test_isolated_is_the_plain_product():
    values = (0.8, 0.0957098, 0.31)
    stages = [CascadeStage.lossless(value) for value in values]
    assert cascade(stages).transmission == math.prod(values)


def test_c18_powers_add_between_stages_beyond_the_coherence_length():
    for count, expected in ((2, 0.013456), (3, 0.009011)):
        result = cascade([SUPPRESSED] * count, "incoherent_power").transmission
        t = SUPPRESSED.transmission
        assert result == pytest.approx(t / (count - (count - 1) * t), rel=1e-12)
        assert result == pytest.approx(expected, abs=1e-6)


def test_c23_coherent_mean_over_independent_gap_phases():
    two = cascade([SUPPRESSED] * 2, "phase_averaged", with_median=True)
    assert two.transmission == pytest.approx(0.013456, abs=1e-6)
    assert two.transmission == pytest.approx(
        cascade([SUPPRESSED] * 2, "incoherent_power").transmission, rel=1e-12)
    assert two.median == pytest.approx(0.00036208, rel=1e-3)
    three = cascade([SUPPRESSED] * 3, "phase_averaged", with_median=True)
    assert three.transmission == pytest.approx(0.0021856, rel=5e-3)
    assert three.median < three.transmission / 100


@pytest.mark.parametrize("stages", [[SUPPRESSED] * 3, LOSSY], ids=["lossless", "lossy"])
def test_c23_agrees_with_a_grid_over_both_gap_phases(stages):
    turn = (np.arange(3000) + 0.5) * 2 * np.pi / 3000
    grid = etalon.coherent_transmission(stages, (turn[:, None], turn[None, :]))
    result = cascade(stages, "phase_averaged", with_median=True)
    assert result.transmission == pytest.approx(grid.mean(), rel=5e-3)
    assert result.median == pytest.approx(np.median(grid), rel=5e-3)
    bounds = cascade(stages, "coherent_bounds")
    assert bounds.low <= grid.min() * (1 + 1e-12)
    assert bounds.high >= grid.max() * (1 - 1e-12)


def test_c23_mean_logarithm_is_the_isolated_product():
    turn = (np.arange(2000) + 0.5) * 2 * np.pi / 2000
    for stages in ([SUPPRESSED] * 2, LOSSY[:2]):
        logs = np.log(etalon.coherent_transmission(stages, (turn,)))
        assert logs.mean() == pytest.approx(
            math.log(cascade(stages).transmission), rel=1e-6)
    logs = np.log(etalon.coherent_transmission(LOSSY, (turn[:, None], turn[None, :])))
    assert logs.mean() == pytest.approx(math.log(cascade(LOSSY).transmission), rel=1e-6)


@pytest.mark.parametrize("stages", [[SUPPRESSED] * 2, [SUPPRESSED] * 3, LOSSY[:2], LOSSY])
def test_every_rule_lies_inside_the_coherent_bounds(stages):
    bounds = cascade(stages, "coherent_bounds")
    for rule in CASCADE_RULES[:3]:
        assert bounds.low <= cascade(stages, rule).transmission <= bounds.high


@pytest.mark.parametrize("count", [1, 2, 3])
def test_every_rule_agrees_when_nothing_is_reflected(count):
    stages = [CascadeStage.lossless(1.0)] * count
    bounds = cascade(stages, "coherent_bounds")
    values = [cascade(stages, rule).transmission for rule in CASCADE_RULES[:3]]
    assert [bounds.low, bounds.high, *values] == pytest.approx([1.0] * 5, abs=1e-12)


def test_cascade_refuses_what_it_cannot_do():
    with pytest.raises(ValueError, match="unknown cascade rule"):
        cascade([SUPPRESSED], "coherent")
    with pytest.raises(ValueError, match="at most three"):
        cascade([SUPPRESSED] * 4, "phase_averaged")
    with pytest.raises(ValueError, match="complex fields"):
        cascade([CascadeStage(0.5, 0.4, 0.4)] * 2, "phase_averaged")
    assert cascade([SUPPRESSED] * 4, "incoherent_power").transmission > 0.0


def test_coincident_passbands():
    equal = [Passband(3e9, 17e9, 0.95e9)] * 2
    assert etalon.coincident_passbands(equal, -20e9, 40e9) == (
        (-14e9, 0.0), (3e9, 0.0), (20e9, 0.0), (37e9, 0.0))
    vernier = [Passband(0.0, 17e9, 0.95e9), Passband(0.0, 20.4e9, 0.95e9)]
    found = etalon.coincident_passbands(vernier, -110e9, 110e9)
    assert [row[0] for row in found] == [-102e9, 0.0, 102e9]
    shifted = [vernier[0], Passband(2e9, 17e9, 0.95e9)]
    assert etalon.coincident_passbands(shifted, -50e9, 50e9) == ()


# ---------------------------------------------------------------- consistency of inputs

def test_c26_width_spacing_and_peak_bound_the_reflectivity():
    assert etalon.reflectivity_range(0.95e9, 17e9, 0.80) == pytest.approx(
        (0.839, 0.881), abs=5e-4)
    assert etalon.reflectivity_range(0.95e9, 17e9, 0.85) == pytest.approx(
        (0.839, 0.871), abs=5e-4)
    low, high = etalon.reflectivity_range(0.95e9, 17e9, 1.0)
    assert low == high


def test_power_split_of_an_average():
    """Reflected power averages like transmitted power, with loss and unequal mirrors."""
    pair = MirrorPair(0.84, 0.88, 0.01, 0.003, 0.995)
    draws = np.random.default_rng(1).uniform(0.05, 0.25, 1000)
    each = pair.powers(draws)
    split = pair.split(each.transmitted.mean())
    assert split.reflected == pytest.approx(each.reflected.mean(), rel=1e-10)
    assert split.absorbed == pytest.approx(each.absorbed.mean(), rel=1e-8)


def test_power_split_with_one_bare_surface():
    for pair in (MirrorPair(0.0, 0.85, 0.0, 0.01), MirrorPair(0.85, 0.0), MirrorPair(0.0, 0.0)):
        direct = pair.powers(0.3)
        split = pair.split(float(direct.transmitted))
        assert split.reflected == pytest.approx(float(direct.reflected), abs=1e-12)


@pytest.mark.parametrize("modulation_hz, error", [(1e6, 1e-3), (10e6, 1e-3), (200e6, 0.15)])
def test_c21_slope_describes_slow_frequency_noise(modulation_hz, error):
    """Exact intensity modulation from a small frequency modulation against the slope.

    100 MHz from the peak of a 17 GHz, 0.95 GHz etalon. Within 0.04 % up to 10 MHz, and
    14 % too high at 200 MHz, where the sidebands leave the flank.
    """
    fsr, offset = 17e9, 100e6
    coefficient = etalon.coefficient_from_fwhm(0.95e9, fsr)
    pair = _equal(etalon.reflectivity_from_coefficient(coefficient))
    field = lambda nu: pair.fields(np.pi * nu / fsr)[0]
    upper, lower = (field(offset + sign * modulation_hz) / field(offset) for sign in (1, -1))
    exact = abs(upper - np.conj(lower)) / modulation_hz
    ratio = exact / abs(etalon.log_slope(offset, fsr, coefficient))
    assert ratio <= 1.0 and 1.0 - ratio < error
    if modulation_hz > 1e8:
        assert ratio == pytest.approx(0.864, abs=2e-3)


def test_every_constraint_of_the_design_has_its_named_test():
    root = Path(__file__).parents[1]
    design = (root / "docs" / "sabes_etalon" / "design.md").read_text(encoding="utf-8")
    defined = "".join((root / "tests" / name).read_text(encoding="utf-8") for name in (
        "test_etalon.py", "test_sabes_etalon.py", "test_sabes_optics.py"))
    table = dict(re.findall(r"^\| (C\d\d) \| (`test_.*`) \|$", design, re.M))
    assert sorted(table) == [f"C{number:02d}" for number in range(1, 27)]
    for names in table.values():
        for name in re.findall(r"`(\w+)`", names):
            assert f"def {name}(" in defined, name
