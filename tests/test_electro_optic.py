"""Modulator optics against the constraints in docs/sabes_eom/design.md, section 4.

    python -m pytest -q tests/test_electro_optic.py

Each test name carries the constraint it checks (C01-C29).
"""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from gabes import electro_optic as eo
from gabes.electro_optic import CARRIER_NULL, FIRST_ORDER_MAXIMUM, phase_lines

REFERENCE = json.loads(
    (Path(__file__).parents[1] / "references" / "eom_modulators"
     / "reference_values.json").read_text(encoding="utf-8"))
BETAS = (0.0, 0.5, 1.4, 1.7934827181550856, FIRST_ORDER_MAXIMUM, CARRIER_NULL, 7.1)


def _transform(field, top):
    """Line amplitudes of a field over one drive period, by a 4096-point transform."""
    phase = 2.0 * np.pi * np.arange(4096) / 4096
    spectrum = np.fft.fft(field(phase)) / 4096
    return [spectrum[n % 4096] for n in range(-top, top + 1)]


# ---------------------------------------------------------------- one phase tone

@pytest.mark.parametrize("beta", BETAS)
def test_c01_one_tone_conserves_power_and_adds_no_intensity_modulation(beta):
    lines = phase_lines(beta, 30)
    assert lines.total == pytest.approx(1.0, abs=1e-12)
    assert max(abs(lines.intensity_harmonic(k)) for k in range(1, 8)) < 1e-12
    assert 1.0 - phase_lines(beta).total <= 1.1e-12


@pytest.mark.parametrize("beta", BETAS)
def test_c02_one_tone_has_equal_powers_on_both_sides(beta):
    lines = phase_lines(beta, 12)
    for n in range(13):
        assert abs(lines.amplitude(-n) - (-1) ** n * lines.amplitude(n)) <= 1e-15


@pytest.mark.parametrize("beta", BETAS)
def test_one_tone_equals_the_transform_of_its_phase(beta):
    expected = _transform(lambda x: np.exp(1j * beta * np.sin(x)), 20)
    np.testing.assert_allclose(phase_lines(beta, 20).amplitudes, expected, atol=1e-13)


@pytest.mark.parametrize("point", REFERENCE["points"], ids=lambda point: point["id"])
def test_c03_c21_line_powers_agree_with_30_digit_references(point):
    powers = phase_lines(point["beta"], 8).powers
    for order, expected in enumerate(point["power_fractions"]):
        assert powers[order] == pytest.approx(expected, abs=1e-13)


def test_c03_first_order_maximum():
    beta = FIRST_ORDER_MAXIMUM
    powers = phase_lines(beta).powers
    assert powers[-1] == pytest.approx(0.338567, abs=1e-6)
    assert powers[0] == pytest.approx(0.0998736, abs=1e-7)
    assert powers[0] == pytest.approx(powers[2], rel=1e-12)
    assert powers[0] == pytest.approx(powers[1] / beta ** 2, rel=1e-12)
    around = [phase_lines(beta * (1 + step)).powers[1] for step in (-1e-3, 1e-3)]
    assert max(around) < powers[1]


def test_c04_carrier_null_is_a_fixed_distance_above_the_maximum():
    powers = phase_lines(CARRIER_NULL).powers
    assert powers[0] < 1e-30
    assert powers[1] == pytest.approx(0.269514, abs=1e-6)
    assert powers[2] == pytest.approx(0.186412, abs=1e-6)
    assert eo.MARKER_SPACING_DB == pytest.approx(REFERENCE["drive_ratio_dB"], abs=1e-13)
    for v_pi, impedance in ((2.0, 50.0), (4.4, 50.0), (6.0, 75.0)):
        index = lambda dbm: eo.modulation_index(eo.rf_peak_volts(dbm, impedance), v_pi)
        top = eo.drive_distance_db(index(10.0))
        assert index(10.0 + top) == pytest.approx(FIRST_ORDER_MAXIMUM, rel=1e-12)
        assert index(10.0 + top + eo.MARKER_SPACING_DB) == pytest.approx(
            CARRIER_NULL, rel=1e-12)


@pytest.mark.parametrize("beta", (1e-3, 0.5, 1.4, 1.8, 2.3, 2.40482))
def test_c05_carrier_ratio_gives_the_index_back_below_the_null(beta):
    lines = phase_lines(beta)
    ratio = lines.powers[0] / lines.powers[1]
    assert eo.index_from_carrier_ratio(ratio, side="below") == pytest.approx(
        beta, abs=1e-10)


def test_c05_the_side_of_the_null_must_be_stated():
    lines = phase_lines(1.5)
    ratio = lines.powers[0] / lines.powers[1]
    above = eo.index_from_carrier_ratio(ratio, side="above")
    assert above == pytest.approx(3.076, abs=1e-3)
    again = phase_lines(above).powers
    assert again[0] / again[1] == pytest.approx(ratio, rel=1e-10)
    for side in (None, "right"):
        with pytest.raises(ValueError, match="state side"):
            eo.index_from_carrier_ratio(ratio, side=side)
    assert eo.index_from_carrier_ratio(0.0, side="below") == CARRIER_NULL
    for ratio in (-0.1, math.nan, math.inf):
        with pytest.raises(ValueError, match="finite"):
            eo.index_from_carrier_ratio(ratio, side="below")


def test_c06_published_half_wave_voltages_and_drives():
    maximum = lambda v_pi: 10.0 + eo.drive_distance_db(
        eo.modulation_index(eo.rf_peak_volts(10.0), v_pi))
    assert maximum(3.32) == pytest.approx(15.8, abs=0.05)
    assert maximum(4.17) == pytest.approx(17.8, abs=0.05)
    # Weak check: about 18 dBm and 30 % are reported without the frequency.
    assert abs(maximum(3.32) - 18.0) < 2.5 and abs(maximum(4.17) - 18.0) < 2.5
    assert 0.30 < phase_lines(FIRST_ORDER_MAXIMUM).powers[1]


@pytest.mark.parametrize("beta", (0.5, 1.7934827181550856, 2.2, 7.1))
def test_c17_power_slopes_equal_a_numerical_derivative(beta):
    step = 1e-5
    low, high = (phase_lines(beta * math.exp(s), 20).powers for s in (-step, step))
    slopes = phase_lines(beta, 20).power_slopes
    for n in range(-20, 21):
        assert slopes[n] == pytest.approx((high[n] - low[n]) / (2 * step), abs=1e-8)
    assert abs(math.fsum(slopes.values())) < 1e-9


def test_c17_sensitivities_at_the_first_order_maximum():
    lines, square = phase_lines(FIRST_ORDER_MAXIMUM), FIRST_ORDER_MAXIMUM ** 2
    assert lines.log_sensitivity(0) == pytest.approx(-2.0 * square, rel=1e-12)
    assert lines.log_sensitivity(0) == pytest.approx(-6.780, abs=1e-3)
    assert lines.log_sensitivity(-2) == pytest.approx(2.0 * (square - 2.0), rel=1e-12)
    assert lines.log_sensitivity(-2) == pytest.approx(2.780, abs=1e-3)
    assert abs(lines.log_sensitivity(-1)) < 1e-12


def test_c18_drive_error_at_the_maximum_is_second_order():
    best = phase_lines(FIRST_ORDER_MAXIMUM).powers[1]
    loss = lambda db: 1.0 - phase_lines(
        FIRST_ORDER_MAXIMUM * 10 ** (db / 20)).powers[1] / best
    assert max(loss(0.8), loss(-0.8)) <= 0.022
    small = math.log(10 ** (0.05 / 20))
    assert loss(0.05) == pytest.approx(
        (FIRST_ORDER_MAXIMUM ** 2 - 1.0) * small ** 2, rel=0.02)


def test_c21_published_line_splittings():
    for point, first in (("ma_2017_80_10_10", 0.0994), ("ma_2018_88_6_6", 0.0599)):
        beta = next(row["beta"] for row in REFERENCE["points"] if row["id"] == point)
        ratio = {"ma_2017_80_10_10": 8.0, "ma_2018_88_6_6": 88 / 6}[point]
        assert eo.index_from_carrier_ratio(ratio, side="below") == pytest.approx(
            beta, abs=1e-9)
        assert phase_lines(beta).powers[-1] == pytest.approx(first, abs=5e-5)


def test_an_undriven_modulator_is_a_window():
    lines = phase_lines(0.0)
    assert lines.powers == {-1: 0.0, 0: 1.0, 1: 0.0}
    assert eo.drive_distance_db(0.0) == math.inf
    assert math.isnan(lines.log_sensitivity(1))


def test_a_ladder_that_does_not_close_is_refused():
    with pytest.raises(RuntimeError, match="order 64"):
        phase_lines(80.0)
