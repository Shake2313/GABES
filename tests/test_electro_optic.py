"""Modulator optics against the constraints in docs/sabes_eom/design.md, section 4.

    python -m pytest -q tests/test_electro_optic.py

Each test name carries the constraint it checks (C01-C29).
"""
import json
import math
import re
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
    # An order that was not kept behaves like one without power.
    assert lines.amplitude(9) == 0.0 and math.isnan(lines.log_sensitivity(9))


def test_a_ladder_that_does_not_close_is_refused():
    with pytest.raises(RuntimeError, match="order 64"):
        phase_lines(80.0)


# ---------------------------------------------------------------- drive calibration

F_EOM = 3.0277e9


def test_c04_both_markers_of_one_device_give_one_scale():
    top = eo.scale_from_marker("first_order_maximum", 12.0, F_EOM, 0.8)
    null = eo.scale_from_marker("carrier_null", 12.0 + eo.MARKER_SPACING_DB, F_EOM, 0.2)
    assert null.v_pi_v == pytest.approx(top.v_pi_v, rel=1e-12)
    assert top.index(12.0) == pytest.approx(FIRST_ORDER_MAXIMUM, rel=1e-12)
    assert top.reading_dbm(CARRIER_NULL) == pytest.approx(
        12.0 + eo.MARKER_SPACING_DB, abs=1e-12)
    assert (top.source, top.sigma_db, top.frequency_hz) == ("marker", 0.8, F_EOM)
    with pytest.raises(ValueError, match="unknown marker"):
        eo.scale_from_marker("largest second order", 12.0, F_EOM, 0.1)


def test_c04_markers_at_a_wrong_distance_are_reported():
    good = eo.check_markers(12.0, 14.32, 0.1, 0.1)
    assert good.consistent and good.deviation_db == pytest.approx(0.0003, abs=1e-3)
    bad = eo.check_markers(12.0, 15.3, 0.1, 0.1)
    assert not bad.consistent and bad.deviation_db == pytest.approx(0.98, abs=1e-2)
    assert eo.check_markers(12.0, 15.3, 0.8, 0.2).consistent
    assert eo.check_markers(12.0, 12.0 + eo.MARKER_SPACING_DB, 0.0, 0.0).consistent


@pytest.mark.parametrize("loss_db", (0.0, 1.3, 3.0, 6.0))
def test_c07_loss_may_sit_in_the_reading_or_in_the_half_wave_voltage(loss_db):
    at_port = eo.scale_from_port(3.8, 0.0, F_EOM, 0.3).index(17.0 - loss_db)
    referred = eo.scale_from_port(3.8, loss_db, F_EOM, 0.3).index(17.0)
    direct, moved = phase_lines(at_port, 12).powers, phase_lines(referred, 12).powers
    assert max(abs(direct[n] - moved[n]) for n in direct) < 1e-12


def test_c08_electrode_factor_limits():
    assert eo.electrode_factor(0.0) == 1.0
    assert eo.electrode_factor(1e-9, 1e-9) == pytest.approx(1.0, abs=1e-8)
    for slip in (0.3, 2.0, 5.0):
        assert eo.electrode_factor(0.0, slip) == pytest.approx(
            math.sin(slip / 2) / (slip / 2), rel=1e-12)
    grid = [eo.electrode_factor(loss, slip) for loss in np.linspace(0, 20, 21)
            for slip in np.linspace(0, 12, 25)]
    assert 0.0 <= min(grid) and max(grid) <= 1.0
    assert eo.estimate_v_pi_at_frequency(1.0, 3.0) == pytest.approx(1.183, abs=1e-3)
    # The definition, integrated along the electrode.
    z = (np.arange(200000) + 0.5) / 200000
    gamma = 4.0 * math.log(10) / 20 + 1.7j
    assert eo.electrode_factor(4.0, 1.7) == pytest.approx(
        abs(np.exp(-gamma * z).mean()), rel=1e-9)
    assert eo.estimate_v_pi_at_wavelength(2.0, 850e-9, 795e-9) == pytest.approx(1.8706, abs=1e-4)
    with pytest.raises(ValueError, match="negative"):
        eo.electrode_factor(-1.0)


def test_marker_reading_errors():
    """Leading-order rule against the exact line powers."""
    maximum = eo.marker_sigma_db("first_order_maximum", 0.02)
    null = eo.marker_sigma_db("carrier_null", 0.001)
    assert maximum == pytest.approx(0.8, abs=0.05) and null == pytest.approx(0.2, abs=0.05)
    drop = 1 - (phase_lines(FIRST_ORDER_MAXIMUM * 10 ** (maximum / 20)).powers[1]
                / phase_lines(FIRST_ORDER_MAXIMUM).powers[1])
    assert drop == pytest.approx(0.02, rel=0.15)
    assert phase_lines(CARRIER_NULL * 10 ** (null / 20)).powers[0] == pytest.approx(
        0.001, rel=0.15)
    for marker, resolution in (("first_order_maximum", 0.0), ("other", 0.1)):
        with pytest.raises(ValueError):
            eo.marker_sigma_db(marker, resolution)


def test_scale_from_a_ratio_and_its_error():
    beta, reading = 0.9, 10.0
    powers = phase_lines(beta).powers
    scale = eo.scale_from_ratio(powers[0] / powers[1], reading, F_EOM, side="below",
                                relative_sigma=0.02, chain="bench cable")
    assert scale.index(reading) == pytest.approx(beta, rel=1e-10)
    assert (scale.source, scale.chain) == ("ratio", "bench cable")
    off = eo.index_from_carrier_ratio(1.02 * powers[0] / powers[1], side="below")
    assert scale.sigma_db == pytest.approx(20 * math.log10(beta / off), rel=0.02)
    assert scale.frequency_error(1.02 * F_EOM) == pytest.approx(0.02, rel=1e-9)
    with pytest.raises(ValueError, match="state side"):
        eo.scale_from_ratio(1.0, reading, F_EOM, side=None, relative_sigma=0.02)
    with pytest.raises(ValueError, match="carrier null"):
        eo.scale_from_ratio(0.0, reading, F_EOM, side="below", relative_sigma=0.02)


@pytest.mark.parametrize("change", (dict(v_pi_v=0.0), dict(source="data sheet"),
                                    dict(sigma_db=math.nan), dict(frequency_hz=-1.0)))
def test_impossible_drive_scales_are_refused(change):
    with pytest.raises(ValueError):
        eo.DriveScale(**(dict(v_pi_v=3.0, frequency_hz=F_EOM, source="port",
                              sigma_db=0.1) | change))


# ---------------------------------------------------------------- second harmonic

@pytest.mark.parametrize("beta, harmonic, phase", [
    (1.84, 0.1, 0.0), (1.84, 0.1, 1.1), (0.5, 0.8, -2.0), (7.1, 0.4, 0.7), (0.0, 0.3, 0.2)])
def test_c09_two_tones_equal_the_transform_of_their_phase(beta, harmonic, phase):
    lines = eo.two_tone_lines(beta, harmonic, phase)
    expected = _transform(
        lambda x: np.exp(1j * (beta * np.sin(x) + harmonic * np.sin(2 * x + phase))),
        lines.max_order)
    np.testing.assert_allclose(lines.amplitudes, expected, atol=1e-12)
    # C01 for two tones: still pure phase modulation.
    assert lines.total == pytest.approx(1.0, abs=2e-12)
    wide = eo.two_tone_lines(beta, harmonic, phase, max_order=30)
    assert max(abs(wide.intensity_harmonic(k)) for k in range(1, 8)) < 1e-12
    step = 1e-5
    low, high = (eo.two_tone_lines(beta * g, harmonic * g, phase).powers
                 for g in (1 - step, 1 + step))
    for n in range(-3, 4):
        assert lines.power_slopes[n] == pytest.approx(
            (high.get(n, 0.0) - low.get(n, 0.0)) / (2 * step), abs=1e-8)


def test_without_a_harmonic_the_lines_are_those_of_one_tone():
    pure, two = phase_lines(1.79), eo.two_tone_lines(1.79, 0.0, 0.4)
    assert two.max_order == pure.max_order
    np.testing.assert_allclose(two.amplitudes, pure.amplitudes, atol=1e-16)


@pytest.mark.parametrize("level, low, high, left", [
    (-25.0, 0.876, 1.120, 1.26e-2), (-55.0, 0.996, 1.004, 1.265e-5)])
def test_c10_harmonic_moves_the_seed_and_fills_the_carrier_null(level, low, high, left):
    phases = np.linspace(0.0, 2.0 * np.pi, 241)
    seed = phase_lines(FIRST_ORDER_MAXIMUM).powers[-1]
    harmonic = eo.harmonic_index(FIRST_ORDER_MAXIMUM, level)
    ratio = [eo.two_tone_lines(FIRST_ORDER_MAXIMUM, harmonic, p).powers[-1] / seed
             for p in phases]
    assert min(ratio) == pytest.approx(low, rel=1e-3)
    assert max(ratio) == pytest.approx(high, rel=1e-3)

    harmonic = eo.harmonic_index(CARRIER_NULL, level)
    at_null = phase_lines(CARRIER_NULL).powers
    filled = []
    for phase in phases:
        carrier = eo.two_tone_lines(CARRIER_NULL, harmonic, phase).powers[0]
        assert carrier == pytest.approx(
            4 * at_null[2] * phase_lines(harmonic).powers[1] * math.sin(phase) ** 2,
            rel=2e-2, abs=2e-7)
        filled.append(carrier / at_null[-1])
    assert max(filled) == pytest.approx(left, rel=2e-2)


def test_reversing_the_harmonic_mirrors_the_lines():
    forward = eo.two_tone_lines(1.84, 0.1, 0.4)
    reversed_ = eo.two_tone_lines(1.84, 0.1, 0.4 + math.pi)
    assert abs(forward.powers[1] - forward.powers[-1]) > 1e-3
    for n in range(-5, 6):
        assert reversed_.powers[n] == pytest.approx(forward.powers[-n], abs=1e-14)
    # The same mirror image comes from reversing the whole phase.
    whole = eo.two_tone_lines(-1.84, -0.1, 0.4)
    assert whole.powers[1] == pytest.approx(forward.powers[-1], abs=1e-14)


# ---------------------------------------------------------------- polarisation

def test_c11_index_ratio_of_the_other_polarisation():
    # Rounded bulk constants of lithium niobate at 795 nm.
    bulk = eo.other_polarisation_ratio(2.26, 2.176, 0.31)
    assert bulk == pytest.approx(0.35, abs=0.005)
    assert 0.31 - 0.05 < bulk < 0.36 + 0.05


@pytest.mark.parametrize("aligned", (0.0, 0.9, 0.99, 1.0))
def test_both_polarisations_add_up_to_the_input(aligned):
    axis, other = phase_lines(1.84), phase_lines(0.35 * 1.84)
    guided = eo.split_polarisations(aligned, axis, other)
    assert guided.total == pytest.approx(1.0, abs=1e-12) and guided.rejected == 0.0
    # Weakly driven, the other polarisation is mostly carrier but not only.
    assert guided.other[0] == pytest.approx((1 - aligned) * other.powers[0], abs=1e-15)
    assert guided.other[-1] == pytest.approx((1 - aligned) * other.powers[1], abs=1e-15)
    rejected = eo.split_polarisations(aligned, axis)
    assert rejected.total == pytest.approx(1.0, abs=1e-12) and rejected.other == {}
    assert rejected.axis == guided.axis
    with pytest.raises(ValueError, match="between 0 and 1"):
        eo.split_polarisations(1.1, axis)


# ---------------------------------------------------------------- two arms

@pytest.mark.parametrize("a, b, theta, extinction", [
    (1.2, -1.2, 1.0, math.inf), (1.84, 0.0, 2.5, 20.0), (0.9, -0.7, -0.4, 25.0),
    (3.0, 1.0, math.pi, 30.0)])
def test_c12_two_arms_equal_the_transform_of_their_field(a, b, theta, extinction):
    e = 10 ** (-extinction / 20)
    lines = eo.two_arm_lines(a, b, theta, extinction)
    expected = _transform(lambda x: (
        0.5 * (1 + e) * np.exp(1j * (theta / 2 + a * np.sin(x)))
        + 0.5 * (1 - e) * np.exp(1j * (-theta / 2 + b * np.sin(x)))), lines.max_order)
    np.testing.assert_allclose(lines.amplitudes, expected, atol=1e-12)
    step = 1e-5
    low, high = (eo.two_arm_lines(a * g, b * g, theta, extinction).powers
                 for g in (1 - step, 1 + step))
    for n in range(-3, 4):
        assert lines.power_slopes[n] == pytest.approx(
            (high[n] - low[n]) / (2 * step), abs=1e-8)


def test_undriven_two_arm_modulator_spans_its_extinction():
    assert eo.two_arm_lines(0.0, 0.0, 0.0, 20.0).powers[0] == pytest.approx(1.0, rel=1e-12)
    assert eo.two_arm_lines(0.0, 0.0, math.pi, 20.0).powers[0] == pytest.approx(
        0.01, rel=1e-12)
    with pytest.raises(ValueError, match="extinction"):
        eo.two_arm_lines(1.0, -1.0, 0.0, 0.0)


@pytest.mark.parametrize("beta", (0.4, 1.3, FIRST_ORDER_MAXIMUM))
def test_c13_half_transmission_has_the_ratio_of_a_phase_modulator(beta):
    arms, path = eo.two_arm_lines(beta, -beta, math.pi / 2).powers, phase_lines(beta).powers
    assert arms[0] / arms[1] == pytest.approx(path[0] / path[1], rel=1e-12)
    assert arms[1] == pytest.approx(path[1] / 2, rel=1e-12)


def test_c14_minimum_transmission_leaves_the_extinction():
    def left(extinction, bias=0.0):
        lines = eo.two_arm_lines(FIRST_ORDER_MAXIMUM, -FIRST_ORDER_MAXIMUM,
                                 math.pi * (1 + bias), extinction)
        return lines.powers[0] / lines.powers[1]

    path = phase_lines(FIRST_ORDER_MAXIMUM).powers
    for extinction, expected in ((20.0, 0.00295), (30.0, 0.000295)):
        assert left(extinction) == pytest.approx(
            10 ** (-extinction / 10) * path[0] / path[1], rel=1e-12)
        assert left(extinction) == pytest.approx(expected, abs=1e-5)
    assert left(30.0, 0.05) == pytest.approx(0.0021, abs=1e-4)


def test_c15_best_first_order_of_opposite_arms():
    best = lambda theta: max(eo.two_arm_lines(b, -b, theta).powers[1]
                             for b in (FIRST_ORDER_MAXIMUM - 1e-3, FIRST_ORDER_MAXIMUM,
                                       FIRST_ORDER_MAXIMUM + 1e-3))
    assert best(math.pi) == pytest.approx(0.338567, abs=1e-6)
    assert best(math.pi / 2) == pytest.approx(0.338567 / 2, abs=1e-6)


@pytest.mark.parametrize("beta", (0.3, 1.2, 1.84, 2.39, CARRIER_NULL))
@pytest.mark.parametrize("degrees", (30.0, 60.0, 90.0, 120.0, 175.0))
def test_c16_three_lines_give_index_and_bias(beta, degrees):
    powers = eo.two_arm_lines(beta, -beta, math.radians(degrees)).powers
    found = eo.three_line_test(*(7.3 * powers[n] for n in (0, 1, 2)))
    assert found.applicable and found.beta == pytest.approx(beta, abs=1e-9)
    assert found.phase_difference == pytest.approx(math.radians(degrees), abs=1e-9)


@pytest.mark.parametrize("extinction, apparent", (
    (20.0, (11.4, 12.5, 90.0, 167.6, 168.6)), (30.0, (3.6, 6.2, 90.0, 173.8, 176.4))))
def test_c16_bias_with_a_finite_extinction(extinction, apparent):
    for degrees, seen in zip((0.0, 5.0, 90.0, 175.0, 180.0), apparent):
        lines = eo.two_arm_lines(1.2, -1.2, math.radians(degrees), extinction).powers
        powers = [lines[n] for n in (0, 1, 2)]
        known = eo.three_line_test(*powers, extinction_db=extinction)
        assert not known.apparent and known.beta == pytest.approx(1.2, abs=1e-9)
        # At both ends the angle enters only as a square.
        assert math.degrees(known.phase_difference) == pytest.approx(
            degrees, abs=1e-9 if 0 < degrees < 180 else 1e-5)
        blind = eo.three_line_test(*powers)
        assert blind.apparent
        assert math.degrees(blind.phase_difference) == pytest.approx(seen, abs=0.06)
    assert eo.bias_from_odd_over_even(0.0, 20.0) == 0.0
    assert eo.bias_from_odd_over_even(1e9, 20.0) == math.pi


def test_opposite_arms_share_both_markers_and_a_single_arm_has_no_null():
    for theta in (0.5, 2.0):
        at = lambda b: eo.two_arm_lines(b, -b, theta, 25.0)
        assert at(CARRIER_NULL).powers[0] < 1e-30
        assert abs(at(FIRST_ORDER_MAXIMUM).log_sensitivity(1)) < 1e-9
    single = [eo.two_arm_lines(b, 0.0, 0.5, 25.0).powers[0] for b in np.linspace(0, 5, 200)]
    assert min(single) > 0.05


def test_c16_the_three_line_test_knows_its_limits():
    path = phase_lines(1.5).powers
    found = eo.three_line_test(path[0], path[1], path[2])
    assert found.odd_over_even == pytest.approx(1.0, abs=1e-9) and found.apparent
    single = eo.two_arm_lines(1.5, 0.0, 1.0).powers
    refused = eo.three_line_test(single[0], single[1], single[2], drive="single arm")
    assert not refused.applicable and refused.beta is None
    for powers in ((0.0, 1.0, 0.0), (1.0, -0.1, 0.1), (1.0, 0.1, 0.0)):
        with pytest.raises(ValueError):
            eo.three_line_test(*powers)


def test_a_half_wave_voltage_must_say_what_it_refers_to():
    volts, v_pi = 2.0, 4.0
    path = eo.modulation_index(volts, v_pi)
    get = lambda refers, drive: eo.arm_indices(volts, v_pi, v_pi_refers_to=refers, drive=drive)
    assert get("phase difference", "opposite arms") == (path / 2, -path / 2)
    assert get("single path", "opposite arms") == (path, -path)
    assert get("phase difference", "single arm") == get("single path", "single arm") == (path, 0.0)
    with pytest.raises(TypeError):
        eo.arm_indices(volts, v_pi, drive="opposite arms")
    for refers, drive in ((None, "single arm"), ("single path", "push")):
        with pytest.raises(ValueError):
            get(refers, drive)


@pytest.mark.parametrize("ratio, phase, opposite, single", [
    (4.7, 0.147, 0.076, 0.085), (7.1, 0.109, 0.059, 0.079)])
def test_c29_largest_first_order_at_a_fixed_carrier_ratio(ratio, phase, opposite, single):
    """What each device can give at most when the carrier is ``ratio`` times the seed."""
    beta = eo.index_from_carrier_ratio(ratio, side="below")
    assert phase_lines(beta).powers[1] == pytest.approx(phase, abs=1e-3)

    betas = np.linspace(0.05, FIRST_ORDER_MAXIMUM, 1500)
    best_opposite = best_single = 0.0
    for b in betas:
        # Even and odd powers follow cos² and sin² of the half bias: solve for the bias.
        even = eo.two_arm_lines(b, -b, 0.0).powers[0]
        odd = eo.two_arm_lines(b, -b, math.pi).powers[1]
        bias = 2 * math.atan(math.sqrt(even / (ratio * odd)))
        lines = eo.two_arm_lines(b, -b, bias).powers
        assert lines[0] / lines[1] == pytest.approx(ratio, rel=1e-9)
        best_opposite = max(best_opposite, lines[1])
        # The first order of one driven arm does not depend on the bias.
        top, bottom = (eo.two_arm_lines(b, 0.0, t).powers for t in (0.0, math.pi))
        if bottom[0] <= ratio * top[1] <= top[0]:
            best_single = max(best_single, top[1])
    assert best_opposite == pytest.approx(opposite, abs=1e-3)
    assert best_single == pytest.approx(single, abs=1e-3)
    assert best_single <= 0.0847


# ---------------------------------------------------------------- the design

def test_every_constraint_of_the_design_has_its_named_test():
    root = Path(__file__).parents[1]
    design = (root / "docs" / "sabes_eom" / "design.md").read_text(encoding="utf-8")
    defined = "".join((root / "tests" / name).read_text(encoding="utf-8") for name in (
        "test_electro_optic.py", "test_sabes_eom.py", "test_sabes_eom_drive_noise.py",
        "test_sabes_eom_scan.py", "test_sabes_optics.py"))
    table = dict(re.findall(r"^\| (C\d\d) \| (`test_.*`) \|$", design, re.M))
    assert sorted(table) == [f"C{number:02d}" for number in range(1, 30)]
    for names in table.values():
        for name in re.findall(r"`(\w+)`", names):
            assert f"def {name}(" in defined, name
