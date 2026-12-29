"""Saturated amplifier, its laws and its spontaneous emission.

    python -m pytest -q tests/test_optical_amplifier.py

Constraint numbers are those of docs/sabes_ta/design.md, section 4. The values of
`reference_values.json` were calculated with mpmath to 30 digits, without SciPy.
"""
import json
import math
import re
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


# ---------------------------------------------------------------- spontaneous emission

POWER = 0.038


@pytest.mark.parametrize("row", REFERENCE["ase_density"], ids=lambda row: row["id"])
def test_c09_density_from_a_noise_figure(row):
    density = oa.density_from_noise_figure(row["noise_figure_db"], row["input_mw"] * 1e-3, NU)
    assert density.per_hz == pytest.approx(row["density_per_line_power_per_hz"], rel=1e-12)
    assert "full input coupling assumed" in density.origin and not density.is_bound


def test_c09_c13_density_goes_with_one_over_the_power_that_enters():
    full = oa.density_from_noise_figure(6.0, POWER, NU, 1.0)
    assert full.origin == "noise figure"
    assert oa.density_from_noise_figure(6.0, POWER / 2, NU, 1.0).per_hz == pytest.approx(
        2.0 * full.per_hz, rel=1e-15)
    assert oa.density_from_noise_figure(6.0, POWER, NU, 0.5).per_hz == pytest.approx(
        2.0 * full.per_hz, rel=1e-15)
    for arguments in ((2.0, POWER, NU), (6.0, 0.0, NU), (6.0, POWER, NU, 1.2)):
        with pytest.raises(ValueError):
            oa.density_from_noise_figure(*arguments)


def test_c10_published_densities_and_widths():
    per_nm = constants.C_LIGHT * 1e-9 / 780e-9 ** 2
    for excess, line, share, density, width_nm in (
            (22e-9, 0.323, 0.056, 1.14e-14, 10.0), (7.9e-9, 0.410, 0.014, 3.2e-15, 8.8)):
        r = oa.density_in_band(excess / line, 6e6)
        assert r.per_hz == pytest.approx(density, rel=0.01)
        assert oa.effective_width_hz(share, r) / per_nm == pytest.approx(width_nm, abs=0.4)
    bound = oa.density_in_band(10 ** -8.2, 6e6, is_bound=True)
    assert bound.per_hz == pytest.approx(1.05e-15, rel=0.005) and bound.is_bound
    assert oa.density_in_band(0.7e-9 / 0.130, 6e6).per_hz == pytest.approx(9.0e-16, rel=0.005)
    assert oa.density_in_band(0.7e-9 / 0.200, 6e6).per_hz == pytest.approx(5.8e-16, rel=0.01)


def test_c11_a_share_gives_a_density_only_with_a_width():
    assert oa.density_from_share(0.03) is None
    ten_nm = oa.Continuum.from_nm("flat", 10.0, 794.979e-9).width_hz
    pedestal = oa.density_from_share(0.03, ten_nm)
    assert pedestal.per_hz == pytest.approx(6.5e-15, rel=0.005)
    assert pedestal.origin.startswith("estimate")
    assert pedestal.per_hz / oa.density_from_noise_figure(6.0, POWER, NU).per_hz == (
        pytest.approx(500.0, rel=0.01))
    assert oa.ratio_from_share(0.03) == pytest.approx(0.0309, abs=5e-5)
    assert oa.share_from_ratio(oa.ratio_from_share(0.03)) == pytest.approx(0.03, rel=1e-15)
    for share in (-0.1, 1.0):
        with pytest.raises(ValueError):
            oa.density_from_share(share)
    with pytest.raises(ValueError):
        oa.density_from_share(0.03, 0.0)


def test_c14_modulator_raises_the_density_next_to_a_line():
    share = REFERENCE["modulator"]["first_order_share"]
    quantum = oa.density_from_noise_figure(6.0, POWER, NU)
    ratio = oa.behind_phase_modulator(quantum, share).per_hz / quantum.per_hz
    assert ratio == pytest.approx(REFERENCE["modulator"]["line_to_ase_penalty"], rel=1e-12)
    best = REFERENCE["modulator"]["largest_first_order_share"]
    assert 1.0 / best == pytest.approx(2.954, abs=5e-4)
    with pytest.raises(ValueError):
        oa.behind_phase_modulator(quantum, 0.0)


def test_c15_beat_rin_and_its_bound():
    r = oa.Density(1e-17, "measured")
    share = REFERENCE["modulator"]["first_order_share"]
    assert oa.beat_rin(r).per_hz == 4e-17 and oa.beat_rin(r).is_bound
    assert not oa.beat_rin(r, 1.0).is_bound
    assert oa.beat_rin(r, 0.0).per_hz == 0.0
    assert oa.beat_rin(r, 1.0, share).per_hz == pytest.approx(4e-17 / share, rel=1e-14)
    assert oa.beat_rin(r, 0.0, share).per_hz == pytest.approx(
        4e-17 * (1.0 - share) / share, rel=1e-14)
    for arguments in ((r, 1.1), (r, None, 0.0)):
        with pytest.raises(ValueError):
            oa.beat_rin(*arguments)


def test_bounds_stay_bounds():
    bound = oa.density_in_band(1e-8, 6e6, is_bound=True)
    for derived in (bound.times(2.0), oa.behind_phase_modulator(bound, 0.3),
                    oa.beat_rin(bound, 1.0), oa.beat_rin(bound, 0.5, 0.3)):
        assert derived.is_bound and derived.origin == bound.origin


@pytest.fixture(scope="module")
def field_records():
    """RIN over 4r of a line in white ASE, before and behind modulator and etalons.

    In the second set the amplitude part of the ASE near the line is taken out, as a
    fully saturated amplifier would do. Twenty times as many records, four seeds, give
    0.994, 2.935 and 1.957 with errors of 0.004, 0.012 and 0.008.
    """
    rng = np.random.default_rng(2)
    count, rate, density = 2 ** 18, 64e9, 2e-14
    share = REFERENCE["modulator"]["first_order_share"]
    index = REFERENCE["modulator"]["index"]
    time = np.arange(count) / rate
    offset = np.fft.fftfreq(count, 1.0 / rate)
    tone = round(3.0e9 * count / rate) * rate / count
    finesse = 1.0 / math.sin(math.pi * 0.95 / 34.0) ** 2
    field_filter = (1.0 + finesse * np.sin(np.pi * (offset + tone) / 17e9) ** 2) ** -1.5
    drive = np.exp(-1j * index * np.sin(2.0 * np.pi * tone * time))
    slow = slice(4, 124)  # 1 to 30 MHz, far below the tone and the filter width

    def rin(field):
        power = np.abs(field) ** 2
        spectrum = np.fft.rfft(power / power.mean() - 1.0)
        return 2.0 * np.mean(np.abs(spectrum[slow]) ** 2) / rate / count / (4.0 * density)

    def one(quiet):
        noise = (rng.standard_normal(count) + 1j * rng.standard_normal(count)) * math.sqrt(
            density * rate / 2.0)
        if quiet:
            near = np.fft.ifft(np.where(np.abs(offset) < 1.4e9, np.fft.fft(noise), 0.0))
            noise = noise - near.real
        field = 1.0 + noise
        seed = np.fft.ifft(np.fft.fft(field * drive) * field_filter)
        return rin(field), rin(seed)

    def summary(quiet):
        rows = np.array([one(quiet) for _ in range(24)])
        return rows.mean(axis=0), rows.std(axis=0, ddof=1) / math.sqrt(len(rows))

    return share, summary(False), summary(True)


def test_c15_c19_field_record_shows_the_beat_formulas(field_records):
    share, (mean, error), (quiet, quiet_error) = field_records
    assert np.all(error < 0.08)
    ase = oa.Density(1.0, "unit")
    unit = lambda kappa, part: oa.beat_rin(ase, kappa, part).per_hz / 4.0
    assert abs(mean[0] - unit(1.0, 1.0)) < 3.0 * error[0]
    assert abs(mean[1] - unit(1.0, share)) < 3.0 * error[1]
    assert quiet[0] < 0.01
    assert abs(quiet[1] - unit(0.0, share)) < 3.0 * quiet_error[1]


def test_c20_excess_over_shot_noise():
    """Published: gain 26 dB and a noise figure of 3 dB give 29 dB."""
    input_w = 1e-6
    density = oa.density_from_noise_figure(3.0103, input_w, NU, 1.0)
    excess = oa.excess_over_shot(oa.beat_rin(density, 1.0).per_hz, input_w * 10 ** 2.6, NU)
    assert 10 * math.log10(1.0 + excess) == pytest.approx(29.0, abs=0.02)
    power = 8e-6
    r = oa.Density(1.05e-15, "measured", True)
    assert oa.excess_over_shot(oa.beat_rin(r).per_hz, power, NU) == pytest.approx(
        2.0 * oa.photons_per_mode(r, power, NU), rel=1e-12)
    assert oa.excess_over_shot(1e-13, power, NU, 0.5) == pytest.approx(
        0.5 * oa.excess_over_shot(1e-13, power, NU), rel=1e-15)


# ---------------------------------------------------------------- continuum behind filters

def _airy(spacing_hz, coefficient):
    return lambda nu: 1.0 / (1.0 + coefficient * np.sin(np.pi * nu / spacing_hz) ** 2)


@pytest.mark.parametrize("row", REFERENCE["airy"], ids=lambda row: row["id"])
def test_c16_comb_mean_equals_the_30_digit_values(row):
    mean = oa.equal_comb_mean(row["coefficient_of_finesse"], row["stages"])
    assert mean == pytest.approx(row["numerical"], rel=1e-12)
    # 300 orders of one spacing, by quadrature.
    filters = [_airy(17e9, row["coefficient_of_finesse"])] * row["stages"]
    assert oa.continuum_transmission(
        filters, oa.Continuum("flat", 300 * 17e9), 40e6) == pytest.approx(mean, rel=1e-9)


def test_c16_spacings_that_differ_pass_less():
    coefficient = REFERENCE["airy"][0]["coefficient_of_finesse"]
    row = lambda apart: [_airy(17e9 * (1.0 + part * apart), coefficient) for part in (-1, 0, 1)]
    flat = oa.Continuum.from_nm("flat", 10.0, 794.979e-9)
    gauss = oa.Continuum.from_nm("gaussian", 4.0, 794.979e-9)
    passed = lambda apart, light: oa.continuum_transmission(row(apart), light, 40e6)
    assert passed(1e-3, flat) == pytest.approx(0.0069, rel=0.02)
    assert passed(1e-3, gauss) == pytest.approx(0.014, rel=0.04)
    assert passed(1e-2, flat) == pytest.approx(0.002, rel=0.1)
    assert passed(1e-3, flat) < passed(0.0, flat) == pytest.approx(
        oa.equal_comb_mean(coefficient, 3), rel=0.01)


def test_c18_continuum_is_flat_over_the_lines():
    light = oa.Continuum.from_nm("gaussian", 4.0, 794.979e-9)
    sigma = light.width_hz / math.sqrt(8.0 * math.log(2.0))
    off_peak = light.density(np.array([sigma, sigma + 6.0e9]))
    assert 1.0 - off_peak[1] / off_peak[0] == pytest.approx(0.0074, abs=3e-4)
    red = oa.Continuum.from_nm("gaussian", 4.0, 794.979e-9, centre_nm=2.0)
    assert red.centre_hz < 0.0 and red.density(0.0) == pytest.approx(0.5, rel=1e-12)


def test_continuum_refuses_what_it_cannot_do():
    with pytest.raises(ValueError, match="shape"):
        oa.Continuum("square", 1e12)
    with pytest.raises(ValueError, match="width"):
        oa.Continuum("flat", 0.0)
    with pytest.raises(ValueError, match="step"):
        oa.continuum_transmission([], oa.Continuum("flat", 1e9), 1e9)
    with pytest.raises(ValueError):
        oa.equal_comb_mean(100.0, 4)
    with pytest.raises(ValueError, match="origin"):
        oa.Density(1.0, "")
    with pytest.raises(ValueError, match="finite"):
        oa.Density(math.nan, "measured")


def test_c23_photons_per_mode_in_a_strong_beam():
    assert oa.photons_per_mode(oa.density_from_noise_figure(6.0, POWER, NU), 0.6, NU) == (
        pytest.approx(32.0, abs=1.0))
    assert oa.photons_per_mode(oa.Density(1.05e-15, "measured", True), 0.6, NU) == (
        pytest.approx(2500.0, rel=0.02))


def test_a_value_on_a_lower_estimate_is_never_called_an_upper_bound():
    low = oa.density_from_noise_figure(6.0, 0.038, NU)
    known = oa.density_from_noise_figure(6.0, 0.038, NU, input_coupling=0.5)
    assert low.from_lower_estimate and not known.from_lower_estimate
    assert known.per_hz == 2.0 * low.per_hz
    assert oa.beat_rin(known).is_bound
    for derived in (oa.beat_rin(low), oa.behind_phase_modulator(low, 0.3), known.plus(low),
                    low.times(2.0, is_bound=True)):
        assert derived.from_lower_estimate and not derived.is_bound


# ---------------------------------------------------------------- the design

def test_every_constraint_of_the_design_has_its_named_test():
    root = Path(__file__).parents[1]
    design = (root / "docs" / "sabes_ta" / "design.md").read_text(encoding="utf-8")
    defined = "".join((root / "tests" / name).read_text(encoding="utf-8") for name in (
        "test_optical_amplifier.py", "test_sabes_amplifier.py", "test_sabes_amplifier_noise.py",
        "test_sabes_amplifier_scan.py"))
    table = dict(re.findall(r"^\| (C\d\d) \| (`test_.*`) \|$", design, re.M))
    assert sorted(table) == [f"C{number:02d}" for number in range(1, 28)]
    for names in table.values():
        for name in re.findall(r"`(\w+)`", names):
            assert f"def {name}(" in defined, name
