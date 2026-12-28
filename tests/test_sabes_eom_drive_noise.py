"""Noise of the modulator drive and the beat estimate (EO08), backend only.

    python -m pytest -q tests/test_sabes_eom_drive_noise.py

Noise densities here are examples. The module has no default for them. Constraint
numbers are those of docs/sabes_eom/design.md, section 4.
"""
import math
from dataclasses import replace

import numpy as np
import pytest

from gabes import constants, electro_optic as eo
from sabes import bridge
from sabes import detection as detection_model
from sabes.apparatus import default_apparatus
from sabes.beamline import SetupSettings, build_source_chain
from sabes.calibration import default_calibration
from sabes.detection import DetectionSettings
from sabes.eom_stage import PhysicalModulator
from sabes.noise import DriveNoise, drive_noise
from sabes.session_export import session_payload

BETA = 1.7934827181550856
UNIT = DriveNoise(0.0, 1e5, "unit density")     # S_alpha = 1 / Hz, so results are factors


def _chain(beta=None, **changes):
    settings = replace(SetupSettings(), **changes)
    if beta is not None:
        settings = replace(settings, eom_model="physical",
                           eom_physical=PhysicalModulator(index=beta))
    return build_source_chain(settings)


def _factor(result, largest):
    rows = [row for row in result.lines if row.order != -1 and abs(row.order) <= largest]
    return abs(sum(row.log_sensitivity * row.detector_power_w for row in rows)
               / sum(row.detector_power_w for row in rows))


def test_c17_seed_noise_vanishes_at_the_first_order_maximum():
    assert drive_noise(_chain(eo.FIRST_ORDER_MAXIMUM), UNIT).seed_rin_per_hz < 1e-12
    default = drive_noise(_chain(), UNIT)
    assert default.seed_rin_per_hz == pytest.approx(0.0146, abs=1e-4)
    assert default.seed_rin_per_hz == pytest.approx(
        drive_noise(_chain(BETA), UNIT).seed_rin_per_hz, rel=1e-9)


@pytest.mark.parametrize("beta, to_second, all_lines", (
    (eo.FIRST_ORDER_MAXIMUM, 0.460, 0.263), (BETA, 0.525, 0.352)))
def test_c27_unwanted_lines_add_with_sign(beta, to_second, all_lines):
    """The third order pulls against the carrier, so a sum to order 2 is too large."""
    chain = _chain(beta, eom_frequency_hz=constants.NU_GROUND_HF)
    result = drive_noise(chain, UNIT)
    assert _factor(result, 2) == pytest.approx(to_second, abs=1e-3)
    assert abs(result.unwanted_factor) == pytest.approx(all_lines, abs=1e-3)
    assert result.unwanted_rin_per_hz == pytest.approx(result.unwanted_factor ** 2)
    # A power-weighted mean of the RINs of single lines is far off.
    unwanted = [row for row in result.lines if row.order != -1]
    mean = (sum(row.rin_per_hz * row.detector_power_w for row in unwanted)
            / sum(row.detector_power_w for row in unwanted))
    assert math.sqrt(mean) > 3.0

    # The same from a record in which the drive itself moves.
    wobble = 1e-4 * np.sin(2 * np.pi * np.arange(16) / 16)
    share = {line.offset_hz: line.power_w / fraction for line, fraction in zip(
        chain.seed.lines, eo.phase_lines(beta).powers.values())}
    total = np.array([sum(
        share[line.offset_hz] * eo.phase_lines(beta * (1 + a), chain.modulator.lines
                                               .max_order).powers[n]
        for n, line in zip(chain.modulator.lines.orders, chain.seed.lines) if n != -1)
        for a in wobble])
    slope = (total / total.mean() - 1) @ wobble / (wobble @ wobble)
    assert slope == pytest.approx(result.unwanted_factor, abs=1e-5)


def test_c27_a_pure_phase_modulator_moves_no_total_power():
    slopes = eo.phase_lines(BETA, 20).power_slopes
    assert abs(math.fsum(slopes.values())) < 1e-12


def test_the_detector_budget_returns_the_noise_of_the_summed_light():
    """The budget adds modes as independent. Its input is chosen to make up for that."""
    chain, density = _chain(), -110.0
    result = drive_noise(chain, DriveNoise(density, 1e5, "example"))
    calibration, detection = default_calibration(), DetectionSettings()
    settings = SetupSettings()
    geometry = detection_model.geometry(chain, settings, detection, calibration)

    def budget(chosen):
        return detection_model.readout(geometry, chain, (3.0, 2.0), settings, chosen,
                                       calibration).eom_noise

    quiet = replace(detection, eom_unwanted_rin_db_per_hz=-math.inf)
    loaded = budget(result.detection_settings(quiet, measured_behind_eom=False))
    current = sum(mode.photocurrent_a for mode in loaded.modes)
    assert loaded.classical_rin_psd_a2_per_hz == pytest.approx(
        current ** 2 * result.unwanted_rin_per_hz, rel=1e-9)
    # On top of a RIN of another origin it adds, and a measured one already holds it.
    both = budget(result.detection_settings(detection, measured_behind_eom=False))
    assert both.classical_rin_psd_a2_per_hz == pytest.approx(
        budget(detection).classical_rin_psd_a2_per_hz
        + loaded.classical_rin_psd_a2_per_hz, rel=1e-9)
    assert result.detection_settings(detection, measured_behind_eom=True) is detection


def test_seed_part_goes_to_the_solver_input_once():
    result = drive_noise(_chain(), DriveNoise(-110.0, 1e5, "example"))
    added = result.solver_parameters(seed_rin_scaled=2.0, measured_behind_eom=False)
    assert added["seed_classical_rin_scaled"] == pytest.approx(
        2.0 + 0.01463 * 1e-11 * 1e14, rel=1e-3)
    assert result.solver_parameters(seed_rin_scaled=2.0, measured_behind_eom=True) == {
        "seed_classical_rin_scaled": 2.0}


def test_cross_term_is_the_covariance_the_budget_leaves_out():
    result = drive_noise(_chain(), UNIT, probe_transmission=0.9)
    seed = next(row for row in result.lines if row.order == -1)
    unwanted = [row for row in result.lines if row.order != -1]
    parts = (seed.log_sensitivity * seed.detector_power_w,
             sum(row.log_sensitivity * row.detector_power_w for row in unwanted))
    assert result.cross_term_w2_per_hz == pytest.approx(
        sum(parts) ** 2 - parts[0] ** 2 - parts[1] ** 2, rel=1e-9)
    # Below the first-order maximum the seed grows with the drive and the carrier falls.
    assert result.cross_term_w2_per_hz < 0.0


def test_c19_rf_phase_noise_becomes_frequency_noise():
    assert eo.line_frequency_noise(-124.0, 1e5) == pytest.approx(0.008, abs=1e-4)
    assert eo.line_frequency_noise(-124.0, 1e5, order=-3) == pytest.approx(
        9 * eo.line_frequency_noise(-124.0, 1e5), rel=1e-12)
    on_flank = 10 * math.log10((2.1e-9) ** 2 * eo.line_frequency_noise(-124.0, 1e5))
    assert on_flank == pytest.approx(-195.0, abs=1.0)
    noise = DriveNoise(-math.inf, 1e5, "example", phase_ssb_dbc_per_hz=-124.0)
    centred = drive_noise(_chain(), noise)
    detuned = drive_noise(_chain(etalon_detune_ghz=(0.3, -0.3, 0.3)), noise)
    # The bound does not let opposite flanks cancel.
    assert centred.seed_rin_from_phase_per_hz < 1e-30 < detuned.seed_rin_from_phase_per_hz
    assert centred.seed_rin_per_hz == centred.unwanted_rin_per_hz == 0.0
    assert drive_noise(_chain(), UNIT).seed_rin_from_phase_per_hz is None


def test_noise_needs_its_source_and_has_no_default():
    with pytest.raises(TypeError):
        DriveNoise()
    for wrong in (dict(source=""), dict(amplitude_db_per_hz=math.nan),
                  dict(analysis_frequency_hz=0.0)):
        with pytest.raises(ValueError):
            DriveNoise(**(dict(amplitude_db_per_hz=-110.0, analysis_frequency_hz=1e5,
                               source="example") | wrong))


# ---------------------------------------------------------------- beat estimate

BEAT = dict(overlap=1.0, delay_s=50e-9, frequency_noise_hz2_per_hz=3e4, analysis_hz=1e5)


@pytest.mark.parametrize("change", (dict(a=0.0), dict(b=0.0), dict(overlap=0.0),
                                    dict(delay_s=0.0), dict(sine_squared=0.0)))
def test_c26_beat_vanishes_without_any_one_of_its_causes(change):
    powers = [change.pop("a", 1e-6), change.pop("b", 1e-6)]
    assert eo.beat_current_psd(*powers, 0.6, **(BEAT | change)) == 0.0


def test_c26_beat_agrees_with_a_simulated_frequency_noise_record():
    rate, points, s_nu = 5e6, 2 ** 21, 30.0
    draw = np.random.default_rng(7).normal(0.0, math.sqrt(s_nu * rate / 2), points)
    phase = 2 * np.pi * np.cumsum(draw) / rate
    shift = 5                                     # one microsecond of delay
    relative = phase[shift:] - phase[:-shift]
    power_a, power_b, response = 2e-9, 5e-6, 0.6
    current = 2 * response * math.sqrt(power_a * power_b) * np.cos(np.pi / 2 + relative)
    blocks = current[:current.size // 4096 * 4096].reshape(-1, 4096)
    spectrum = (np.abs(np.fft.rfft(blocks - blocks.mean(), axis=1)) ** 2).mean(axis=0)
    density = 2 * spectrum / (rate * 4096)
    frequency = np.fft.rfftfreq(4096, 1 / rate)
    band = (frequency > 5e4) & (frequency < 1.5e5)
    expected = np.mean([eo.beat_current_psd(
        power_a, power_b, response, overlap=1.0, delay_s=shift / rate,
        frequency_noise_hz2_per_hz=s_nu, analysis_hz=f) for f in frequency[band]])
    assert density[band].mean() == pytest.approx(expected, rel=0.05)


def test_c26_example_of_the_design_reaches_the_shot_noise():
    """100 kHz linewidth, 50 ns: 0.09 µW of geometric mean against 200 µW."""
    s_nu = 1e5 / math.pi                          # one-sided, Lorentzian line
    response = 0.6
    beat = eo.beat_current_psd(0.09e-6, 0.09e-6, response, overlap=1.0, delay_s=50e-9,
                               frequency_noise_hz2_per_hz=s_nu, analysis_hz=1e5)
    shot = 2 * constants.ELEMENTARY_CHARGE * response * 200e-6
    assert beat == pytest.approx(shot, rel=0.15)


@pytest.mark.parametrize("wrong", (dict(overlap=1.2), dict(sine_squared=-0.1),
                                   dict(delay_s=-1e-9), dict(analysis_hz=0.0)))
def test_impossible_beats_are_refused(wrong):
    with pytest.raises(ValueError):
        eo.beat_current_psd(1e-6, 1e-6, 0.6, **(BEAT | wrong))


# ---------------------------------------------------------------- off by default

def test_nothing_on_the_default_path_knows_the_drive_noise(monkeypatch):
    def refuse(*_, **__):
        raise AssertionError("drive noise used on the default path")
    before = [bridge.run(replace(SetupSettings(), eom_rf_dbm=dbm), solve=False)
              for dbm in (15.0, 18.0, 21.0)]
    monkeypatch.setattr("sabes.noise.drive_noise", refuse)
    monkeypatch.setattr("sabes.noise.electro_optic.beat_current_psd", refuse)
    for result in before:
        again = bridge.run(result.settings, solve=False)
        assert again.params == result.params
        assert again.params.get("seed_classical_rin_scaled", 0.0) == 0.0
    assert DetectionSettings().eom_unwanted_rin_db_per_hz == -100.0


def test_export_holds_the_table_per_line():
    calibration, detection = default_calibration(), DetectionSettings()
    result = bridge.run(SetupSettings(), calibration, detection, solve=False)
    args = (result, detection, calibration, default_apparatus(), "example")
    assert "eom_drive_noise" not in session_payload(*args)
    noise = drive_noise(result.chain, DriveNoise(-110.0, 1e5, "example"))
    record = session_payload(*args, drive_noise=noise)["eom_drive_noise"]
    assert record["source"] == "example" and "omitted_cross_term_w2_per_hz" in record
    rows = {row["order"]: row for row in record["lines"]}
    assert rows[0]["log_sensitivity"] == pytest.approx(-6.07, abs=0.01)
