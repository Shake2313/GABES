"""Intensity noise of the amplified light (TA06), backend only.

    python -m pytest -q tests/test_sabes_amplifier_noise.py

Noise densities here are examples. The module has no default for them. Constraint
numbers are those of docs/sabes_ta/design.md, section 4.
"""
import json
import math
from dataclasses import replace

import numpy as np
import pytest

from gabes import constants, detection as photodetection, optical_amplifier as oa
from gabes.fwm_experiment_noise import experimental_jasperse_readout
from gabes.jasperse import jasperse_distributed_noise
from sabes import bridge
from sabes.amplifier_stage import AseInput, OutputTable, PhysicalAmplifier
from sabes.apparatus import default_apparatus
from sabes.ase_budget import ase_budget
from sabes.beamline import SetupSettings, build_source_chain
from sabes.calibration import default_calibration
from sabes.detection import DetectionSettings
from sabes.noise import (RIN_PLANES, AmplifierNoise, DriveNoise, MeasuredRin, OneEyeTest,
                         amplifier_noise, drive_noise, pump_gain_slopes, pump_noise_estimate)
from sabes.session_export import session_payload

DEFAULT = SetupSettings()
CHAIN = build_source_chain()
ONE_POLE = oa.OnePoleLaw(0.5, 1.05, 0.020)
NU = CHAIN.carrier_frequency.absolute_hz
SHARE = CHAIN.eom_output.power_at(CHAIN.seed_offset_hz) / CHAIN.eom_output.total_power_w
BOUND = oa.Density(1.05e-15, "published", True)


def _chain(**inputs):
    if "table" not in inputs:
        inputs = dict(law=ONE_POLE) | inputs
    return build_source_chain(replace(DEFAULT, ta_model="physical",
                                      ta_physical=PhysicalAmplifier(**inputs)))


def _noise(**inputs):
    return AmplifierNoise(**(dict(analysis_frequency_hz=1e5, source="example") | inputs))


def _rin(plane, level=-130.0):
    return MeasuredRin(level, plane, "example")


GUIDED = _chain(ase=AseInput(density=BOUND, plane="behind fibre"))
DRIVE = drive_noise(GUIDED, DriveNoise(-110.0, 1e5, "example"))


# ---------------------------------------------------------------- parts

def test_c06_laser_noise_passes_as_the_input_sensitivity_says():
    result = amplifier_noise(CHAIN, _noise(measured=[_rin("laser")]))
    assert result.seed_rin_per_hz == pytest.approx(1e-13 * 0.3448 ** 2, rel=1e-3)
    assert result.pump_rin_per_hz == result.seed_rin_per_hz
    assert 10 * math.log10(result.seed_rin_per_hz) == pytest.approx(-130.0 - 9.25, abs=0.01)


def test_c07_current_noise():
    result = amplifier_noise(CHAIN, _noise(current_asd_a_per_rthz=1e-7))
    assert 10 * math.log10(result.pump_rin_per_hz) == pytest.approx(-146.0, abs=0.03)
    assert result.seed_rin_per_hz == result.pump_rin_per_hz and not result.seed_is_bound


def test_c15_ase_of_seed_and_pump():
    result = amplifier_noise(GUIDED, _noise())
    assert result.pump_rin_per_hz == pytest.approx(4.0 * 1.05e-15, rel=1e-12)
    assert result.seed_rin_per_hz == pytest.approx(4.0 * 1.05e-15 / SHARE, rel=1e-12)
    assert result.seed_is_bound
    # A saturated amplifier can only quieten the part that arises in it.
    quiet = amplifier_noise(GUIDED, _noise(kappa=0.0))
    assert quiet.pump_rin_per_hz == 0.0
    assert quiet.seed_rin_per_hz == pytest.approx(4.2e-15 * (1.0 - SHARE) / SHARE, rel=1e-12)


def test_table_of_the_design_for_the_seed_alone_and_the_difference():
    """Section 5: 8 µW of seed, gains 15 and 14, equal efficiency 0.85."""
    for density, alone, difference in ((oa.density_from_noise_figure(6.0, 0.038, NU), 0.0025, 1e-4),
                                       (BOUND, 0.20, 0.006), (oa.Density(3.2e-15, "p"), 0.61, 0.018),
                                       (oa.Density(1.14e-14, "p"), 2.2, 0.063)):
        rin = oa.beat_rin(density, 1.0, SHARE).per_hz
        excess = oa.excess_over_shot(rin, 8e-6, NU)
        assert excess == pytest.approx(alone, rel=0.03)
        assert oa.excess_in_difference(excess, (15, 14), (0.85, 0.85)) == pytest.approx(
            difference, rel=0.03, abs=5e-5)


def test_self_beat_is_reported_and_not_added():
    chain = _chain(ase=AseInput(share=0.03, width_hz=4.7e12))
    result = amplifier_noise(chain, _noise())
    assert result.self_beat_over_beat == pytest.approx(0.5 * 0.03 / 0.97, rel=1e-12)
    assert amplifier_noise(GUIDED, _noise()).self_beat_over_beat is None


# ---------------------------------------------------------------- planes

NAMES = ("laser", "amplifier current", "ASE beat", "ASE of the other lines", "modulator drive")
COUNTED = {None: (True, True, True, True, True), "laser": (False, True, True, True, True),
           "after TA": (False, False, False, True, True),
           "seed line behind EOM": (False,) * 5, "at the cell": (False,) * 5}


@pytest.mark.parametrize("plane", (None, *RIN_PLANES))
def test_a_measured_rin_replaces_what_arose_before_it(plane):
    measured = [] if plane is None else [_rin(plane)]
    result = amplifier_noise(GUIDED, _noise(measured=measured, current_asd_a_per_rthz=1e-7),
                             drive=DRIVE)
    rows = {part.name: part for part in result.seed_parts}
    assert set(rows) == {*NAMES, *(["measured"] if measured else [])}
    assert tuple(rows[name].counted for name in NAMES) == COUNTED[plane]
    # No source is in the sum twice, and none that is later is missing.
    values = {"amplifier current": 0.25e-14, "ASE beat": 4.2e-15,
              "ASE of the other lines": 4.2e-15 * (1 - SHARE) / SHARE,
              "modulator drive": DRIVE.seed_rin_per_hz}
    expected = sum(v for name, v in values.items() if rows[name].counted)
    if measured:
        expected += 1e-13 * (0.34482758620689 ** 2 if plane == "laser" else 1.0)
    assert result.seed_rin_per_hz == pytest.approx(expected, rel=1e-9)
    assert result.measured_behind_eom == (plane in ("seed line behind EOM", "at the cell"))


def test_the_last_plane_wins_and_the_pump_never_sees_the_modulator():
    noise = _noise(measured=[_rin("seed line behind EOM", -120.0), _rin("laser"), _rin("after TA", -140.0)])
    result = amplifier_noise(GUIDED, noise, drive=DRIVE)
    assert result.seed_rin_per_hz == pytest.approx(1e-12, rel=1e-12)
    assert result.pump_rin_per_hz == pytest.approx(1e-14, rel=1e-12)
    assert {part.arises for part in result.pump_parts} <= set(RIN_PLANES[:2])


def test_the_drive_noise_is_added_once():
    both = amplifier_noise(GUIDED, _noise(), drive=DRIVE)
    alone = amplifier_noise(GUIDED, _noise())
    assert both.seed_rin_per_hz - alone.seed_rin_per_hz == pytest.approx(
        DRIVE.seed_rin_per_hz, rel=1e-9)
    # The two ways into the solver agree, each used alone.
    assert both.solver_parameters(seed_rin_scaled=1.0) == pytest.approx(
        DRIVE.solver_parameters(**{"measured_behind_eom": both.measured_behind_eom,
                                   "seed_rin_scaled": alone.solver_parameters(
                                       seed_rin_scaled=1.0)["seed_classical_rin_scaled"]}))


# ---------------------------------------------------------------- into the solver

@pytest.mark.parametrize("gains, efficiencies, factor", (
    ((15.0, 14.0), (0.85, 0.85), 0.0293), ((10.0, 9.0), (0.9, 0.7), None),
    ((5.0, 4.0), (0.8, 0.8), None)))
def test_c21_closed_form_equals_the_distributed_model(gains, efficiencies, factor):
    squeeze = math.acosh(math.sqrt(gains[0]))
    read = lambda fano: float(jasperse_distributed_noise(
        squeeze, seed_fano=fano, probe_efficiency=efficiencies[0],
        conjugate_efficiency=efficiencies[1])["NF"])
    change = read(3.0) - read(1.0)
    assert oa.excess_in_difference(2.0, gains, efficiencies) == pytest.approx(change, rel=1e-10)
    if factor:
        assert 0.5 * change == pytest.approx(factor, abs=5e-5)


@pytest.mark.parametrize("gains", ((15.0, 14.0), (6.0, 5.0), (3.0, 1.9)))
def test_c21_seed_noise_through_the_solver_input(gains):
    """The RIN enters by the existing input and leaves what the closed form says."""
    omega, power = 2.0 * math.pi * NU, 8e-6
    raw = dict(G_s=np.array([gains[0]]), G_c=np.array([gains[1]]), omega_probe_rad_s=omega,
               input_seed_power_W=power)
    result = amplifier_noise(GUIDED, _noise(current_asd_a_per_rthz=1e-6))
    read = lambda extra: experimental_jasperse_readout(
        raw, dict(after_cell_eff_pct=100.0, qe_pct=85.0) | extra)
    quiet, loud = read({}), read(result.solver_parameters())
    fitted = np.abs(quiet["transfer"][0, :, 0]) ** 2
    excess = oa.excess_over_shot(result.seed_rin_per_hz, power, NU)
    assert float(loud["NF"][0] - quiet["NF"][0]) == pytest.approx(
        oa.excess_in_difference(excess, fitted, (0.85, 0.85)), rel=1e-9)


def test_c22_ase_needed_for_a_tenfold_difference():
    bound = oa.excess_over_shot(oa.beat_rin(BOUND, 1.0, SHARE).per_hz, 8e-6, NU)
    for gains, excess, times in (((15, 14), 307.0, 1540.0), ((10, 6), 10.6, 53.0),
                                 ((6, 5), 116.0, 585.0)):
        needed = 9.0 / oa.excess_in_difference(1.0, gains, (0.85, 0.85))
        assert needed == pytest.approx(excess, rel=0.005)
        assert needed / bound == pytest.approx(times, rel=0.01)


# ---------------------------------------------------------------- limits

def test_noise_needs_its_source_and_has_no_default():
    with pytest.raises(TypeError):
        AmplifierNoise()
    for wrong in (dict(source=""), dict(analysis_frequency_hz=0.0),
                  dict(current_asd_a_per_rthz=-1.0)):
        with pytest.raises(ValueError):
            _noise(**wrong)
    for wrong in ((-130.0, "fibre", "x"), (-130.0, "laser", ""), (math.nan, "laser", "x")):
        with pytest.raises(ValueError):
            MeasuredRin(*wrong)
    nothing = amplifier_noise(CHAIN, _noise())
    assert nothing.seed_rin_per_hz == nothing.pump_rin_per_hz == 0.0
    assert all(part.rin_per_hz is None for part in nothing.seed_parts)


def test_what_a_table_does_not_know_is_refused():
    curve = OutputTable((2.0, 3.0), (0.038,), ((1.0,), (2.0,)), "made up")
    chain = _chain(table=curve)
    current = amplifier_noise(chain, _noise(current_asd_a_per_rthz=1e-7))
    assert current.pump_rin_per_hz == pytest.approx((1e-7 / 1.5) ** 2, rel=1e-9)
    with pytest.raises(ValueError, match="follows the input"):
        amplifier_noise(chain, _noise(measured=[_rin("laser")]))
    dark = build_source_chain(replace(DEFAULT, ecdl_power_mw=0.0))
    with pytest.raises(ValueError, match="no light"):
        amplifier_noise(dark, _noise())


# ---------------------------------------------------------------- off by default

def test_nothing_on_the_default_path_knows_the_amplifier_noise(monkeypatch):
    def refuse(*_, **__):
        raise AssertionError("amplifier noise used on the default path")
    before = [bridge.run(replace(DEFAULT, ta_current_a=current), solve=False)
              for current in (1.5, 2.0, 2.5)]
    monkeypatch.setattr("sabes.noise.amplifier_noise", refuse)
    monkeypatch.setattr("sabes.noise.optical_amplifier.beat_rin", refuse)
    for result in before:
        again = bridge.run(result.settings, solve=False)
        assert again.params == result.params
        assert again.params.get("seed_classical_rin_scaled", 0.0) == 0.0


def test_export_holds_every_part():
    calibration, detection = default_calibration(), DetectionSettings()
    settings = replace(DEFAULT, ta_model="physical", ta_physical=PhysicalAmplifier(
        law=ONE_POLE, ase=AseInput(density=BOUND, plane="behind fibre")))
    result = bridge.run(settings, calibration, detection, solve=False)
    args = (result, detection, calibration, default_apparatus(), "example")
    assert "amplifier_noise" not in session_payload(*args)
    noise = amplifier_noise(result.chain, _noise(measured=[_rin("laser")]))
    record = session_payload(*args, amplifier_noise=noise)["amplifier_noise"]
    assert json.loads(json.dumps(record, allow_nan=False)) == record
    assert [part["name"] for part in record["seed_parts"]] == ["measured", *NAMES]
    assert record["seed_is_upper_bound"] is True
    planes = [row["plane"] for row in session_payload(*args)["amplifier"]["ase_by_plane"]]
    assert planes[0] == "amplifier" and planes[-1] == "cell"


# ---------------------------------------------------------------- pump estimate

PUMP = dict(pump_rin_per_hz=1e-13, seed_power_w=8e-6, frequency_hz=NU, gains=(15.0, 14.0))


def test_c24_pump_noise_cancels_for_equal_slopes_of_the_detected_light():
    added = lambda efficiencies, slopes: pump_noise_estimate(
        **PUMP, efficiencies=efficiencies, slopes=slopes).added
    lossy = (0.85, 0.85 * 0.95)
    # Equal eta G g: nothing is left.
    assert added(lossy, (3.0, 3.0 * 15.0 / (14.0 * 0.95))) == pytest.approx(0.0, abs=1e-20)
    # Equal G g, equal g, and equal g with the loss in the other arm.
    assert added(lossy, (3.0, 45.0 / 14.0)) == pytest.approx(0.24, abs=0.01)
    assert added(lossy, (3.0, 3.0)) == pytest.approx(1.25, abs=0.01)
    assert added(lossy[::-1], (3.0, 3.0)) == pytest.approx(0.03, abs=0.01)


def test_noise_from_before_the_splitter_adds_before_the_square():
    """Against the arms themselves, with one relative change on pump and seed."""
    gains, efficiencies, slopes = (15.0, 14.0), (0.85, 0.80), (3.0, 3.4)
    arms = lambda pump, seed: [eta * gain * (1.0 + seed) * (1.0 + pump) ** slope
                               for eta, gain, slope in zip(efficiencies, gains, slopes)]
    step = 1e-6
    difference = lambda pump, seed: (arms(pump, seed)[0] - arms(pump, seed)[1])
    change = (difference(step, step) - difference(-step, -step)) / (2.0 * step)
    excess = oa.excess_over_shot(1e-13, 8e-6, NU)
    given = dict(PUMP, pump_rin_per_hz=1e-13, seed_power_w=8e-6, frequency_hz=NU, gains=gains,
                 efficiencies=efficiencies, slopes=slopes)
    common = pump_noise_estimate(**given, on_seed=True)
    assert common.on_seed and common.slopes == slopes
    assert common.added == pytest.approx(excess * change ** 2 / sum(arms(0.0, 0.0)), rel=1e-6)
    seed = oa.excess_in_difference(excess, gains, efficiencies)
    assert common.added <= 2.0 * (pump_noise_estimate(**given).added + seed)
    # Slopes of -1 undo the change of the seed.
    assert pump_noise_estimate(**given | {"slopes": (-1.0, -1.0)}, on_seed=True).added == 0.0


def test_common_and_own_noise_of_the_seed():
    result = amplifier_noise(GUIDED, _noise(measured=[_rin("after TA", -140.0)]), drive=DRIVE)
    assert result.common_rin_per_hz == pytest.approx(1e-14, rel=1e-12)
    assert result.common_rin_per_hz + result.seed_only_rin_per_hz == pytest.approx(
        result.seed_rin_per_hz, rel=1e-12)
    own = {part.name for part in result.seed_parts if part.arises == "seed line behind EOM"}
    assert own == {"ASE of the other lines", "modulator drive"}
    later = amplifier_noise(GUIDED, _noise(measured=[_rin("seed line behind EOM")]))
    assert later.common_rin_per_hz is None and later.seed_only_rin_per_hz is None


def test_a_photodiode_behind_the_modulator_sees_no_noise_of_the_lines():
    """All light in front of the etalons keeps its power, only the lines change."""
    lines = GUIDED.modulator.lines
    assert math.fsum(lines.power_slopes.values()) == pytest.approx(0.0, abs=1e-12)
    assert abs(lines.log_sensitivity(-1)) > 1e-3


def test_pump_slopes_from_two_solves():
    calls = []

    def gains_at(power):
        calls.append(power)
        return 15.0 * (power / 0.6) ** 3.0, 14.0 * (power / 0.6) ** 3.2

    assert pump_gain_slopes(gains_at, 0.6) == (pytest.approx(3.0), pytest.approx(3.2))
    assert calls == [pytest.approx(0.588), pytest.approx(0.612)]
    with pytest.raises(ValueError, match="above zero"):
        pump_gain_slopes(lambda power: (1.0, 0.0), 0.6)
    with pytest.raises(ValueError, match="fraction"):
        pump_gain_slopes(gains_at, 0.6, step=0.0)


def test_the_pump_estimate_never_reaches_a_squeezing_result():
    detection = DetectionSettings()
    for current in (1.5, 2.0, 2.5):
        settings = replace(DEFAULT, ta_current_a=current)
        before = bridge.run(settings, None, detection, solve=False)
        pump_noise_estimate(**PUMP, efficiencies=(0.85, 0.8), slopes=(3.0, 3.0))
        amplifier_noise(before.chain, _noise(measured=[_rin("after TA")]))
        after = bridge.run(settings, None, detection, solve=False)
        assert after.params == before.params


# ---------------------------------------------------------------- one eye against two

EYE = OneEyeTest(power_w=200e-6, quantum_efficiency=0.85, wavelength_m=constants.C_LIGHT / NU,
                 transimpedance_v_per_a=1e5, rbw_hz=3e4)


def test_c25_shot_noise_is_the_same_on_one_eye_and_on_two():
    shot = 2.0 * constants.ELEMENTARY_CHARGE * EYE.current_a * 1e10 / 50.0 * 3e4
    expected = 10.0 * math.log10(shot / 1e-3)
    assert EYE.one_photodiode_dbm() == pytest.approx(expected, abs=1e-12)
    for error in (0.0, 0.02, -0.3):
        assert replace(EYE, split_error=error).split_dbm() == pytest.approx(expected, abs=1e-12)


def test_c25_an_even_split_hides_power_noise_and_one_eye_shows_it():
    for rin in (1e-16, 1e-13, 1e-10):
        assert EYE.split_dbm(rin) == pytest.approx(EYE.split_dbm(), abs=1e-9)
    raised = EYE.one_photodiode_dbm(1e-13) - EYE.one_photodiode_dbm()
    assert raised == pytest.approx(15.4, abs=0.1)
    excess = oa.excess_over_shot(1e-13, 200e-6, NU, 0.85)
    assert raised == pytest.approx(10.0 * math.log10(1.0 + excess), abs=1e-9)
    shot_rin = photodetection.optical_shot_rin(200e-6 * 0.85, 2 * math.pi * NU)
    assert 10.0 * math.log10(shot_rin) == pytest.approx(-145.3, abs=0.05)


@pytest.mark.parametrize("changes", ({}, dict(split_error=0.05, electronic_psd_a2_per_hz=1e-23,
                                              analyser_w_per_hz=1e-17)))
def test_c25_levels_give_the_noise_back(changes):
    eye = replace(EYE, **changes)
    for rin in (1e-14, 1e-13, 1e-11):
        found = eye.rin_from_levels(eye.one_photodiode_dbm(rin), eye.split_dbm(rin), 0.1)
        assert found.verdict == "resolved"
        assert found.rin_per_hz == pytest.approx(rin, rel=1e-10)


def test_c25_equal_readings_give_a_limit_and_no_value():
    found = EYE.rin_from_levels(-70.0, -70.05, 0.3)
    assert found.verdict == "not resolved" and found.rin_per_hz is None
    # A noise at the limit moves the reading by just the reading error.
    quiet = EYE.split_dbm()
    limit = EYE.rin_from_levels(quiet, quiet, 0.3).limit_per_hz
    assert EYE.one_photodiode_dbm(limit) - quiet == pytest.approx(0.3, abs=1e-9)


def test_impossible_bench_tests_are_refused():
    for wrong in (dict(power_w=0.0), dict(quantum_efficiency=1.2), dict(split_error=1.0),
                  dict(electronic_psd_a2_per_hz=-1.0), dict(rbw_hz=0.0)):
        with pytest.raises(ValueError):
            replace(EYE, **wrong)
    with pytest.raises(ValueError, match="reading error"):
        EYE.rin_from_levels(-70.0, -71.0, 0.0)


def test_a_sum_with_a_lower_estimate_is_no_upper_bound():
    for coupling, bound in ((0.5, True), (None, False)):
        chain = _chain(ase=AseInput(noise_figure_db=6.0, input_coupling=coupling,
                                    width_hz=4e12))
        found = amplifier_noise(chain, _noise())
        beat = next(p for p in found.seed_parts if p.name == "ASE beat")
        assert (beat.is_bound, beat.from_lower_estimate) == (bound, not bound)
        assert found.seed_is_bound is bound
        # Behind the etalons the comb mean is an upper bound, here of a lower estimate.
        assert ase_budget(chain)[-1].is_bound is bound
