"""The physical modulator route of SABES against its default route.

    python -m pytest -q tests/test_sabes_eom.py

The default route itself is frozen in tests/test_sabes_optics.py. Drives, losses and
half-wave voltages used here are examples, not the installed modulator. Constraint
numbers are those of docs/sabes_eom/design.md, section 4.
"""
import json
import math
from dataclasses import replace

import pytest

from gabes import electro_optic as eo
from sabes import bridge
from sabes.beamline import SetupSettings, build_source_chain
from sabes.beamstate import linear_jones, monochromatic
from sabes.calibration import default_calibration
from sabes.devices import EtalonFilter
from sabes.eom_stage import (DriveCalibrationMissing, PhysicalModulator, drive_view,
                             eom_record)
from sabes.etalon_stage import PhysicalEtalons, ReferencePeak, StageSetting
from sabes.session_export import json_value

DEFAULT = SetupSettings()
CALIBRATION = default_calibration()
CHAIN = build_source_chain()
BETA = 1.7934827181550856
F_EOM = DEFAULT.eom_frequency_hz


def _chain(settings=DEFAULT, **inputs):
    return build_source_chain(replace(
        settings, eom_model="physical", eom_physical=PhysicalModulator(**inputs)))


def _fractions(chain):
    total = chain.eom_output.total_power_w
    return {round(line.offset_hz / F_EOM): line.power_w / total
            for line in chain.eom_output.lines}


# ---------------------------------------------------------------- route

def test_c24_default_route_is_effective_and_exact():
    assert CHAIN.eom_model == "effective"
    assert CHAIN.modulator.modulation_index == BETA
    assert CHAIN.carrier_ratio == 0.0005986926253098959
    assert CHAIN.seed_purity == 0.9974382099643385
    unused = build_source_chain(replace(DEFAULT, eom_physical=PhysicalModulator(index=1.0)))
    assert unused.seed == CHAIN.seed and unused.warnings == CHAIN.warnings


@pytest.mark.parametrize("beta", (0.5, BETA, 2.3))
def test_physical_route_with_one_tone_equals_the_effective_one(beta):
    rf_dbm = 18.0 + 20.0 * math.log10(beta / BETA)
    effective = build_source_chain(replace(DEFAULT, eom_rf_dbm=rf_dbm))
    physical = _chain(index=beta)
    assert len(physical.seed.lines) == len(effective.seed.lines)
    for ours, theirs in zip(physical.seed.lines, effective.seed.lines):
        assert (ours.offset_hz, ours.label) == (theirs.offset_hz, theirs.label)
        assert ours.power_w == pytest.approx(theirs.power_w, rel=1e-12, abs=1e-24)
    assert physical.carrier_ratio == pytest.approx(effective.carrier_ratio, rel=1e-12)
    assert physical.seed_purity == pytest.approx(effective.seed_purity, rel=1e-12)
    assert physical.warnings == effective.warnings


def test_default_route_builds_no_physical_object(monkeypatch):
    def refuse(*_, **__):
        raise AssertionError("physical modulator used on the default route")
    monkeypatch.setattr(PhysicalModulator, "build", refuse)
    build_source_chain(replace(DEFAULT, eom_physical=PhysicalModulator(index=1.0)))


def test_the_physical_route_needs_its_inputs():
    with pytest.raises(ValueError, match="eom_physical"):
        SetupSettings(eom_model="physical")
    with pytest.raises(ValueError, match="unknown EOM model"):
        SetupSettings(eom_model="ideal")


# ---------------------------------------------------------------- drive

def test_a_reading_without_a_calibration_gives_no_lines():
    inputs = PhysicalModulator(reading_dbm=18.0)
    assert inputs.drive_origin == "uncalibrated"
    with pytest.raises(DriveCalibrationMissing, match="carrier null"):
        inputs.modulation_index
    with pytest.raises(DriveCalibrationMissing, match="first-order maximum"):
        build_source_chain(replace(DEFAULT, eom_model="physical", eom_physical=inputs))


def test_every_kind_of_calibration_gives_the_same_lines():
    """One made-up device: V_pi 3.6 V at the connector behind 2 dB of loss."""
    port = eo.scale_from_port(3.6, 2.0, F_EOM, 0.3)
    top = port.reading_dbm(eo.FIRST_ORDER_MAXIMUM)
    ratio = eo.phase_lines(port.index(10.0)).powers
    scales = (port, eo.scale_from_marker("first_order_maximum", top, F_EOM, 0.8),
              eo.scale_from_marker("carrier_null", top + eo.MARKER_SPACING_DB, F_EOM, 0.2),
              eo.scale_from_ratio(ratio[0] / ratio[1], 10.0, F_EOM, side="below",
                                  relative_sigma=0.02))
    chains = [_chain(reading_dbm=12.0, scale=scale) for scale in scales]
    for chain, origin in zip(chains, ("port", "marker", "marker", "ratio")):
        assert chain.carrier_ratio == pytest.approx(chains[0].carrier_ratio, rel=1e-10)
        assert not chain.warnings
        assert drive_view(chain)["origin"] == origin
        assert f"drive {origin}" in chain.seed_spectrum_provenance


@pytest.mark.parametrize("error, warns", ((0.009, False), (0.011, True), (-0.02, True)))
def test_a_scale_from_another_frequency_warns(error, warns):
    scale = eo.scale_from_port(3.6, 2.0, F_EOM * (1.0 + error), 0.3)
    warnings = _chain(reading_dbm=12.0, scale=scale).warnings
    assert any("calibrated at" in text for text in warnings) == warns


def test_a_line_ratio_sets_the_drive():
    inputs = PhysicalModulator.from_carrier_ratio(5.0, side="below")
    chain = build_source_chain(replace(DEFAULT, eom_model="physical", eom_physical=inputs))
    lines = _fractions(chain)
    assert lines[0] / lines[-1] == pytest.approx(5.0, rel=1e-10)
    assert drive_view(chain)["origin"] == "line ratio" and not chain.warnings
    above = PhysicalModulator.from_carrier_ratio(5.0, side="above")
    chain = build_source_chain(replace(DEFAULT, eom_model="physical", eom_physical=above))
    assert "the EOM drive is above the carrier null" in chain.warnings


def test_distances_to_the_markers():
    view = drive_view(CHAIN)
    assert view["origin"] == "nominal" and view["modulation_index"] == BETA
    assert view["to_first_order_maximum_db"] == pytest.approx(0.228, abs=1e-3)
    assert view["to_carrier_null_db"] == pytest.approx(2.548, abs=1e-3)
    single = _chain(index=1.0, device="single arm", phase_difference_rad=1.0)
    assert drive_view(single)["to_carrier_null_db"] is None


# ---------------------------------------------------------------- real devices

def test_a_harmonic_makes_the_two_sides_differ():
    clean, dirty = _chain(index=BETA), _chain(index=BETA, harmonic_dbc=-25.0)
    assert _fractions(clean)[1] == pytest.approx(_fractions(clean)[-1], rel=1e-12)
    lines = _fractions(dirty)
    assert abs(lines[1] / lines[-1] - 1.0) > 0.05
    assert dirty.eom_output.total_power_w == pytest.approx(
        clean.eom_output.total_power_w, rel=1e-11)


def test_a_two_arm_modulator_keeps_its_bias_and_extinction():
    chain = _chain(index=eo.FIRST_ORDER_MAXIMUM, device="opposite arms",
                   phase_difference_rad=math.pi, extinction_db=20.0)
    lines = _fractions(chain)
    assert lines[0] / lines[-1] == pytest.approx(0.00295, abs=1e-5)
    # Off its transmission maximum it also passes less light than a phase modulator.
    assert chain.eom_output.total_power_w < 0.8 * CHAIN.eom_output.total_power_w


def test_the_other_polarisation_is_its_own_row():
    # The default setting leaves 11.2 % of the input off the modulator axis.
    lost = _chain(index=BETA)
    kept = _chain(index=BETA, other_polarisation_ratio=0.35)
    assert lost.eom_other_polarisation == () and kept.seed == lost.seed
    other = {round(line.offset_hz / F_EOM): line.power_w
             for line in kept.eom_other_polarisation}
    expected = eo.phase_lines(0.35 * BETA).powers
    assert other[-1] / other[0] == pytest.approx(expected[1] / expected[0], rel=1e-12)
    arrived = kept.stage_power("seed", "into fiber EOM")
    through = 10 ** (-CALIBRATION.value("eom_insertion_loss_db") / 10)
    assert (kept.eom_output.total_power_w + sum(other.values())
            == pytest.approx(arrived * through, rel=1e-11))
    assert any("off its axis" in text for text in kept.warnings) and not lost.warnings
    # The seed polariser sits at 19.16 degrees; its half-wave plate can undo that.
    straight = replace(DEFAULT, hwp_eom_deg=DEFAULT.seed_polarizer_deg / 2.0)
    aligned = _chain(straight, index=BETA, other_polarisation_ratio=0.35)
    assert not aligned.warnings
    assert sum(line.power_w for line in aligned.eom_other_polarisation) < 1e-6


def test_limits_warn_with_their_source():
    warnings = _chain(index=1.0, max_input_w=1e-3, rf_port_dbm=30.0, rf_limit_dbm=27.0,
                      limits_source="example rating").warnings
    assert sum("(example rating)" in text for text in warnings) == 2
    assert not _chain(index=1.0, rf_port_dbm=20.0, rf_limit_dbm=27.0).warnings


@pytest.mark.parametrize("inputs", (
    dict(), dict(index=1.0, reading_dbm=10.0), dict(index=-0.1), dict(index=math.nan),
    dict(index=1.0, device="IQ"), dict(index=1.0, index_origin="measured"),
    dict(index=1.0, phase_difference_rad=0.1), dict(index=1.0, extinction_db=20.0),
    dict(index=1.0, insertion_loss_db=-1.0),
    dict(index=1.0, device="single arm", phase_difference_rad=1.0, extinction_db=math.inf),
    dict(index=1.0, device="opposite arms"),
    dict(index=1.0, device="single arm", phase_difference_rad=1.0, harmonic_dbc=-30.0),
    dict(index=1.0, device="single arm", phase_difference_rad=1.0,
         index_origin="line ratio"),
    dict(index=1.0, device="opposite arms", phase_difference_rad=1.0,
         other_polarisation_ratio=0.35)))
def test_impossible_or_unknown_inputs_are_refused(inputs):
    with pytest.raises(ValueError):
        PhysicalModulator(**inputs)


# ---------------------------------------------------------------- through the etalons

def _aligned_etalons():
    seen = ReferencePeak.at_seed(DEFAULT, temperature_c=40.0)
    stage = replace(CHAIN.etalon_filters[0], leak=0.0)
    return dict(etalon_model="physical", etalon_physical=PhysicalEtalons.matching(
        stage, "fused silica", CHAIN.carrier_frequency.absolute_hz,
        stages=(StageSetting(reference=seen),) * 3))


@pytest.mark.parametrize("etalons", ({}, _aligned_etalons()), ids=("filter", "physical"))
@pytest.mark.parametrize("beta", (0.7, BETA, 2.2))
def test_c20_stages_on_the_seed_keep_the_second_order_over_the_carrier(etalons, beta):
    chain = _chain(replace(DEFAULT, **etalons), index=beta)
    before = _fractions(chain)
    cell = {round(line.offset_hz / F_EOM): line.power_w for line in chain.seed.lines}
    assert cell[-2] / cell[0] == pytest.approx(before[-2] / before[0], rel=1e-9)


def test_c22_seed_power_fixes_only_loss_times_the_first_order():
    first = {beta: eo.phase_lines(beta).powers[1] for beta in (1.79, 0.817)}
    losses = {beta: 10 * math.log10(first[beta] / 0.10) for beta in first}
    assert losses[1.79] == pytest.approx(5.29, abs=0.01)
    assert losses[0.817] == pytest.approx(1.49, abs=0.01)
    seeds = [_chain(index=beta, insertion_loss_db=losses[beta]).seed_power_w
             for beta in first]
    assert seeds[0] == pytest.approx(seeds[1], rel=1e-12)


def test_c28_plus_one_line_behind_one_stage_does_not_ask_for_the_drive():
    fitted = CHAIN.etalon_filters[0]
    for beta in (0.6, BETA):
        beam = _chain(index=beta).eom_output
        for stage, expected in ((replace(fitted, leak=0.0), 0.0094), (fitted, 0.104)):
            assert isinstance(stage, EtalonFilter)
            out = stage.apply(beam)
            assert out.power_at(F_EOM) / out.power_at(-F_EOM) == pytest.approx(
                expected, rel=0.01)
    # With the fitted floor no detuning brings it below that.
    beam = CHAIN.eom_output
    ratios = []
    for step in range(-60, 61):
        out = replace(fitted, center_offset_hz=-F_EOM + step * 0.05e9).apply(beam)
        ratios.append(out.power_at(F_EOM) / out.power_at(-F_EOM))
    assert min(ratios) > 0.098


# ---------------------------------------------------------------- record

def test_session_export_records_the_modulator():
    record = json_value(eom_record(CHAIN))
    assert record["model"] == "effective" and record["origin"] == "nominal"
    assert record["modulation_index"] == BETA and "inputs" not in record
    assert sum(row["power_w"] for row in record["lines"]) == pytest.approx(
        CHAIN.eom_output.total_power_w, rel=1e-12)

    # The light that is lost off the modulator axis is visible in either route.
    assert record["aligned_fraction"] == pytest.approx(0.888, abs=1e-3)
    assert record["off_axis_power_w"] == pytest.approx(0.112 * record["input_power_w"], rel=0.01)

    scale = eo.scale_from_marker("first_order_maximum", 12.0, F_EOM, 0.8, chain="bench")
    record = json_value(eom_record(_chain(reading_dbm=12.0, scale=scale)))
    json.dumps(record, allow_nan=False)
    assert record["origin"] == "marker" and record["insertion_loss_origin"] == "calibrated"
    assert record["inputs"]["scale"]["chain"] == "bench"
    assert record["inputs"]["scale"]["sigma_db"] == 0.8
    sensitivity = {row["order"]: row["log_sensitivity"] for row in record["lines"]}
    assert sensitivity[0] == pytest.approx(-6.780, abs=1e-3)
    assert sensitivity[-1] == pytest.approx(0.0, abs=1e-9)


def test_the_record_tells_ideal_arms_from_a_stated_extinction():
    arms = dict(index=1.0, device="opposite arms", phase_difference_rad=2.0)
    for extra, expected in (({}, "equal arms assumed"), (dict(extinction_db=25.0), "stated")):
        record = json_value(eom_record(_chain(**arms, **extra)))
        assert record["extinction"] == expected
        assert record["inputs"]["extinction_db"] == extra.get("extinction_db")


def test_the_solver_sees_the_physical_route_through_the_chain():
    settings = replace(DEFAULT, eom_model="physical",
                       eom_physical=PhysicalModulator(index=0.9))
    result = bridge.run(settings, solve=False)
    assert result.params["eom_residual_carrier_to_wanted_ratio"] == pytest.approx(
        result.chain.carrier_ratio, rel=0.03)  # the solver takes rounded powers
    assert "drive assumed" in result.params["eom_seed_spectrum_provenance"]


def test_an_input_off_the_axis_loses_what_the_guide_rejects():
    stage = PhysicalModulator(index=1.0, insertion_loss_db=0.0).build(F_EOM, CALIBRATION)
    beam = replace(monochromatic(1e-3, 795e-9, 5e-4), jones=linear_jones(30.0))
    output, other = stage.apply(beam)
    assert output.total_power_w == pytest.approx(0.75e-3, rel=1e-11) and other == ()
