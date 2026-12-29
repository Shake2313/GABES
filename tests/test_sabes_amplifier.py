"""The physical amplifier route of SABES.

    python -m pytest -q tests/test_sabes_amplifier.py

The default route itself is frozen in tests/test_sabes_optics.py. Laws, tables and ASE
used here are examples, not the installed amplifier. Constraint numbers are those of
docs/sabes_ta/design.md, section 4.
"""
import json
import math
from dataclasses import replace

import pytest

from gabes import optical_amplifier as oa
from sabes import bridge
from sabes.amplifier_stage import (AseInput, OutputTable, PhysicalAmplifier, TableLeft,
                                   amplifier_record, amplifier_view, ase_state)
from sabes.beamline import SetupSettings, build_source_chain
from sabes.session_export import json_value

DEFAULT = SetupSettings()
CHAIN = build_source_chain()
ONE_POLE = oa.OnePoleLaw(0.5, 1.05, 0.020)
DISTRIBUTED = oa.DistributedLaw(0.5, 1.05, 0.35)
SHARE = AseInput(share=0.03)
DARK = replace(DEFAULT, hwp_ta_deg=45.0, ecdl_power_mw=0.0)


def _settings(settings=DEFAULT, **inputs):
    if "table" not in inputs:
        inputs.setdefault("law", ONE_POLE)
    return replace(settings, ta_model="physical", ta_physical=PhysicalAmplifier(**inputs))


def _chain(settings=DEFAULT, **inputs):
    return build_source_chain(_settings(settings, **inputs))


# ---------------------------------------------------------------- route

def test_c27_default_route_is_effective_and_exact():
    assert CHAIN.ta_model == "effective" and CHAIN.warnings == ()
    assert CHAIN.stage_power("common", "tapered amplifier") == 1.3345862068965517
    assert CHAIN.carrier_ratio == 0.0005986926253098959
    assert CHAIN.seed_purity == 0.9974382099643385
    unused = build_source_chain(replace(DEFAULT, ta_physical=PhysicalAmplifier(law=DISTRIBUTED)))
    assert (unused.seed, unused.pump, unused.stages) == (CHAIN.seed, CHAIN.pump, CHAIN.stages)


def test_default_route_builds_no_physical_object(monkeypatch):
    def refuse(*_, **__):
        raise AssertionError("physical amplifier used on the default route")
    monkeypatch.setattr(PhysicalAmplifier, "build", refuse)
    build_source_chain(replace(DEFAULT, ta_physical=PhysicalAmplifier(law=ONE_POLE)))


@pytest.mark.parametrize("current_a", (0.4, 1.3, 2.5))
@pytest.mark.parametrize("hwp_ta_deg", (0.0, 17.0))
def test_physical_route_with_the_same_numbers_equals_the_effective_one(current_a, hwp_ta_deg):
    settings = replace(DEFAULT, ta_current_a=current_a, hwp_ta_deg=hwp_ta_deg)
    effective, physical = build_source_chain(settings), _chain(settings, ase=SHARE)
    for ours, theirs in zip(physical.stages, effective.stages):
        assert (ours.path, ours.name) == (theirs.path, theirs.name)
        assert ours.power_w == pytest.approx(theirs.power_w, rel=1e-12, abs=1e-24)
        assert ours.beam.mode == theirs.beam.mode and ours.beam.jones == theirs.beam.jones
    assert physical.amplifier_input_w == effective.amplifier_input_w
    assert physical.warnings == effective.warnings


def test_the_physical_route_needs_its_inputs():
    with pytest.raises(ValueError, match="ta_physical"):
        SetupSettings(ta_model="physical")
    with pytest.raises(ValueError, match="unknown amplifier model"):
        SetupSettings(ta_model="ideal")
    for inputs in ({}, dict(law=ONE_POLE, table=OutputTable((1, 2), (0.01,), ((0,), (1,)), "x"))):
        with pytest.raises(ValueError, match="state the output once"):
            PhysicalAmplifier(**inputs)


def test_without_an_ase_statement_the_line_is_all_light():
    chain = _chain(law=DISTRIBUTED)
    assert chain.stage_power("common", "tapered amplifier") == pytest.approx(
        DISTRIBUTED.output_w(2.5, chain.amplifier_input_w), rel=1e-14)
    assert ase_state(chain).share is None


# ---------------------------------------------------------------- table

TABLE = OutputTable((1.0, 2.0, 3.0), (0.01, 0.02, 0.05), (
    (0.10, 0.15, 0.20), (0.30, 0.45, 0.60), (0.50, 0.75, 1.00)), "made up")


def test_table_interpolates_inside_and_refuses_outside():
    for a, current in enumerate(TABLE.currents_a):
        for b, power in enumerate(TABLE.inputs_w):
            assert TABLE.output_w(current, power) == pytest.approx(TABLE.outputs_w[a][b])
    assert TABLE.output_w(1.5, 0.015) == pytest.approx(0.25)
    for current, power, text in ((0.9, 0.02, "0.9 A .* 1 to 3 A"), (3.1, 0.02, "current"),
                                 (2.0, 0.009, "0.009 W .* 0.01 to 0.05 W"), (2.0, 0.06, "input")):
        with pytest.raises(TableLeft, match=text):
            TABLE.output_w(current, power)
    chain = _chain(table=TABLE, ase=SHARE)
    assert chain.stage_power("common", "tapered amplifier") == pytest.approx(
        0.97 * TABLE.output_w(2.5, chain.amplifier_input_w), rel=1e-12)
    with pytest.raises(TableLeft):
        _chain(replace(DEFAULT, ta_current_a=3.2), table=TABLE)


def test_table_sensitivities_are_its_own_slopes():
    step = 1e-6
    for current, power in ((1.4, 0.013), (2.7, 0.04), (3.0, 0.05), (1.0, 0.01)):
        back = -1 if current == 3.0 else 1
        by_input = (math.log(TABLE.output_w(current, power * (1 + back * step)))
                    - math.log(TABLE.output_w(current, power))) / (back * step)
        by_current = (math.log(TABLE.output_w(current + back * step, power))
                      - math.log(TABLE.output_w(current, power))) / (back * step)
        assert TABLE.input_sensitivity(current, power) == pytest.approx(by_input, rel=1e-4)
        assert TABLE.current_sensitivity(current, power) == pytest.approx(by_current, rel=1e-4)


def test_table_of_one_input_power_holds_for_that_power_only():
    curve = OutputTable((1.0, 2.0), (0.02,), ((0.1,), (0.5,)), "made up")
    assert curve.output_w(1.5, 0.02) == curve.output_w(1.5, 0.0201) == pytest.approx(0.3)
    assert curve.input_sensitivity(1.5, 0.02) is None
    assert curve.current_sensitivity(1.5, 0.02) == pytest.approx(4.0 / 3.0)
    with pytest.raises(TableLeft):
        curve.output_w(1.5, 0.021)


@pytest.mark.parametrize("arguments, text", (
    (((2, 1), (0.01,), ((1,), (2,)), "x"), "rise"), (((1,), (0.01,), ((1,),), "x"), "two currents"),
    (((1, 2), (0.0, 0.1), ((0, 1), (0, 1)), "x"), "above zero"),
    (((1, 2), (0.01,), ((1,),), "x"), "one output for every"),
    (((1, 2), (0.01,), ((1,), (math.nan,)), "x"), "finite"),
    (((1, 2), (0.01,), ((1,), (2,)), ""), "source")))
def test_table_refuses_incomplete_data(arguments, text):
    with pytest.raises(ValueError, match=text):
        OutputTable(*arguments)


# ---------------------------------------------------------------- ASE statements

def test_one_statement_about_the_ase():
    density = oa.Density(1e-15, "measured")
    for inputs, text in (
            ({}, "once"), (dict(share=0.03, noise_figure_db=6.0), "once"),
            (dict(share=0.03, plane="cell"), "plane"), (dict(share=1.0), "between 0 and 1"),
            (dict(share=0.03, input_coupling=0.5), "belong to a noise figure"),
            (dict(density=density, guided_fraction=0.5), "guided fraction divides"),
            (dict(share=0.03, guided_fraction=1.5), "between 0 and 1"),
            (dict(noise_figure_db=2.0), "at least 3 dB"),
            (dict(share=0.03, width_hz=0.0), "width")):
        with pytest.raises(ValueError, match=text):
            AseInput(**inputs)


def test_origin_and_bound_follow_the_statement():
    quantum = ase_state(_chain(ase=AseInput(noise_figure_db=6.0)))
    assert quantum.density.per_hz == pytest.approx(1.31e-17, rel=0.01)
    assert "coupling assumed" in quantum.density.origin and not quantum.density.is_bound
    assert quantum.guided is None and quantum.share is None
    carried = AseInput(noise_figure_db=6.0, input_coupling=0.5,
                       laser_density=oa.Density(2e-17, "laser"))
    assert ase_state(_chain(ase=carried)).density.per_hz == pytest.approx(
        2.0 * quantum.density.per_hz + 2e-17, rel=1e-12)

    measured = oa.Density(3.2e-15, "published")
    before = ase_state(_chain(ase=AseInput(density=measured)))
    behind = ase_state(_chain(ase=AseInput(density=measured, plane="behind fibre",
                                           width_hz=4e12)))
    assert before.density.is_bound and not behind.density.is_bound
    assert before.guided is None and behind.guided == pytest.approx(3.2e-15 * 4e12)

    assert ase_state(_chain(ase=SHARE)).density is None
    pedestal = ase_state(_chain(ase=AseInput(share=0.03, width_hz=4.7e12))).density
    assert pedestal.is_bound and pedestal.origin.startswith("estimate")


def test_c10_density_times_width_is_the_ratio():
    state = ase_state(_chain(ase=AseInput(share=0.03, guided_fraction=0.2, width_hz=4.7e12)))
    assert state.density.per_hz * 4.7e12 == pytest.approx(state.guided, rel=1e-12)
    assert not state.density.is_bound and not state.guided_is_bound


# ---------------------------------------------------------------- warnings

def test_no_light_at_the_input_is_never_reported_as_zero_light():
    dark = build_source_chain(DARK)
    assert any("no light enters the amplifier" in text and "unknown" in text
               for text in dark.warnings)
    assert amplifier_record(dark)["all_light_w"] is None
    unknown, known = _chain(DARK), _chain(DARK, unseeded_output_w=0.019)
    assert unknown.amplifier.gain_output_w(0.0) is None
    assert amplifier_record(unknown)["all_light_w"] is None
    assert amplifier_record(known)["all_light_w"] == 0.019
    assert any("19 mW" in text for text in known.warnings)
    for chain in (dark, unknown, known):
        # There is no line, and the light that is there does not become one.
        assert chain.stage_power("common", "tapered amplifier") == 0.0
        assert ase_state(chain).density is None


def test_strong_input_warns_on_both_routes():
    strong = replace(DEFAULT, ecdl_power_mw=60.0)
    for chain in (build_source_chain(strong), _chain(strong)):
        assert any("above 50 mW (published chips)" in text for text in chain.warnings)
    assert not _chain(strong, max_input_w=0.1).warnings


def test_c02_slope_above_one_photon_per_electron_warns():
    # More light than the default also overloads the modulator, which has its own warning.
    assert not any("amplifier" in text
                   for text in _chain(law=oa.OnePoleLaw(0.5, 1.55, 0.02)).warnings)
    assert any("one photon per electron" in text
               for text in _chain(law=oa.OnePoleLaw(0.5, 1.57, 0.02)).warnings)


def test_c12_more_ase_with_seed_than_without_warns():
    seeded = 0.03 * ONE_POLE.output_w(2.5, CHAIN.amplifier_input_w)
    assert not _chain(ase=SHARE, unseeded_output_w=1.01 * seeded).warnings
    assert any("can only lower it" in text
               for text in _chain(ase=SHARE, unseeded_output_w=0.99 * seeded).warnings)


# ---------------------------------------------------------------- view and record

def test_view_of_the_default():
    view = amplifier_view(CHAIN)
    assert view["origin"] == "nominal one-pole law"
    assert view["small_signal_gain_db"] == pytest.approx(20.2, abs=0.02)
    assert view["input_sensitivity"] == pytest.approx(0.345, abs=5e-4)
    assert view["current_sensitivity_per_a"] == pytest.approx(0.5)
    assert amplifier_view(_chain(law=DISTRIBUTED))["origin"] == "distributed law"
    table = amplifier_view(_chain(table=TABLE))
    assert table["origin"] == "measured table" and table["small_signal_gain_db"] is None


def test_record_is_plain_json():
    for chain in (CHAIN, _chain(table=TABLE, ase=AseInput(noise_figure_db=6.0)),
                  _chain(law=DISTRIBUTED, ase=SHARE), _chain(DARK), build_source_chain(DARK)):
        record = json_value(amplifier_record(chain))
        assert json.loads(json.dumps(record, allow_nan=False)) == record
        assert ("inputs" in record) == (chain.ta_model == "physical")
    record = json_value(amplifier_record(CHAIN))
    assert record["ase"]["share"] == pytest.approx(0.03) and record["model"] == "effective"
    assert record["ase"]["guided_is_upper_bound"] is True


def test_a_solve_sees_the_physical_route_only_through_the_powers():
    params = lambda settings: bridge.run(settings, solve=False).params
    ours, base = params(_settings(ase=SHARE)), params(DEFAULT)
    assert set(ours) == set(base)
    for name, value in base.items():
        assert ours[name] == (pytest.approx(value, rel=1e-11) if isinstance(value, float)
                              else value), name
