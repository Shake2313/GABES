"""The physical etalon route of SABES against its default route (ET07).

    python -m pytest -q tests/test_sabes_etalon.py

The default route itself is frozen in tests/test_sabes_optics.py. Numbers used for
mirrors, material and temperature here are examples, not the installed etalons.
"""
import math
from dataclasses import replace

import numpy as np
import pytest

from gabes import etalon
from gabes.constants import C_LIGHT
from sabes import etalon_stage
from sabes.beamline import SetupSettings, build_source_chain
from sabes.calibration import default_calibration
from sabes.etalon_stage import PhysicalEtalons, ReferencePeak, StageSetting
from sabes.session_export import json_value

DEFAULT = SetupSettings()
CHAIN = build_source_chain()
CARRIER_HZ = CHAIN.carrier_frequency.absolute_hz
FILTER = replace(CHAIN.etalon_filters[0], leak=0.0)
SEEN = ReferencePeak.at_seed(DEFAULT, temperature_c=40.0)


def _inputs(*stages, glass="fused silica", **changes):
    stages = stages or (StageSetting(reference=SEEN),) * 3
    return replace(PhysicalEtalons.matching(FILTER, glass, CARRIER_HZ, stages=stages),
                   **changes)


def _physical(*stages, settings=DEFAULT, **changes):
    return build_source_chain(replace(
        settings, etalon_model="physical", etalon_physical=_inputs(*stages, **changes)))


def test_default_route_is_effective_and_isolated():
    assert (CHAIN.etalon_model, CHAIN.etalon_cascade) == ("effective", "isolated")
    unused = build_source_chain(replace(DEFAULT, etalon_physical=_inputs()))
    assert unused.etalon_mode_transfers == CHAIN.etalon_mode_transfers
    assert unused.warnings == CHAIN.warnings
    # The fitted floor does not say where the light goes.
    assert CHAIN.etalon_mode_transfers[0].stage_power_reflections == ()


def test_matching_physical_stage_equals_the_filter_without_floor():
    stage = _physical().etalon_filters[0]
    offsets = np.linspace(-8.5e9, 8.5e9, 801) + CHAIN.seed_offset_hz
    ours = np.array([stage.transmission(offset) for offset in offsets])
    theirs = np.array([FILTER.transmission(offset) for offset in offsets])
    assert np.max(np.abs(ours - theirs)) < 1e-3 * FILTER.peak_transmission
    assert stage.peak_transmission == pytest.approx(0.80, rel=1e-12)
    assert stage.fwhm_hz == pytest.approx(0.95e9, rel=1e-9)
    assert stage.log_slope(CHAIN.seed_offset_hz - 0.3e9) == pytest.approx(
        FILTER.log_slope(CHAIN.seed_offset_hz - 0.3e9), rel=1e-6)


def test_physical_chain_equals_the_default_chain_without_floor():
    ideal = build_source_chain(calibration=default_calibration().with_value(
        "etalon_leak", 0.0))
    physical = _physical()
    assert physical.carrier_ratio == pytest.approx(ideal.carrier_ratio, rel=1e-3)
    assert physical.seed_power_w == pytest.approx(ideal.seed_power_w, rel=1e-9)
    assert physical.warnings == ()


@pytest.mark.parametrize("glass, shift_ghz", [("fused silica", -0.239), ("N-BK7", -0.292)])
def test_heating_by_a_tenth_of_a_kelvin(glass, shift_ghz):
    heated = _physical(StageSetting(temperature_c=40.1, reference=SEEN), StageSetting(
        reference=SEEN), StageSetting(reference=SEEN), glass=glass)
    first, second, _ = heated.etalon_filters
    assert (first.center_offset_hz - second.center_offset_hz) / 1e9 == pytest.approx(
        shift_ghz, abs=5e-4)
    assert second.center_offset_hz == pytest.approx(CHAIN.seed_offset_hz, abs=1.0)


def test_tilt_raises_the_peak_and_a_measured_rate_replaces_the_calculated_one():
    stages = (StageSetting(temperature_c=41.0, tilt_deg=0.1, reference=SEEN),) * 3
    stage = _physical(*stages, measured_rate_ghz_per_k=-3.0).etalon_filters[0]
    assert stage.temperature_rate.origin == "measured"
    moved = stage.center_offset_hz - CHAIN.seed_offset_hz
    assert moved / 1e9 == pytest.approx(-3.0 + 0.2693, abs=1e-3)
    calculated = _physical().etalon_filters[0].temperature_rate
    assert calculated.origin == "calculated" and calculated.low < calculated.value


@pytest.mark.parametrize("before, after", [(0.0, 2.0), (3.0, 5.0), (0.0, 30.0)])
def test_large_tilt_moves_the_peak_as_the_phase_says(before, after):
    seen = replace(SEEN, tilt_deg=before)
    inputs = _inputs(*(StageSetting(tilt_deg=after, reference=seen),) * 3)
    stage = build_source_chain(replace(
        DEFAULT, etalon_model="physical", etalon_physical=inputs)).etalon_filters[0]
    spacer = etalon.Spacer(inputs.etalon_material, inputs.thickness_mm * 1e-3)
    start, order = spacer.peak(CARRIER_HZ, angle_rad=math.radians(before))
    moved = start + stage.center_offset_hz - CHAIN.seed_offset_hz
    phase = spacer.phase(moved, angle_rad=math.radians(after))
    assert phase / math.pi == pytest.approx(order, abs=1e-6)


def test_peaks_do_not_follow_the_seed_or_the_pump():
    """The default route follows the EOM. A real etalon stays where it is."""
    moved = replace(DEFAULT, eom_frequency_hz=DEFAULT.eom_frequency_hz + 0.2e9)
    chain = _physical(settings=moved)
    stage = chain.etalon_filters[0]
    assert stage.center_offset_hz - chain.seed_offset_hz == pytest.approx(0.2e9, abs=1.0)
    chain = _physical(settings=replace(DEFAULT, opd_ghz=DEFAULT.opd_ghz + 0.5))
    assert chain.etalon_filters[0].center_offset_hz - chain.seed_offset_hz == pytest.approx(
        -0.5e9, abs=1.0)


def test_without_a_reference_peak_there_is_no_transmission():
    inputs = _inputs(StageSetting(), StageSetting(), StageSetting())
    stage = inputs.build(CARRIER_HZ, CARRIER_HZ, 3)[0]
    assert stage.center_offset_hz is None
    assert stage.fsr_hz == pytest.approx(17e9, rel=1e-6)
    assert stage.temperature_rate.value < 0.0
    with pytest.raises(etalon_stage.ReferencePeakMissing):
        stage.transmission(0.0)
    with pytest.raises(etalon_stage.ReferencePeakMissing):
        _physical(StageSetting(reference=SEEN), StageSetting(reference=SEEN), StageSetting())


def test_record_splits_the_power_at_every_stage():
    for row in _physical().etalon_mode_transfers:
        for t, r, a, fibre in zip(row.stage_power_transmissions, row.stage_power_reflections,
                                  row.stage_power_absorptions,
                                  row.stage_fibre_mode_transmissions):
            assert t + r + a == pytest.approx(1.0, abs=1e-12)
            assert a > 0.0 and fibre == pytest.approx(t, rel=1e-9)


def test_cascade_rule_is_explicit_and_changes_only_what_it_names():
    isolated, power, coherent = (
        _physical(cascade=rule) for rule in ("isolated", "incoherent_power", "phase_averaged"))
    assert [c.etalon_cascade for c in (isolated, power, coherent)] == [
        "isolated", "incoherent_power", "phase_averaged"]
    # Returning light helps the suppressed carrier far more than the seed.
    assert isolated.carrier_ratio < coherent.carrier_ratio < power.carrier_ratio
    assert power.seed_power_w == pytest.approx(isolated.seed_power_w, rel=0.02)
    for chain in (isolated, power, coherent):
        for row in chain.etalon_mode_transfers:
            assert row.after_filter_power_w == pytest.approx(
                row.eom_power_w * row.total_power_transmission)
        carrier = next(r for r in chain.etalon_mode_transfers if r.order == 0)
        seed = next(r for r in chain.etalon_mode_transfers if r.order == -1)
        assert chain.carrier_ratio == pytest.approx(
            carrier.after_filter_power_w / seed.after_filter_power_w, rel=1e-9)


def test_beam_and_figure_error_lose_power_and_more_into_a_fibre():
    tilted = (StageSetting(tilt_deg=0.25, reference=replace(SEEN, tilt_deg=0.25)),) * 3
    total = _physical(*tilted, beam_radius_mm=0.5)
    fibre = _physical(*tilted, beam_radius_mm=0.5, fibre_mode_loss=True)
    plane = _physical(*tilted)
    assert fibre.seed_power_w < total.seed_power_w < plane.seed_power_w
    stage = total.etalon_filters[0]
    row = next(r for r in total.etalon_mode_transfers if r.order == -1)
    assert row.stage_fibre_mode_transmissions[0] < row.stage_power_transmissions[0]
    # The choice acts at the delivery fibre. Stage powers stay totals.
    chosen = next(r for r in fibre.etalon_mode_transfers if r.order == -1)
    assert chosen.stage_power_transmissions == row.stage_power_transmissions
    assert chosen.after_filter_power_w == row.after_filter_power_w
    assert fibre.seed_power_w / total.seed_power_w == pytest.approx(math.prod(
        f / t for f, t in zip(row.stage_fibre_mode_transmissions,
                              row.stage_power_transmissions)), rel=1e-9)
    assert sum((row.stage_power_transmissions[0], row.stage_power_reflections[0],
                row.stage_power_absorptions[0])) == pytest.approx(1.0, abs=1e-12)
    assert stage.peak_transmission < 0.80
    # The power rule needs no fields. The coherent rule has none to use here.
    assert _physical(*tilted, beam_radius_mm=0.5, cascade="incoherent_power")
    with pytest.raises(ValueError, match="perfect surfaces"):
        _physical(*tilted, beam_radius_mm=0.5, cascade="phase_averaged")


@pytest.mark.parametrize("reflectivity, warns", [(0.835, True), (0.845, False),
                                                 (0.878, False), (0.885, True)])
def test_c26_reflectivity_must_fit_the_calibrated_width_and_peak(reflectivity, warns):
    chain = _physical(reflectivity_1=reflectivity, reflectivity_2=reflectivity,
                      loss_1=0.0, loss_2=0.0)
    assert any("0.839 to 0.881" in text for text in chain.warnings) is warns


def test_unwanted_line_inside_every_passband_is_named():
    thickness = 6.009e-3 * 17.0 / 3.0277   # peaks as far apart as the EOM lines
    chain = _physical(thickness_mm=thickness * 1e3)
    assert any("open for the unwanted line" in text for text in chain.warnings)


@pytest.mark.parametrize("offset", [0.0, 0.2e9, 0.4714e9, -1.3e9])
def test_slope_of_the_default_stage_includes_the_floor(offset):
    stage = CHAIN.etalon_filters[0]
    centre, step = stage.center_offset_hz, 1e4
    numeric = (math.log(stage.transmission(centre + offset + step))
               - math.log(stage.transmission(centre + offset - step))) / (2 * step)
    assert stage.log_slope(centre + offset) == pytest.approx(numeric, rel=1e-5, abs=1e-15)
    if offset == 0.4714e9:
        assert stage.log_slope(centre + offset) * 1e9 == pytest.approx(-1.736, abs=1e-3)


def test_temperature_equivalent_of_a_detuning():
    assert etalon_stage.temperature_equivalent_k(
        1e9, "fused silica", CARRIER_HZ) == pytest.approx(-0.42, abs=5e-3)


@pytest.mark.parametrize("changes", [
    dict(material="glass"), dict(material="air gap"), dict(cascade="coherent_bounds"),
    dict(thickness_mm=0.0), dict(reflectivity_1=0.99, loss_1=0.02),
    dict(figure_rms_rad=-0.1)])
def test_impossible_inputs_are_refused(changes):
    with pytest.raises(ValueError):
        _inputs(**changes)
    with pytest.raises(ValueError):
        SetupSettings(etalon_model="physical")
    with pytest.raises(ValueError):
        SetupSettings(etalon_model="ideal")


def test_air_gap_uses_the_expansion_of_its_spacer():
    thickness = C_LIGHT / (2 * 17e9) * 1e3
    stage = _physical(material="air gap", gap_expansion_per_k=0.02e-6,
                      thickness_mm=thickness).etalon_filters[0]
    assert stage.fsr_hz == pytest.approx(17e9, rel=1e-9)
    assert stage.temperature_rate.value == pytest.approx(-0.02e-6 * CARRIER_HZ, rel=1e-9)


def test_default_route_builds_no_physical_object(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the default route touched the physical optics")
    for name in ("Spacer", "MirrorPair", "PhaseSpread", "CascadeStage"):
        monkeypatch.setattr(etalon, name, refuse)
    assert build_source_chain().etalon_mode_transfers == CHAIN.etalon_mode_transfers


def test_session_export_records_the_route():
    default = json_value(etalon_stage.etalon_record(DEFAULT, CHAIN))
    assert (default["model"], default["cascade_rule"]) == ("effective", "isolated")
    assert [row["fitted_floor"] for row in default["stages"]] == [0.076497] * 3
    assert default["carrier_ratio"] == CHAIN.carrier_ratio
    settings = replace(DEFAULT, etalon_model="physical", etalon_physical=_inputs(
        StageSetting(temperature_c=40.1, tilt_deg=0.05, reference=SEEN),
        StageSetting(reference=SEEN), StageSetting(reference=SEEN),
        cascade="phase_averaged"))
    record = json_value(etalon_stage.etalon_record(settings, build_source_chain(settings)))
    assert (record["model"], record["cascade_rule"]) == ("physical", "phase_averaged")
    first = record["stages"][0]
    assert (first["temperature_c"], first["tilt_deg"]) == (40.1, 0.05)
    assert first["reference_peak"]["temperature_c"] == 40.0
    assert first["temperature_rate_ghz_per_k"]["origin"] == "calculated"
    assert json_value(settings)["etalon_physical"]["material"] == "fused silica"


@pytest.mark.parametrize("r1, r2", [(0.10, 0.10), (0.04, 0.04), (0.0, 0.85), (0.0, 0.0)])
def test_weak_mirrors_have_a_transmission_and_no_width(r1, r2):
    chain = _physical(reflectivity_1=r1, reflectivity_2=r2, loss_1=0.0, loss_2=0.0)
    stage = chain.etalon_filters[0]
    assert stage.fwhm_hz is None
    assert stage.peak_transmission == pytest.approx(
        (1 - r1) * (1 - r2) / (1 - math.sqrt(r1 * r2)) ** 2)
    settings = replace(DEFAULT, etalon_model="physical", etalon_physical=_inputs())
    assert etalon_stage.etalon_record(settings, chain)["stages"][0]["fwhm_hz"] is None
    for row in chain.etalon_mode_transfers:
        for t, r in zip(row.stage_power_transmissions, row.stage_power_reflections):
            assert t + r == pytest.approx(1.0, abs=1e-12)
    assert any("does not fit" in text for text in chain.warnings)


def test_stages_given_as_a_list_keep_the_settings_hashable():
    inputs = _inputs()
    listed = replace(inputs, stages=list(inputs.stages))
    assert listed == inputs and hash(listed) == hash(inputs)
    assert hash(replace(DEFAULT, etalon_physical=listed))
