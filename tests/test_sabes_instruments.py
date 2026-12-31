"""
Virtual-instrument checks (Stage E of the optical-table plan).

    python -m pytest -q tests/test_sabes_instruments.py   # or: pytest tests/...

Two things matter most here. First, the instruments must be honest about which
of their output is the model's physics and which is a re-expression of a power
spectral density the model already knows -- a plot that looks like an
oscilloscope invites being read as evidence. Second, the package must stay free
of layout and UI imports, because the point of putting it in its own folder was
that it can be lifted out.
"""
import ast
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent

from sabes import detection, instruments as I, layout  # noqa: E402
from sabes.beamline import SetupSettings, build_source_chain  # noqa: E402
from sabes.instruments import base  # noqa: E402

PACKAGE = ROOT / "sabes" / "instruments"


@pytest.fixture(scope="module")
def chain():
    return build_source_chain()


@pytest.fixture(scope="module")
def seed_offset():
    return -SetupSettings().eom_frequency_hz


def _beam(chain, part, a, b, fraction=0.5):
    points = part.points(part.link_between(a, b))
    spans = [np.linalg.norm(np.subtract(end, start))
             for start, end in zip(points, points[1:])]
    remaining = fraction * sum(spans)
    for start, end, span in zip(points, points[1:], spans):
        if remaining <= span:
            amount = remaining / span if span else 0.0
            x, y = np.add(start, amount * np.subtract(end, start))
            break
        remaining -= span
    else:
        x, y = points[-1]
    reading = layout.beam_at(part, x, y, chain)
    assert reading is not None, f"no beam at ({x}, {y})"
    assert (reading.link.a, reading.link.b) == (a, b)
    return reading.beam


# ------------------------------------------------------------ independence

def test_the_package_imports_nothing_from_the_layout_or_the_ui():
    """It lives in its own folder so it can be lifted out; keep it that way."""
    forbidden = {"streamlit", "matplotlib"}
    for path in PACKAGE.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                names = {(node.module or "").split(".")[0]}
                assert "layout" not in (node.module or ""), path.name
            else:
                continue
            assert not (names & forbidden), f"{path.name} imports {names}"


# ------------------------------------------------------------ base types

def test_a_trace_rejects_series_that_do_not_match_its_axis():
    with pytest.raises(ValueError, match="points against"):
        base.Trace(x=np.arange(4), series={"y": np.arange(3)})


def test_a_reading_rejects_an_unknown_provenance():
    with pytest.raises(ValueError, match="unknown provenance"):
        base.Reading("x", provenance="probably-fine")


def test_quantum_efficiency_matches_the_detector_the_paper_used():
    """0.58 A/W at 795 nm is where the 90.45 % QE comes from."""
    assert base.quantum_efficiency(0.58, 795.0) == pytest.approx(0.9045,
                                                                 abs=1e-3)


def test_shot_noise_follows_the_square_root_of_power():
    quiet = base.shot_noise_a_per_rthz(0.58, 1e-4)
    loud = base.shot_noise_a_per_rthz(0.58, 4e-4)
    assert loud / quiet == pytest.approx(2.0, rel=1e-9)


# ------------------------------------------------------------ optical

def test_the_wavemeter_reports_one_dominant_frequency(chain, seed_offset):
    meter = I.Wavemeter(wanted_offset_hz=seed_offset)
    after_eom = meter.measure(_beam(chain, layout.PART1, "eom", "f220_eom_out"))
    after_chain = meter.measure(_beam(chain, layout.PART1, "etalon_3", "gt_seed"))

    assert np.isnan(after_eom.quantity("Optical frequency").value)
    assert any("same largest power" in warning for warning in after_eom.warnings)
    assert after_chain.quantity("Dominant-line offset").value == pytest.approx(
        seed_offset / 1e9)
    wavelength_nm = after_chain.quantity("Vacuum wavelength").value
    frequency_thz = after_chain.quantity("Optical frequency").value
    assert frequency_thz * 1e12 * wavelength_nm * 1e-9 == pytest.approx(
        299_792_458.0)
    assert after_eom.trace is None and after_chain.trace is None
    assert after_chain.provenance == I.COMPUTED


def test_wavemeter_frequency_tracks_the_one_photon_detuning():
    base_settings = SetupSettings(opd_ghz=0.4)
    shifted_settings = replace(base_settings, opd_ghz=1.1)
    base = I.Wavemeter().measure(build_source_chain(base_settings).pump)
    shifted = I.Wavemeter().measure(build_source_chain(shifted_settings).pump)
    assert (shifted.quantity("Optical frequency").value
            - base.quantity("Optical frequency").value) == pytest.approx(0.0007)


def test_the_wavemeter_warns_when_the_dominant_line_misses_the_target(
        chain, seed_offset):
    raw = I.Wavemeter(wanted_offset_hz=seed_offset).measure(
        chain.pump)
    assert any("not the selected seed line" in w for w in raw.warnings)


def test_a_power_meter_cannot_tell_the_wanted_line_from_the_rest(chain,
                                                                seed_offset):
    """Which is exactly why purity needs its own instrument."""
    beam = _beam(chain, layout.PART1, "eom", "f220_eom_out")
    reading = I.PowerMeter(wanted_offset_hz=seed_offset).measure(beam)
    total = reading.quantity("Total power").value / 1e3
    assert total == pytest.approx(beam.total_power_w, rel=1e-9)
    assert reading.quantity("In the wanted line").value < 90.0
    assert any("overstates" in w for w in reading.warnings)


def test_the_profiler_reports_the_size_here_not_the_waist(chain):
    """Confusing the two is how a beam gets clipped on something that looked
    comfortable in a design note."""
    reading = I.BeamProfiler().measure(
        _beam(chain, layout.PART2, "dm_probe", "iris_probe"))
    here = reading.quantity("1/e² radius here").value
    waist = reading.quantity("Waist w₀").value
    assert here > waist
    assert reading.quantity("Rayleigh range").value > 0
    assert reading.trace is not None and len(reading.trace.x) > 20


def test_the_profiler_profile_is_a_normalised_gaussian(chain):
    trace = I.BeamProfiler().measure(
        _beam(chain, layout.PART2, "pbs_in", "cell")).trace
    peak = trace.series["intensity"].max()
    assert peak == pytest.approx(1.0, abs=1e-9)
    assert trace.series["intensity"][0] < 0.01


# ------------------------------------------------------------ electrical

def test_the_photodiode_turns_power_into_current_and_its_noise(chain):
    detector = I.Photodiode(responsivity_a_per_w=0.58, nep_w_per_rthz=3.3e-12)
    signal = detector.convert(chain.seed.scaled(14.0))
    assert signal.dc_current_a == pytest.approx(
        0.58 * signal.optical_power_w, rel=1e-9)
    # The NEP is the figure of the whole band; the reading is at 1 MHz.
    flat = replace(detector, dark_corner_hz=None)
    assert flat.electronic_noise_a_per_rthz == pytest.approx(0.58 * 3.3e-12, rel=1e-12, abs=0)
    assert signal.electronic_noise_a_per_rthz == pytest.approx(1.0197e-12, rel=1e-4, abs=0)
    assert signal.clearance_db == pytest.approx(
        20 * np.log10(signal.shot_noise_a_per_rthz
                      / signal.electronic_noise_a_per_rthz), abs=1e-9)


def test_the_photodiode_warns_about_saturation(chain):
    # Single-arm 106 uW at 0.58 A/W -> 61.5 uA > 46 uA (4.6 V / 1e5 V/A)
    scale = 106e-6 / chain.seed.total_power_w
    beam = chain.seed.scaled(scale)
    detector = I.Photodiode(responsivity_a_per_w=0.58, transimpedance_v_per_a=1e5)
    reading = detector.measure(beam)
    assert any("saturation" in w.lower() for w in reading.warnings)
    assert reading.quantity("RF output").value == pytest.approx(4.6, abs=1e-9)
    assert reading.quantity("Monitor output").value == pytest.approx(1.16, abs=0.01)


def test_the_scope_scan_is_computed_and_the_time_series_is_not(chain):
    """The distinction the whole package is built around."""
    signal = I.Photodiode().convert(chain.seed.scaled(14.0))
    scope = I.Oscilloscope()
    scan = scope.scan(signal, np.linspace(-1, 1, 32),
                      np.full(32, 1e-4))
    series = scope.timeseries(signal, duration_s=1e-5)
    assert scan.provenance == I.COMPUTED
    assert series.provenance == I.SYNTHESISED
    assert "not simulated" in series.note or "says nothing" in series.note


def test_the_scope_scan_converts_power_to_volts_through_the_head(chain):
    mon_gain = 10000.0 / 0.53
    signal = I.Photodiode(responsivity_a_per_w=0.5,
                          transimpedance_v_per_a=1e5,
                          monitor_gain_v_per_a=mon_gain).convert(chain.seed)
    scan = I.Oscilloscope().scan(signal, [0.0, 1.0], [1e-5, 2e-5])
    assert scan.trace.series["signal"][1] == pytest.approx(2e-5 * 0.5 * mon_gain)
    assert scan.trace.y_label == "Monitor output"


def test_the_time_series_is_reproducible_and_matches_its_own_density(chain):
    signal = I.Photodiode().convert(chain.seed.scaled(14.0))
    scope = I.Oscilloscope()
    first = scope.timeseries(signal, duration_s=2e-4, seed=7)
    again = scope.timeseries(signal, duration_s=2e-4, seed=7)
    assert np.array_equal(first.trace.series["signal"],
                          again.trace.series["signal"])
    # Expected RMS is reported from the analytical single-pole formula (not sample std).
    g_mon = signal.monitor_gain_v_per_a
    f_c = signal.monitor_bandwidth_hz
    enbw = 0.5 * np.pi * f_c
    s_v0 = (signal.shot_noise_a_per_rthz * g_mon) ** 2 + (signal.monitor_noise_rms_v ** 2) / enbw
    expected_v = np.sqrt(s_v0 * enbw)
    assert first.quantity("RMS noise").value == pytest.approx(expected_v * 1e3, rel=1e-12)
    assert first.quantity("Noise density").value == pytest.approx(np.sqrt(s_v0) * 1e9, rel=1e-12)
    assert first.quantity("Bandwidth").value == pytest.approx(f_c / 1e6, rel=1e-12)
    assert first.trace.y_label == "Monitor output"
    # Long trace sample std agrees closely with the analytical RMS.
    long_tr = scope.timeseries(signal, duration_s=2e-3, sample_rate_hz=5e7, seed=7)
    assert np.std(long_tr.trace.series["signal"]) == pytest.approx(expected_v, rel=0.05)


# ------------------------------------------------------------ analyser

def test_the_analyser_stacks_the_diagnostic_levels_in_the_right_order(chain):
    signal = I.Photodiode().convert(chain.seed.scaled(14.0))
    reading = I.SpectrumAnalyzer().analyze(signal, -7.0, total_power_w=2e-3)
    snl = reading.quantity("Shot-noise level").value
    diagnostic = reading.quantity("Gain-diagnostic level").value
    floor = reading.quantity("Noise floor").value
    assert diagnostic == pytest.approx(snl - 7.0, abs=1e-9)
    assert floor < diagnostic < snl
    assert reading.provenance == I.SYNTHESISED
    assert "PHYSICAL_SQUEEZING_UNAVAILABLE" in reading.note


def test_the_analyser_exposes_the_positive_classical_eom_rin_penalty(chain):
    settings = SetupSettings()
    detection_settings = detection.DetectionSettings(
        eom_unwanted_rin_db_per_hz=-100.0)
    geom = detection.geometry(chain, settings, detection_settings)
    detector_readout = detection.readout(
        geom, chain, (15.0, 14.0), settings, detection_settings)
    signal = I.Photodiode().convert(chain.seed.scaled(14.0))
    reading = I.SpectrumAnalyzer().analyze(
        signal, -8.0, total_power_w=detector_readout.total_power_w,
        eom_noise=detector_readout.eom_noise)

    assert reading.quantity("RIN-loaded diagnostic").value > -8.0
    assert reading.quantity("Classical EOM RIN excess").value > 0.0
    assert reading.quantity("EOM unwanted-mode RIN").value == pytest.approx(
        -100.0)
    assert "EOM shot-noise-only" in reading.trace.series
    assert "EOM RIN-loaded" in reading.trace.series


def test_non_twin_analyser_has_no_gain_or_eom_trace(chain):
    signal = I.Photodiode().convert(chain.seed)
    reading = I.SpectrumAnalyzer().analyze(signal, None)
    assert set(reading.trace.series) == {"shot-noise level", "noise floor"}
    assert all("diagnostic" not in quantity.label.lower()
               for quantity in reading.quantities)


def test_the_analyser_clearance_follows_the_power_it_was_given(chain):
    """Quoting a shot-noise level from one power and a clearance from another
    would be quietly inconsistent, and it was, before this was fixed."""
    signal = I.Photodiode().convert(chain.seed)
    quiet = I.SpectrumAnalyzer().analyze(signal, -7.0, total_power_w=1e-4)
    loud = I.SpectrumAnalyzer().analyze(signal, -7.0, total_power_w=1e-3)
    q_label = "Total clearance (all-light / dark)"
    assert loud.quantity(q_label).value > quiet.quantity(q_label).value
    # Shot noise goes as sqrt(P), so a decade of power is 10 dB of clearance in
    # noise power -- and 20 dB for the two decades one might casually assume.
    assert (loud.quantity(q_label).value
            - quiet.quantity(q_label).value) == pytest.approx(10.0, abs=0.1)


def test_the_noise_floor_eats_into_the_diagnostic_overlay(chain):
    """Electronics headroom for the algebraic diagnostic only."""
    signal = I.Photodiode().convert(chain.seed)
    # The electronic noise is lowest at the first frequency, 0.1 MHz: 20 uW still sits close.
    reading = I.SpectrumAnalyzer().analyze(signal, -8.0, total_power_w=2e-5)
    observable = reading.quantity("Diagnostic after electronics").value
    assert -8.0 < observable < 0.0
    assert any("above the noise floor" in w for w in reading.warnings)


def test_plenty_of_power_recovers_the_full_diagnostic_offset(chain):
    signal = I.Photodiode().convert(chain.seed)
    reading = I.SpectrumAnalyzer().analyze(signal, -8.0, total_power_w=5e-3)
    assert reading.quantity("Diagnostic after electronics").value == pytest.approx(
        -8.0, abs=0.3)
    assert not reading.warnings


def test_the_diagnostic_is_flat_unless_an_illustrative_corner_is_supplied(chain):
    """The corner shapes only an explicitly nonphysical electronics overlay."""
    signal = I.Photodiode().convert(chain.seed)
    flat = I.SpectrumAnalyzer().analyze(signal, -8.0, total_power_w=5e-3)
    diagnostic = (flat.trace.series["gain diagnostic"]
                  - flat.trace.series["shot-noise level"])
    assert np.allclose(diagnostic, -8.0, atol=1e-9)

    shaped = I.SpectrumAnalyzer(technical_corner_hz=1e6).analyze(
        signal, -8.0, total_power_w=5e-3)
    spoiled = (shaped.trace.series["gain diagnostic"]
               - shaped.trace.series["shot-noise level"])
    assert spoiled[0] > spoiled[-1]          # worse at low frequency


def test_the_analyser_trace_carries_every_level_it_reports(chain):
    signal = I.Photodiode().convert(chain.seed)
    trace = I.SpectrumAnalyzer().analyze(signal, -7.0,
                                         total_power_w=2e-3).trace
    assert set(trace.series) == {
        "shot-noise level", "gain diagnostic", "diagnostic + electronics",
        "noise floor"}
    assert trace.x_unit == "MHz" and trace.y_unit == "dBm"


def test_pump_rin_is_unapplied_until_explicitly_supplied(chain):
    signal = I.Photodiode().convert(chain.seed)
    no_rin = I.SpectrumAnalyzer().analyze(
        signal, -7.0, total_power_w=2e-3, pump_leakage_dbm=-30.0)
    with_rin = I.SpectrumAnalyzer().analyze(
        signal, -7.0, total_power_w=2e-3, pump_leakage_dbm=-30.0,
        pump_rin_db_per_hz=-120.0)
    assert np.isnan(no_rin.quantity("Pump RIN").value)
    assert with_rin.quantity("Pump RIN").value == pytest.approx(-120.0)
    assert with_rin.quantity("Background (dark + leak)").value > no_rin.quantity(
        "Background (dark + leak)").value
    assert with_rin.quantity("Noise floor").value == pytest.approx(
        no_rin.quantity("Noise floor").value, abs=1e-12)


# ------------------------------------------------------------ honesty rule

def test_only_the_two_reconstructed_readings_are_marked_synthesised(chain,
                                                                    seed_offset):
    beam = _beam(chain, layout.PART1, "eom", "f220_eom_out")
    signal = I.Photodiode().convert(beam)
    computed = [
        I.PowerMeter(wanted_offset_hz=seed_offset).measure(beam),
        I.BeamProfiler().measure(beam),
        I.Wavemeter(wanted_offset_hz=seed_offset).measure(beam),
        I.Photodiode().measure(beam),
        I.Oscilloscope().scan(signal, [0, 1], [1e-4, 1e-4]),
    ]
    assert all(r.provenance == I.COMPUTED for r in computed)
    synthesised = [
        I.Oscilloscope().timeseries(signal),
        I.SpectrumAnalyzer().analyze(signal, -7.0, total_power_w=1e-3),
    ]
    assert all(r.synthesised and r.note for r in synthesised)


def test_the_page_labels_synthesised_readings_on_screen():
    source = (ROOT / "gabes_ui" / "sabes" / "page.py").read_text(encoding="utf-8")
    assert "reading.synthesised" in source
    assert "SYNTHESISED" in source


def test_the_page_routes_every_instrument_and_gates_the_electrical_ones():
    """Oscilloscope and analyser must go through a photodiode, as on the bench."""
    from gabes_ui.sabes import page as sabes_page

    source = (ROOT / "gabes_ui" / "sabes" / "page.py").read_text(encoding="utf-8")
    router = source[source.index("def _read_instrument"):
                    source.index("def _scope_reading")]
    for name in sabes_page.INSTRUMENTS:
        assert f'"{name}"' in router, name
    # The electrical branch is reached only after a detector is built.
    assert router.index("_detector_from_calibration") < router.index("Oscilloscope")
    assert "detector.convert(beam)" in router


# ------------------------------------------------------------ SA04 bench view

def test_sa04_bench_view_three_power_clearance_and_no_squeezing_number():
    import math
    from gabes import spectrum_analyzer as sa

    # Q / D = 10 -> exact 10 dB clearance
    e_charge = 1.602176634e-19
    q_psd = 2.0 * e_charge * 1.0e-3
    d_psd = q_psd / 10.0
    budget = sa.compute_reference_budget(
        sa.ArmOperatingState("probe", 5.0e-4),
        sa.ArmOperatingState("conjugate", 5.0e-4),
        electronic_dark_psd_a2_per_hz=d_psd,
    )
    bench = I.BenchSpectrumAnalyzer(
        points=401, rbw_hz=3.0e4, sa_danl_dbm_per_hz=None, sa_floor_bands=None)
    assert I.BenchSpectrumAnalyzer().points == 601
    assert I.BenchSpectrumAnalyzer().sa_danl_dbm_per_hz is None
    assert I.BenchSpectrumAnalyzer().sa_floor_bands is sa.DSA875_DANL_BANDS_DBM_PER_HZ
    reading = bench.analyze_budget(budget, bandwidth_hz=None, marker_hz=1.0e6)
    assert reading.quantity("Clearance ((SQL − Elec.)/Elec.)").value == pytest.approx(10.0, abs=1e-6)
    assert reading.payload is not None
    assert reading.payload["physical_squeezing_db"] is None
    assert reading.payload["scalar_nf_as_rf"] is False
    assert all("squeez" not in q.label.lower() for q in reading.quantities)
    assert all("squeez" not in k.lower() for k in reading.trace.series)

    # Three-power doubling checks: +3.01030 dB shot, +6.02060 dB fixed RIN alone
    tp_shot = bench.three_power_test(5e-4, 5e-4, fractional_rin_per_hz=0.0)
    tp_rin = bench.three_power_test(
        5e-4, 5e-4, fractional_rin_per_hz=1e-10, rin_mode="single_arm")
    assert tp_shot.power_cases[1].shot_step_db == pytest.approx(
        10.0 * math.log10(2.0), abs=0.001)
    assert tp_shot.power_cases[2].shot_step_db == pytest.approx(
        10.0 * math.log10(2.0), abs=0.001)
    assert tp_rin.power_cases[1].rin_step_db == pytest.approx(
        10.0 * math.log10(4.0), abs=0.001)
    assert tp_rin.power_cases[2].rin_step_db == pytest.approx(
        10.0 * math.log10(4.0), abs=0.001)

    # C4: Explicit 50 mA (~86 mW at 0.58 A/W) triggers CW saturation warning
    over = sa.compute_reference_budget(
        sa.ArmOperatingState("probe", 50e-3, optical_power_w=50e-3 / 0.58,
                             cw_saturation_w=9e-3),
        sa.ArmOperatingState("conjugate", 0.0, optical_power_w=0.0,
                             cw_saturation_w=9e-3),
        electronic_dark_psd_a2_per_hz=d_psd,
    )
    assert over.overloaded is True
    assert over.clearance_db is not None
    assert any("saturation" in r for r in over.reasons)

    # C6: Passing precomputed evaluation skips a second evaluate call
    ev = bench.evaluate(budget, bandwidth_hz=None, include_sample=False)
    def _boom(*_args, **_kwargs):
        raise AssertionError("evaluate must not run twice")
    orig_eval = bench.evaluate
    object.__setattr__(bench, "evaluate", _boom)
    try:
        reused = bench.analyze_budget(budget, evaluation=ev, include_sample=False)
        assert reused.trace is not None
    finally:
        object.__setattr__(bench, "evaluate", orig_eval)


def test_sa02f_headroom_and_bench_agree_without_analyser_floor(chain):
    """Both views must agree at identical currents, leakage and RBW (SA floor off)."""
    from gabes import spectrum_analyzer as sa

    pd = I.Photodiode(responsivity_a_per_w=0.58, transimpedance_v_per_a=1e5,
                      bandwidth_hz=4.0e6, nep_w_per_rthz=3.3e-12, dark_corner_hz=None)
    sig = pd.convert(chain.seed)
    power_w = 220e-6
    leak_dbm = -20.0
    leak_w = 1e-3 * 10.0 ** (leak_dbm / 10.0)

    headroom = I.SpectrumAnalyzer(
        start_hz=1.0e5, stop_hz=4.0e6, points=391,
        resolution_bandwidth_hz=3.0e4,
    ).analyze(sig, None, total_power_w=power_w, pump_leakage_dbm=leak_dbm)

    budget = sa.compute_reference_budget(
        sa.ArmOperatingState("probe", 0.58 * power_w, optical_power_w=power_w),
        sa.ArmOperatingState("conjugate", 0.0, optical_power_w=0.0),
        electronic_dark_psd_a2_per_hz=(0.58 * 3.3e-12) ** 2,
        background=sa.OpticalBackgroundSpec(
            aggregate_leakage_current_a=0.58 * leak_w),
    )
    bench = I.BenchSpectrumAnalyzer(
        start_hz=1.0e5, stop_hz=4.0e6, points=391,
        rbw_hz=3.0e4, sa_danl_dbm_per_hz=None, sa_floor_bands=None,
    )
    ev = bench.evaluate(budget, transimpedance_v_per_a=1e5,
                        bandwidth_hz=4.0e6, include_sample=False)
    mk = sa.marker_readout(ev, 1.0e5)
    assert headroom.quantity("Shot-noise level").value == pytest.approx(
        mk["shot_level"], abs=0.002)
    assert headroom.quantity("Noise floor").value == pytest.approx(
        mk["dark_level"], abs=0.002)
    assert headroom.quantity("Total clearance (all-light / dark)").value == pytest.approx(
        mk["clearance_db"], abs=0.002)


def test_sa02f_wanted_only_scaling_under_leakage_and_no_eom_rin_double_count(chain):
    """Appendix B: diagnostic scales only wanted shot; EOM RIN stays out of dark+leak."""
    # (a) Appendix B 1 mW wanted + 1 mW leak (0 dBm), diagnostic = -6 dB
    e_asd = 4.002719867789901e-12
    resp = 0.5
    pd = I.Photodiode(
        responsivity_a_per_w=resp,
        transimpedance_v_per_a=1e5,
        bandwidth_hz=4.0e6,
        nep_w_per_rthz=e_asd / resp,
        dark_corner_hz=None,     # Appendix B: a flat electronic noise set to 0.1 W0
    )
    sig = pd.convert(chain.seed)
    sa_inst = I.SpectrumAnalyzer()
    ref = sa_inst.analyze(sig, None, total_power_w=0.001, pump_leakage_dbm=0.0)
    diag = sa_inst.analyze(sig, -6.0, total_power_w=0.001, pump_leakage_dbm=0.0)

    # W0 is half of the all-light shot (2*W0); dark = 0.1*W0, leak_shot = W0.
    w0_mw = 0.5 * 10.0 ** (ref.quantity("Shot-noise level").value / 10.0)
    baseline = 10.0 ** (-6.0 / 10.0)
    expected_diag_dbm = 10.0 * np.log10((baseline + 1.0) * w0_mw)
    expected_obs_mw = (baseline + 1.0 + 0.1) * w0_mw
    expected_after_elec_db = 10.0 * np.log10(expected_obs_mw / (2.0 * w0_mw))
    assert diag.quantity("Gain-diagnostic level").value == pytest.approx(
        expected_diag_dbm, abs=1e-6)
    assert diag.quantity("Diagnostic after electronics").value == pytest.approx(
        expected_after_elec_db, abs=1e-6)

    # (b) Both eom_noise (with nonzero classical RIN) and pump leakage set
    settings = SetupSettings()
    det_no_rin = detection.DetectionSettings(eom_unwanted_rin_db_per_hz=-float("inf"))
    det_with_rin = detection.DetectionSettings(eom_unwanted_rin_db_per_hz=-100.0)
    geom0 = detection.geometry(chain, settings, det_no_rin)
    ro0 = detection.readout(geom0, chain, (15.0, 14.0), settings, det_no_rin)
    geom1 = detection.geometry(chain, settings, det_with_rin)
    ro1 = detection.readout(geom1, chain, (15.0, 14.0), settings, det_with_rin)

    sig_eom = I.Photodiode().convert(chain.seed.scaled(14.0))
    r_no_rin = sa_inst.analyze(
        sig_eom, -8.0, total_power_w=ro0.total_power_w,
        pump_leakage_dbm=-25.0, pump_rin_db_per_hz=-130.0,
        eom_noise=ro0.eom_noise)
    r_with_rin = sa_inst.analyze(
        sig_eom, -8.0, total_power_w=ro1.total_power_w,
        pump_leakage_dbm=-25.0, pump_rin_db_per_hz=-130.0,
        eom_noise=ro1.eom_noise)

    # EOM RIN must NOT enter "Background (dark + leak)".
    assert r_with_rin.quantity("Background (dark + leak)").value == pytest.approx(
        r_no_rin.quantity("Background (dark + leak)").value, abs=1e-12)
    # Observed linear power equals rin_loaded + leak_rin + dark (no double count).
    dark_mw = 10.0 ** (r_with_rin.quantity("Noise floor").value / 10.0)
    bg_mw = 10.0 ** (r_with_rin.quantity("Background (dark + leak)").value / 10.0)
    snl_mw = 10.0 ** (r_with_rin.quantity("Shot-noise level").value / 10.0)
    # Compute leak_rin_mw directly from background - dark - leak_shot:
    from gabes import spectrum_analyzer as sa
    leak_w = 1e-3 * 10.0 ** (-25.0 / 10.0)
    leak_i = sig_eom.responsivity_a_per_w * leak_w
    leak_shot_psd = 2.0 * 1.602176634e-19 * leak_i
    freq0 = sa_inst.start_hz
    resp0 = float(sa.single_pole_power_response(np.array([freq0]), sig_eom.bandwidth_hz)[0])
    p_psd, _ = sa.current_psd_to_loaded_power_psd(
        np.array([leak_shot_psd * resp0]), sig_eom.transimpedance_v_per_a, 50.0,
        gain_convention="open_circuit", output_impedance_ohm=50.0)
    leak_shot_mw = float(p_psd[0]) * sa_inst.resolution_bandwidth_hz * 1e3
    leak_rin_mw = bg_mw - dark_mw - leak_shot_mw
    rin_loaded_mw = 10.0 ** (
        r_with_rin.trace.series["EOM RIN-loaded"][0] / 10.0)
    observed_mw = 10.0 ** (
        r_with_rin.trace.series["diagnostic + electronics"][0] / 10.0)
    assert observed_mw == pytest.approx(
        rin_loaded_mw + leak_rin_mw + dark_mw, rel=1e-9)
    assert snl_mw > 0.0


def test_pdb450a_gain_swings_and_balanced_vs_single_saturation_limits(chain):
    """Test every PDB450A gain swing, load-invariance, and 45.9/46.1 uA boundary."""
    from gabes import spectrum_analyzer as sa

    expected_swings = {
        1e3: 4.6,
        1e4: 4.6,
        1e5: 4.6,
        1e6: 4.6,
        1e7: 10.0,
    }
    for gain, swing in expected_swings.items():
        assert sa.rf_output_max_swing_v(gain) == pytest.approx(swing, abs=1e-12)
        assert sa.rf_saturation_current_a(gain) == pytest.approx(swing / gain, rel=1e-12)

    # Load does not change I_max (46 uA at 1e5 V/A).
    i_max = sa.rf_saturation_current_a(1e5)
    assert i_max == pytest.approx(46e-6, rel=1e-12)

    # Single-arm just below (45.9 uA) vs just above (46.1 uA) I_max
    pd = I.Photodiode(responsivity_a_per_w=0.58, transimpedance_v_per_a=1e5)
    beam_below = chain.seed.scaled((45.9e-6 / 0.58) / chain.seed.total_power_w)
    beam_above = chain.seed.scaled((46.1e-6 / 0.58) / chain.seed.total_power_w)
    r_below = pd.measure(beam_below)
    r_above = pd.measure(beam_above)
    assert not any("RF output saturation" in w for w in r_below.warnings)
    assert any("RF output saturation" in w for w in r_above.warnings)
    assert r_below.quantity("RF output").value == pytest.approx(4.59, abs=1e-6)
    assert r_above.quantity("RF output").value == pytest.approx(4.60, abs=1e-6)

    # Balanced just below (diff 45.9 uA) vs just above (diff 46.1 uA) I_max
    beam_arm = chain.seed.scaled((200e-6 / 0.58) / chain.seed.total_power_w)
    rb_below = pd.measure(beam_arm, reference_current_a=200e-6 - 45.9e-6)
    rb_above = pd.measure(beam_arm, reference_current_a=200e-6 - 46.1e-6)
    assert not any("RF output saturation" in w for w in rb_below.warnings)
    assert any("RF output saturation" in w for w in rb_above.warnings)
    assert rb_below.quantity("RF output").value == pytest.approx(4.59, abs=1e-6)
    assert rb_above.quantity("RF output").value == pytest.approx(4.60, abs=1e-6)

    # Paper profile twins 105.86 / 98.28 uW -> diff 7.58 uW -> ~0.44 V, no warning
    p1 = 105.86e-6
    p2 = 98.28e-6
    beam_twin = chain.seed.scaled(p1 / chain.seed.total_power_w)
    r_twin = pd.measure(beam_twin, reference_current_a=0.58 * p2)
    assert r_twin.quantity("RF output").value == pytest.approx(0.58 * (p1 - p2) * 1e5, abs=1e-6)
    assert r_twin.quantity("RF output").value == pytest.approx(0.43964, abs=1e-4)
    assert not r_twin.warnings

    # Monitor reaches 10 V at 0.914 mW for 0.58 A/W and warns separately above 10 V
    p_mon_lim = 10.0 / (0.58 * sa.PDB450A_MONITOR_GAIN_V_PER_A)
    assert p_mon_lim * 1e3 == pytest.approx(0.91379, abs=1e-4)
    beam_over_mon = chain.seed.scaled((0.95e-3) / chain.seed.total_power_w)
    r_mon = pd.measure(beam_over_mon, reference_current_a=0.58 * 0.95e-3)
    assert r_mon.quantity("Monitor output").value == pytest.approx(10.0, abs=1e-9)
    assert any("Monitor output" in w for w in r_mon.warnings)
    assert not any("RF output saturation" in w for w in r_mon.warnings)


def test_oscilloscope_monitor_clipping_and_single_pole_psd_matches_theory(chain):
    """Monitor clips at 10 V with one warning; long OU trace PSD matches single pole."""
    from scipy.signal import welch

    pd = I.Photodiode(responsivity_a_per_w=0.58, transimpedance_v_per_a=1e5)
    beam_clip = chain.seed.scaled(1.2e-3 / chain.seed.total_power_w)
    sig_clip = pd.convert(beam_clip)
    scope = I.Oscilloscope()

    # Scan clipping
    scan = scope.scan(sig_clip, [0.0, 1.0, 2.0], [0.5e-3, 1.2e-3, 0.2e-3])
    assert np.max(scan.trace.series["signal"]) == pytest.approx(10.0, abs=1e-12)
    assert np.min(scan.trace.series["signal"]) >= 0.0
    assert len(scan.warnings) == 1
    assert "clipped" in scan.warnings[0].lower()

    # Time-trace clipping
    ts_clip = scope.timeseries(sig_clip, duration_s=1e-5, seed=1)
    assert np.max(ts_clip.trace.series["signal"]) == pytest.approx(10.0, abs=1e-12)
    assert len(ts_clip.warnings) == 1
    assert "clipped" in ts_clip.warnings[0].lower()

    # A dark input keeps the noise on both sides of 0 V and is not clipped.
    ts_dark = scope.timeseries(pd.convert(chain.seed.scaled(0.0)), duration_s=1e-4, seed=1)
    assert not ts_dark.warnings
    dark = ts_dark.trace.series["signal"]
    assert np.min(dark) < 0.0 < np.max(dark)

    # Long unclipped time trace PSD vs exact single pole at 0.1, 1.0, and 5.0 MHz
    beam_ok = chain.seed.scaled(100e-6 / chain.seed.total_power_w)
    sig_ok = pd.convert(beam_ok)
    fs = 1.0e8
    dur = 0.02  # 2,000,000 samples
    ts = scope.timeseries(sig_ok, duration_s=dur, sample_rate_hz=fs, seed=42)
    assert not ts.warnings
    g_mon = sig_ok.monitor_gain_v_per_a
    f_c = sig_ok.monitor_bandwidth_hz
    enbw = 0.5 * np.pi * f_c
    s_v0 = (sig_ok.shot_noise_a_per_rthz * g_mon) ** 2 + (sig_ok.monitor_noise_rms_v ** 2) / enbw
    expected_rms_v = np.sqrt(s_v0 * enbw)

    assert ts.quantity("RMS noise").value == pytest.approx(expected_rms_v * 1e3, rel=1e-12)
    y = ts.trace.series["signal"] - np.mean(ts.trace.series["signal"])
    assert np.std(y) == pytest.approx(expected_rms_v, rel=0.03)

    freqs, psd = welch(y, fs=fs, nperseg=4096)
    for target_hz in (0.1e6, 1.0e6, 5.0e6):
        idx = int(np.argmin(np.abs(freqs - target_hz)))
        f_bin = freqs[idx]
        expected_psd = s_v0 / (1.0 + (f_bin / f_c) ** 2)
        err_db = 10.0 * np.log10(psd[idx] / expected_psd)
        assert abs(err_db) < 0.5, f"At {f_bin/1e6:.3f} MHz: err_db={err_db:.3f}"


def test_detection_readout_uses_balanced_rf_limit_and_not_9mw(chain):
    """detection.readout checks |I_p - I_c| vs 46 uA (not 9 mW) and keeps density limit."""
    from sabes import detection as det_mod
    from sabes.beamline import SetupSettings
    from sabes.calibration import default_calibration

    cal = default_calibration()
    settings = SetupSettings()
    det = det_mod.DetectionSettings(pd_defocus_mm=30.0)
    geom = det_mod.geometry(chain, settings, det, cal)
    seed_w = chain.seed_power_w
    t_p = next(a.optics_transmission for a in geom.arms if a.name == "probe")
    t_c = next(a.optics_transmission for a in geom.arms if a.name == "conjugate")
    resp = geom.responsivity_a_per_w

    # Equal ~100 uW arms -> balanced diff near 0 -> no RF saturation
    eom_extra = det_mod.build_eom_noise_budget(
        chain=chain, gains=(100e-6 / (seed_w * t_p), 100e-6 / (seed_w * t_c)),
        optics_transmission=geom.optics_transmission,
        probe_transmission=t_p, conjugate_transmission=t_c,
        responsivity_a_per_w=resp,
        rin_db_per_hz=det.eom_unwanted_rin_db_per_hz,
        analysis_bandwidth_hz=det.analysis_bandwidth_hz,
    ).unwanted_detector_power_w
    p_target = 150e-6
    g_p = (p_target - eom_extra) / (seed_w * t_p)
    g_c_bal = p_target / (seed_w * t_c)
    ro_bal = det_mod.readout(geom, chain, (g_p, g_c_bal), settings, det, cal)
    assert not any("RF output saturation" in w for w in ro_bal.warnings)
    assert not any("9 mW" in w for w in ro_bal.warnings)

    # Imbalanced by 50 uA (> 46 uA) -> RF saturation warning
    p_c_imbal = p_target - 50e-6 / resp
    g_c_imbal = p_c_imbal / (seed_w * t_c)
    ro_sat = det_mod.readout(geom, chain, (g_p, g_c_imbal), settings, det, cal)
    assert any("RF output saturation" in w for w in ro_sat.warnings)
