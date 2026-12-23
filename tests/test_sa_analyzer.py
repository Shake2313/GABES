"""SA03 tests: loaded gain, rectangular IF, flat floor, averaging & VBW variance."""
from __future__ import annotations

import math

import numpy as np
import pytest

from gabes import spectrum_analyzer as sa
from sabes.instruments import BenchSpectrumAnalyzer

_E_CHARGE = 1.602176634e-19


def test_loaded_1ma_30khz_rectangular_gives_minus_57p16108_dbm():
    # Independent arithmetic
    expected_w = 2.0 * _E_CHARGE * 1.0e-3 * (1.0e5 ** 2) * 3.0e4 / 50.0
    expected_dbm = 10.0 * math.log10(expected_w / 1.0e-3)
    assert expected_dbm == pytest.approx(-57.16108, abs=0.001)

    budget = sa.compute_reference_budget(
        sa.ArmOperatingState("probe", 5e-4),
        sa.ArmOperatingState("conjugate", 5e-4),
        electronic_dark_psd_a2_per_hz=0.0,
    )
    settings = sa.SAInstrumentSettings(
        start_hz=1e5, stop_hz=5e6, points=401, rbw_hz=3e4,
        detector_bandwidth_hz=None,  # flat receiver for exact white check
        transimpedance_v_per_a=1e5, load_ohm=50.0, gain_convention="loaded",
    )
    ev = sa.evaluate_bench_spectrum(budget, settings)
    mk = sa.marker_readout(ev, 1e6)
    assert mk["shot_level"] == pytest.approx(-57.16108, abs=0.001)
    assert mk["physical_squeezing_db"] is None


def test_open_circuit_divider_gives_minus_6p0206_db_and_prevents_double_apply():
    i_psd = np.array([2.0 * _E_CHARGE * 1e-3])
    p_loaded, _ = sa.current_psd_to_loaded_power_psd(
        i_psd, 1e5, 50.0, gain_convention="loaded")
    ledger = sa.OperationLedger()
    p_open, ledger2 = sa.current_psd_to_loaded_power_psd(
        i_psd, 1e5, 50.0, gain_convention="open_circuit",
        output_impedance_ohm=50.0, ledger=ledger)
    diff_db = 10.0 * math.log10(p_open[0] / p_loaded[0])
    assert diff_db == pytest.approx(-6.02060, abs=0.001)

    # Repeating voltage divider on the same ledger must fail
    with pytest.raises(ValueError, match="once-only operation repeated: voltage_divider"):
        sa.current_psd_to_loaded_power_psd(
            i_psd, 1e5, 50.0, gain_convention="open_circuit",
            output_impedance_ohm=50.0, ledger=ledger2)


def test_white_noise_gains_10db_per_enbw_decade():
    budget = sa.compute_reference_budget(
        sa.ArmOperatingState("probe", 5e-4),
        sa.ArmOperatingState("conjugate", 5e-4),
        electronic_dark_psd_a2_per_hz=0.0,
    )
    levels = []
    for rbw in (3e3, 3e4, 3e5):
        cfg = sa.SAInstrumentSettings(
            start_hz=5e5, stop_hz=2e6, points=16, rbw_hz=rbw,
            detector_bandwidth_hz=None)
        ev = sa.evaluate_bench_spectrum(budget, cfg)
        levels.append(sa.marker_readout(ev, 1e6)["shot_level"])
    assert levels[1] - levels[0] == pytest.approx(10.0, abs=0.001)
    assert levels[2] - levels[1] == pytest.approx(10.0, abs=0.001)


def test_declared_flat_sa_floor_adds_linearly_in_watts():
    det_dark_psd = 1.0e-23
    budget = sa.compute_reference_budget(
        sa.ArmOperatingState("probe", 5e-4),
        sa.ArmOperatingState("conjugate", 5e-4),
        electronic_dark_psd_a2_per_hz=det_dark_psd,
    )
    det_dark_w_hz = det_dark_psd * (1e5 ** 2) / 50.0
    danl_dbm_hz = 10.0 * math.log10(det_dark_w_hz / 1e-3)
    cfg = sa.SAInstrumentSettings(
        start_hz=2e5, stop_hz=2e6, points=19, rbw_hz=3e4,
        detector_bandwidth_hz=None, sa_danl_dbm_per_hz=danl_dbm_hz)
    ev = sa.evaluate_bench_spectrum(budget, cfg)
    # Matching flat SA floor doubles dark power -> +3.01030 dB
    cfg_no_sa = sa.SAInstrumentSettings(
        start_hz=2e5, stop_hz=2e6, points=19, rbw_hz=3e4,
        detector_bandwidth_hz=None, sa_danl_dbm_per_hz=None)
    ev_no_sa = sa.evaluate_bench_spectrum(budget, cfg_no_sa)
    d_with = sa.marker_readout(ev, 1e6)["dark_level"]
    d_without = sa.marker_readout(ev_no_sa, 1e6)["dark_level"]
    assert d_with - d_without == pytest.approx(10.0 * math.log10(2.0), abs=0.001)


def test_linear_power_averaging_16_looks_and_single_look_bias():
    stats16 = sa.linear_power_averaging_stats(16)
    assert stats16["relative_std"] == pytest.approx(0.25, abs=1e-12)
    stats1 = sa.linear_power_averaging_stats(1)
    assert stats1["log_mean_bias_db"] == pytest.approx(-2.5068, abs=0.001)

    # Independent Monte Carlo verification of 16-look scatter
    rng = np.random.default_rng(42)
    draws = rng.exponential(scale=1.0, size=(20000, 16)).mean(axis=1)
    assert float(np.std(draws) / np.mean(draws)) == pytest.approx(0.25, abs=0.01)


def test_unit_area_video_filter_preserves_constant_mean():
    w = sa.one_pole_video_weights(vbw_hz=1e3, dt_s=1e-5)
    assert float(np.sum(w)) == pytest.approx(1.0, abs=1e-14)
    const = np.full(500, 3.141592653589793)
    out = sa.apply_one_pole_video_filter(const, vbw_hz=1e3, dt_s=1e-5)
    np.testing.assert_allclose(out, const, rtol=1e-12, atol=0.0)


def test_one_pole_vbw_variance_matches_independent_time_domain_simulation():
    """Compare analytical formula against independent brickwall-IF + 1-pole MC."""
    rbw_hz = 3.0e4
    vbw_hz = 1.0e4  # r = 3.0 -> noticeable smoothing
    analytic = sa.one_pole_vbw_relative_variance(rbw_hz, vbw_hz, sweeps=1)

    # Independent complex white Gaussian -> FFT brickwall rectangular IF -> |z|^2
    # -> causal one-pole filter -> settled tail variance.
    fs_hz = 2.0e5
    dt_s = 1.0 / fs_hz
    n_samples = 4096
    n_trials = 4000
    freqs = np.fft.fftfreq(n_samples, d=dt_s)
    if_mask = np.abs(freqs) <= 0.5 * rbw_hz
    tau_v = 1.0 / (2.0 * math.pi * vbw_hz)
    alpha = 1.0 - math.exp(-dt_s / tau_v)

    rng = np.random.default_rng(12345)
    # Process in chunks to keep memory light
    chunk = 500
    settled_vals = []
    for _ in range(n_trials // chunk):
        z_f = (rng.standard_normal((chunk, n_samples))
               + 1j * rng.standard_normal((chunk, n_samples)))
        z_f *= if_mask
        p = np.abs(np.fft.ifft(z_f, axis=1)) ** 2
        y = np.zeros(chunk, dtype=float)
        y[:] = p[:, 0]
        # Run 2500 samples (> 30 * tau_v, so fully settled)
        tail_start = 1500
        one_minus = 1.0 - alpha
        for t in range(1, tail_start + 1):
            y = one_minus * y + alpha * p[:, t]
        # Sample every 100 steps (> 6 * tau_v) to gain more effective samples
        for t in range(tail_start + 1, n_samples - 200):
            y = one_minus * y + alpha * p[:, t]
            if (t - tail_start) % 150 == 0:
                settled_vals.append(y.copy())

    samples = np.concatenate(settled_vals)
    empirical_rel_var = float(np.var(samples) / (np.mean(samples) ** 2))
    assert empirical_rel_var == pytest.approx(analytic, rel=0.02)


def test_truncated_edge_bins_are_masked_not_renormalized():
    support = np.linspace(1e4, 2e5, 200)
    psd = np.full_like(support, 1e-12)
    centers = np.array([1.2e4, 5e4, 1.95e5])
    power, enbw, valid = sa.integrate_rectangular_if(
        centers, 3e4, support, psd)
    assert enbw == pytest.approx(3e4)
    assert valid.tolist() == [False, True, False]
    assert np.isnan(power[0]) and np.isnan(power[2])
    assert power[1] == pytest.approx(3e4 * 1e-12, rel=1e-12)


@pytest.mark.parametrize("kwargs", [
    {"if_profile": "gaussian"},
    {"averaging_method": "log_power"},
    {"detector_mode": "max_hold"},
    {"input_pad_db": 10.0},
    {"preamp_gain_db": 20.0},
])
def test_unsupported_sa10_controls_are_disabled(kwargs):
    with pytest.raises(ValueError, match="SA10"):
        sa.SAInstrumentSettings(**kwargs)


def test_bench_spectrum_analyzer_wrapper_reports_computed_and_synthesised():
    budget = sa.compute_reference_budget(
        sa.ArmOperatingState("probe", 5e-4),
        sa.ArmOperatingState("conjugate", 5e-4),
        electronic_dark_psd_a2_per_hz=1e-23,
    )
    bench = BenchSpectrumAnalyzer(points=401, rbw_hz=3e4)
    r_exp = bench.analyze_budget(budget, include_sample=False)
    assert r_exp.provenance == "computed"
    assert "SQL" in r_exp.trace.series
    assert "electronic" in r_exp.trace.series
    assert "probe" not in r_exp.trace.series  # single-arm off by default
    assert all("squeez" not in q.label.lower() for q in r_exp.quantities)

    r_samp = bench.analyze_budget(budget, include_sample=True, seed=7)
    assert r_samp.provenance == "synthesised"
    assert r_samp.note == "Simulated noise"
    assert "SQL" in r_samp.trace.series


def test_review1_pdb450a_open_circuit_sim_220uw_and_light_on_total():
    """Review 1 (B & C2): PDB450A open_circuit 50/50 gives ~-72.2 dBm vs Sim ~-73 dBm."""
    from gabes import detection as gd

    resp = gd.photodiode_responsivity_a_per_w(0.9, 795e-9)
    budget = sa.compute_reference_budget(
        sa.ArmOperatingState("probe", resp * 111e-6),
        sa.ArmOperatingState("conjugate", resp * 109e-6),
        electronic_dark_psd_a2_per_hz=0.0,
    )
    bench = BenchSpectrumAnalyzer(
        start_hz=0.0, stop_hz=4.0e6, points=601,
        rbw_hz=3.0e4, vbw_hz=300.0, gain_convention="open_circuit",
        sa_danl_dbm_per_hz=None, sa_floor_bands=None,
    )
    ev = bench.evaluate(budget, include_sample=False)
    mk = sa.marker_readout(ev, 1.5e5)
    assert mk["shot_level"] == pytest.approx(-72.2, abs=1.5)
    # C3 / DSA875: 0 Hz start masks DC edge & <9 kHz cleanly with NaN and no warning
    disp_total = ev.display_array(ev.shot_record.integrated_power_w["light_on_total"])
    assert np.isnan(disp_total[0])
    assert not np.any(ev.shot_record.valid_mask[ev.rf_hz < sa.DSA875_MIN_RF_HZ])
    assert not any("masked" in w.lower() for w in ev.warnings)
    # A: Auto SWT = 2.5 * 4e6 / (30e3 * 300) = 1.111 s; RBW dwell 8.33 ms >= 3.75 ms
    assert ev.sweep_time_s == pytest.approx(2.5 * 4.0e6 / (3.0e4 * 300.0), rel=1e-12)
    assert ev.unsettled_dwell is False

    # C2: Light-on SQL total = shot + dark (+0.4139 dB above shot-only at Q/D=10)
    q_psd = 2.0 * _E_CHARGE * 1.0e-3
    b10 = sa.compute_reference_budget(
        sa.ArmOperatingState("probe", 5e-4),
        sa.ArmOperatingState("conjugate", 5e-4),
        electronic_dark_psd_a2_per_hz=q_psd / 10.0,
    )
    ev10 = bench.evaluate(b10, bandwidth_hz=None, include_sample=False)
    mk10 = sa.marker_readout(ev10, 1.0e6)
    assert mk10["sql_total_level"] - mk10["shot_level"] == pytest.approx(
        10.0 * math.log10(1.1), abs=1e-3)
    assert mk10["clearance_db"] == pytest.approx(10.0, abs=1e-6)


def test_watts_to_dbm_preserves_nan_and_three_power_fit_intercept():
    out = sa.watts_to_dbm(np.array([np.nan, 0.0, 1e-3]))
    assert np.isnan(out[0])
    assert np.isneginf(out[1])
    assert out[2] == pytest.approx(0.0, abs=1e-12)

    cfg = sa.SAInstrumentSettings(
        start_hz=0.0, stop_hz=4.0e6, points=401, rbw_hz=3.0e4,
        vbw_hz=300.0, gain_convention="open_circuit", detector_bandwidth_hz=4.0e6,
    )
    tp = sa.generate_three_power_cases(
        5e-4, 5e-4, electronic_dark_psd_a2_per_hz=1e-23,
        fractional_rin_per_hz=0.0, rin_mode="common_mode",
    )
    fit = sa.three_power_integrated_pw(tp, cfg, 1.5e5, 0.58)
    assert fit["fit_intercept_pw"] == pytest.approx(
        fit["electronic_intercept_pw"], rel=1e-9, abs=1e-12)


def test_dsa875_band_floor_exact_step_integration_and_flat_override():
    """Exact unsmoothed step integral for DSA875 bands; typed value stays flat."""
    dark_only = sa.compute_reference_budget(
        sa.ArmOperatingState("probe", 0.0),
        sa.ArmOperatingState("conjugate", 0.0),
        electronic_dark_psd_a2_per_hz=0.0,
    )
    rbw = 3.0e4
    cfg = sa.SAInstrumentSettings(
        start_hz=2.0e4, stop_hz=1.2e7, points=1199, rbw_hz=rbw,
        gain_convention="open_circuit", detector_bandwidth_hz=None,
        sa_danl_dbm_per_hz=None, sa_floor_bands=sa.DSA875_DANL_BANDS_DBM_PER_HZ,
        min_valid_rf_hz=sa.DSA875_MIN_RF_HZ,
    )
    ev = sa.evaluate_bench_spectrum(dark_only, cfg, include_single_arms=False)
    # 50 kHz: inside 9-100 kHz (-120 dBm/Hz) -> -120 + 10*log10(30000) = -75.22879 dBm
    assert sa.marker_readout(ev, 5.0e4)["dark_level"] == pytest.approx(
        -120.0 + 10.0 * math.log10(rbw), abs=0.001)
    # 100 kHz: exact boundary [85 kHz, 115 kHz], half -120 and half -138 (no smoothing)
    p_100k = 0.5 * rbw * 1e-3 * (10.0 ** (-12.0) + 10.0 ** (-13.8))
    assert sa.marker_readout(ev, 1.0e5)["dark_level"] == pytest.approx(
        10.0 * math.log10(p_100k / 1e-3), abs=0.001)
    # 1 MHz: inside 0.1-5 MHz (-138 dBm/Hz) -> -93.22879 dBm
    assert sa.marker_readout(ev, 1.0e6)["dark_level"] == pytest.approx(
        -138.0 + 10.0 * math.log10(rbw), abs=0.001)
    # 10 MHz: inside 5 MHz-1.5 GHz (-144 dBm/Hz) -> -99.22879 dBm
    assert sa.marker_readout(ev, 1.0e7)["dark_level"] == pytest.approx(
        -144.0 + 10.0 * math.log10(rbw), abs=0.001)

    # Typed flat override stays flat across all bands
    cfg_flat = sa.SAInstrumentSettings(
        start_hz=2.0e4, stop_hz=1.2e7, points=1199, rbw_hz=rbw,
        gain_convention="open_circuit", detector_bandwidth_hz=None,
        sa_danl_dbm_per_hz=-140.0, sa_floor_bands=sa.DSA875_DANL_BANDS_DBM_PER_HZ,
        min_valid_rf_hz=sa.DSA875_MIN_RF_HZ,
    )
    ev_flat = sa.evaluate_bench_spectrum(dark_only, cfg_flat, include_single_arms=False)
    expected_flat = -140.0 + 10.0 * math.log10(rbw)
    for freq in (5.0e4, 1.0e6, 1.0e7):
        assert sa.marker_readout(ev_flat, freq)["dark_level"] == pytest.approx(
            expected_flat, abs=0.001)


def test_sim_220uw_exact_closed_form_arithmetic_pin():
    """Exact closed-form Sim 220 uW pin (computed inline, not read from module)."""
    from gabes import detection as gd

    # Independent physical constants (SI exact 2019 redefinition)
    h_j_s = 6.62607015e-34
    c_m_s = 299792458.0
    e_c = 1.602176634e-19
    qe = 0.9
    wavelength_m = 795e-9
    p_total_w = 111e-6 + 109e-6
    z_high_z = 1.0e5
    r_out = 50.0
    r_load = 50.0
    z_eff = z_high_z * r_load / (r_out + r_load)
    f_c = 4.0e6
    rbw = 3.0e4

    resp_indep = qe * e_c * wavelength_m / (h_j_s * c_m_s)
    psd_0_w_per_hz = (2.0 * e_c * (resp_indep * p_total_w)) * (z_eff ** 2) / r_load

    def closed_form_dbm(center_hz: float) -> float:
        half = 0.5 * rbw
        eff_bw = f_c * (
            math.atan((center_hz + half) / f_c)
            - math.atan((center_hz - half) / f_c)
        )
        return 10.0 * math.log10((psd_0_w_per_hz * eff_bw) / 1e-3)

    resp = gd.photodiode_responsivity_a_per_w(qe, wavelength_m)
    budget = sa.compute_reference_budget(
        sa.ArmOperatingState("probe", resp * 111e-6),
        sa.ArmOperatingState("conjugate", resp * 109e-6),
        electronic_dark_psd_a2_per_hz=0.0,
    )

    # Exact 150 kHz bin (0-4 MHz / 401 pts -> 10 kHz step)
    bench_exact = BenchSpectrumAnalyzer(
        start_hz=0.0, stop_hz=4.0e6, points=401,
        rbw_hz=rbw, vbw_hz=300.0, gain_convention="open_circuit",
        sa_danl_dbm_per_hz=None, sa_floor_bands=None,
    )
    ev_exact = bench_exact.evaluate(budget, include_sample=False)
    mk_exact = sa.marker_readout(ev_exact, 1.5e5)
    assert mk_exact["rf_hz"] == pytest.approx(1.5e5, abs=1e-9)
    assert mk_exact["shot_level"] == pytest.approx(closed_form_dbm(1.5e5), abs=1e-3)
    assert mk_exact["shot_level"] == pytest.approx(-72.151, abs=1e-3)

    # Default bench grid (0-4 MHz / 601 pts -> marker lands on 146.67 kHz bin)
    bench_def = BenchSpectrumAnalyzer()
    ev_def = bench_def.evaluate(budget, include_sample=False)
    mk_def = sa.marker_readout(ev_def, 1.5e5)
    bin_hz = 4.0e6 * 22.0 / 600.0
    assert mk_def["rf_hz"] == pytest.approx(bin_hz, abs=1e-9)
    assert mk_def["shot_level"] == pytest.approx(closed_form_dbm(bin_hz), abs=1e-3)
    assert mk_def["shot_level"] == pytest.approx(-72.1509, abs=1e-3)


def test_bench_mask_boundary_for_partly_covered_rbw_window():
    """Bins whose RBW window starts below min_valid_rf_hz are masked everywhere."""
    import json
    from gabes import detection as gd
    from sabes.session_export import sa_bench_export_json

    resp = gd.photodiode_responsivity_a_per_w(0.9, 795e-9)
    budget = sa.compute_reference_budget(
        sa.ArmOperatingState("probe", resp * 111e-6),
        sa.ArmOperatingState("conjugate", resp * 109e-6),
        electronic_dark_psd_a2_per_hz=0.0,
        background=sa.OpticalBackgroundSpec(aggregate_leakage_current_a=resp * 1e-6),
    )
    bench = BenchSpectrumAnalyzer()
    ev = bench.evaluate(budget, include_single_arms=True, include_sample=True, seed=3)

    # Default 0-4 MHz / 601 pts / 30 kHz: idx 0, 1, 2, 3 (20 kHz, window 5-35 kHz) masked.
    assert list(np.flatnonzero(~ev.shot_record.valid_mask)) == [0, 1, 2, 3]
    assert ev.rf_hz[3] == pytest.approx(20.0e3, abs=1e-6)
    assert ev.shot_record.valid_mask[4]
    assert not any("masked" in w.lower() for w in ev.warnings)

    # Index 3 masked across every trace, clearance, sampled trace, marker, and JSON export.
    for key in ("shot_reference", "shot_only", "light_on_total", "pump_background_total"):
        assert np.isnan(ev.shot_record.integrated_power_w[key][3])
    assert np.isnan(ev.dark_record.integrated_power_w["dark_floor"][3])
    assert np.isnan(ev.probe_shot_record.integrated_power_w["probe_shot"][3])
    assert np.isnan(ev.conjugate_shot_record.integrated_power_w["conjugate_shot"][3])
    assert np.isnan(ev.clearance_db[3])
    assert np.isnan(ev.sampled_shot_w[3])
    assert np.isnan(ev.sampled_dark_w[3])
    assert np.isnan(ev.sampled_pump_w[3])

    mk20 = sa.marker_readout(ev, 20.0e3)
    assert mk20["index"] == 3
    assert mk20["valid"] is False
    for key in ("sql_total_level", "shot_level", "dark_level",
                "probe_shot_level", "conjugate_shot_level", "clearance_db"):
        assert mk20[key] is None

    exported = json.loads(sa_bench_export_json(ev, 20.0e3))
    assert exported["marker"]["valid"] is False
    for key in ("shot_reference", "shot_only", "light_on_total", "pump_background_total"):
        assert exported["shot_record"]["integrated_power_w"][key][3] is None
    assert exported["dark_record"]["integrated_power_w"]["dark_floor"][3] is None
    assert exported["probe_shot_record"]["integrated_power_w"]["probe_shot"][3] is None
    assert exported["conjugate_shot_record"]["integrated_power_w"]["conjugate_shot"][3] is None

    # 150 kHz marker (146.67 kHz bin) is unchanged by the mask fix.
    budget_noleak = sa.compute_reference_budget(
        sa.ArmOperatingState("probe", resp * 111e-6),
        sa.ArmOperatingState("conjugate", resp * 109e-6),
        electronic_dark_psd_a2_per_hz=0.0,
    )
    ev_noleak = bench.evaluate(budget_noleak, include_sample=False)
    mk150 = sa.marker_readout(ev_noleak, 1.5e5)
    assert mk150["valid"] is True
    assert mk150["shot_level"] == pytest.approx(-72.15087949144149, abs=1e-9)

    # Exact boundary: window starting exactly at 9 kHz (24.0 kHz at 30 kHz RBW) stays valid;
    # window starting at 8.9 kHz (23.9 kHz) is masked.
    dark_only = sa.compute_reference_budget(
        sa.ArmOperatingState("probe", 0.0),
        sa.ArmOperatingState("conjugate", 0.0),
        electronic_dark_psd_a2_per_hz=0.0,
    )
    cfg_boundary = sa.SAInstrumentSettings(
        start_hz=23.9e3, stop_hz=24.0e3, points=2, rbw_hz=3.0e4,
        gain_convention="open_circuit", detector_bandwidth_hz=None,
        sa_danl_dbm_per_hz=None, sa_floor_bands=sa.DSA875_DANL_BANDS_DBM_PER_HZ,
        min_valid_rf_hz=sa.DSA875_MIN_RF_HZ,
    )
    ev_b = sa.evaluate_bench_spectrum(dark_only, cfg_boundary, include_single_arms=False)
    assert not ev_b.shot_record.valid_mask[0]  # 23.9 kHz -> window [8.9, 38.9] kHz
    assert ev_b.shot_record.valid_mask[1]      # 24.0 kHz -> window [9.0, 39.0] kHz
    assert np.isnan(ev_b.dark_record.integrated_power_w["dark_floor"][0])
    assert sa.marker_readout(ev_b, 23.9e3)["valid"] is False
    mk24 = sa.marker_readout(ev_b, 24.0e3)
    assert mk24["valid"] is True
    assert mk24["dark_level"] == pytest.approx(-120.0 + 10.0 * math.log10(3.0e4), abs=1e-6)
