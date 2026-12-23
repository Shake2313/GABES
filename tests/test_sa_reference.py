"""SA02 tests: shot reference, bypass attenuation, overload, backgrounds, 3 power cases."""
from __future__ import annotations

import math

import pytest

from gabes import detection as gabes_det
from gabes import spectrum_analyzer as sa
from sabes import bridge
from sabes import detection as sabes_det
from sabes.beamline import SetupSettings, build_source_chain
from sabes.calibration import default_calibration

# Independent CODATA elementary charge for Poisson shot check
_E_CHARGE = 1.602176634e-19


def test_shot_noise_psd_for_1ma_matches_independent_poisson_value():
    expected = 2.0 * _E_CHARGE * 1.0e-3  # 3.204353268e-22 A^2/Hz
    assert expected == pytest.approx(3.204353268e-22, rel=1e-12)
    actual = gabes_det.weighted_shot_noise_current_psd(1.0e-3, 0.0)
    assert actual == pytest.approx(expected, rel=1e-12)
    budget = sa.compute_reference_budget(
        sa.ArmOperatingState("probe", 5.0e-4),
        sa.ArmOperatingState("conjugate", 5.0e-4),
        electronic_dark_psd_a2_per_hz=1.0e-23,
    )
    assert budget.wanted_shot_psd_a2_per_hz == pytest.approx(expected, rel=1e-12)
    assert budget.all_light_shot_psd_a2_per_hz == pytest.approx(expected, rel=1e-12)


def test_same_detector_bypass_attenuation_accepts_2mw_and_refuses_3mw():
    ok = sa.same_detector_bypass_attenuation(1.0e-3, 2.0e-3)
    assert ok.valid is True
    assert ok.transmission == pytest.approx(0.5, rel=1e-12)
    assert ok.attenuation_db == pytest.approx(10.0 * math.log10(2.0), abs=1e-9)

    refused = sa.same_detector_bypass_attenuation(3.0e-3, 2.0e-3)
    assert refused.valid is False
    assert refused.transmission is None
    assert "exceeds" in refused.reason
    with pytest.raises(ValueError, match="exceeds"):
        sa.same_detector_bypass_attenuation(3.0e-3, 2.0e-3, strict=True)


def test_both_arms_dark_gives_no_ratio():
    dark_psd = 1.6e-23
    budget = sa.compute_reference_budget(
        sa.ArmOperatingState("probe", 0.0),
        sa.ArmOperatingState("conjugate", 0.0),
        electronic_dark_psd_a2_per_hz=dark_psd,
    )
    assert budget.all_light_shot_psd_a2_per_hz == 0.0
    assert budget.dark_total_psd_a2_per_hz == pytest.approx(dark_psd, rel=1e-15)
    assert budget.ratio_eligible is False
    assert budget.clearance_db is None
    assert budget.wanted_over_background_db is None
    assert any("dark" in r.lower() for r in budget.reasons)


@pytest.mark.parametrize("overloaded_arm", ["probe", "conjugate"])
def test_overload_on_either_arm_rejects_budget(overloaded_arm):
    p = sa.ArmOperatingState(
        "probe", 5e-4,
        optical_power_w=12e-3 if overloaded_arm == "probe" else 1e-3,
        cw_saturation_w=9e-3,
    )
    c = sa.ArmOperatingState(
        "conjugate", 5e-4,
        optical_power_w=12e-3 if overloaded_arm == "conjugate" else 1e-3,
        cw_saturation_w=9e-3,
    )
    budget = sa.compute_reference_budget(p, c, electronic_dark_psd_a2_per_hz=1e-24)
    assert budget.overloaded is True
    assert budget.valid is False
    assert budget.ratio_eligible is False
    # C1: Computed clearance stays visible alongside the overload warning.
    expected_clr = 10.0 * math.log10((2.0 * _E_CHARGE * 1.0e-3) / 1e-24)
    assert budget.clearance_db == pytest.approx(expected_clr, abs=1e-9)
    assert any(overloaded_arm in r for r in budget.reasons)


def test_independent_leakage_counted_once_and_unequal_weight_refused():
    # Wanted = 0.5 mA total (0.25 + 0.25), leak = 0.5 mA aggregate
    w0 = 2.0 * _E_CHARGE * 0.5e-3
    bg = sa.OpticalBackgroundSpec(aggregate_leakage_current_a=0.5e-3)
    budget = sa.compute_reference_budget(
        sa.ArmOperatingState("probe", 0.25e-3),
        sa.ArmOperatingState("conjugate", 0.25e-3),
        electronic_dark_psd_a2_per_hz=0.1 * w0,
        background=bg,
    )
    assert budget.wanted_shot_psd_a2_per_hz == pytest.approx(w0, rel=1e-12)
    assert budget.leakage_shot_psd_a2_per_hz == pytest.approx(w0, rel=1e-12)
    # Must be 2 * w0, NOT 3 * w0 (never copied per arm!)
    assert budget.all_light_shot_psd_a2_per_hz == pytest.approx(2.0 * w0, rel=1e-12)
    assert budget.clearance_db == pytest.approx(10.0 * math.log10(20.0), abs=1e-9)
    assert budget.wanted_over_background_db == pytest.approx(
        10.0 * math.log10(1.0 / 1.1), abs=1e-9)

    # Unequal weights with unknown leakage split must be refused
    refused = sa.compute_reference_budget(
        sa.ArmOperatingState("probe", 0.25e-3),
        sa.ArmOperatingState("conjugate", 0.25e-3),
        electronic_dark_psd_a2_per_hz=0.1 * w0,
        weight=2.0,
        background=bg,
    )
    assert refused.valid is False
    assert refused.ratio_eligible is False
    assert any("unequal arm weights" in r for r in refused.reasons)


def test_weighted_shot_redistribution_follow_up_identities():
    total = 1.0e-3
    s50_w1 = gabes_det.weighted_shot_noise_current_psd(0.5 * total, 0.5 * total, weight=1.0)
    s80_w1 = gabes_det.weighted_shot_noise_current_psd(0.8 * total, 0.2 * total, weight=1.0)
    assert s80_w1 == pytest.approx(s50_w1, rel=1e-10)

    s50_w2 = gabes_det.weighted_shot_noise_current_psd(0.5 * total, 0.5 * total, weight=2.0)
    s80_w2 = gabes_det.weighted_shot_noise_current_psd(0.8 * total, 0.2 * total, weight=2.0)
    assert s50_w2 / s50_w1 == pytest.approx(2.5, rel=1e-10)
    assert s80_w2 / s80_w1 == pytest.approx(1.6, rel=1e-10)


def test_three_power_cases_doubling_slopes():
    # Pure shot: +3.01030 dB per doubling
    shot_only = sa.generate_three_power_cases(
        5e-4, 5e-4, scales=(0.5, 1.0, 2.0),
        electronic_dark_psd_a2_per_hz=0.0, fractional_rin_per_hz=0.0)
    expected_shot_step = 10.0 * math.log10(2.0)  # 3.01030 dB
    for case in shot_only.power_cases[1:]:
        assert case.shot_step_db == pytest.approx(expected_shot_step, abs=1e-6)
        assert case.total_step_db == pytest.approx(expected_shot_step, abs=1e-6)

    # Pure fixed fractional noise (single arm): +6.02060 dB per doubling
    with_rin = sa.generate_three_power_cases(
        5e-4, 5e-4, scales=(0.5, 1.0, 2.0),
        electronic_dark_psd_a2_per_hz=0.0, fractional_rin_per_hz=1e-10,
        rin_mode="single_arm")
    expected_rin_step = 10.0 * math.log10(4.0)  # 6.02060 dB
    for case in with_rin.power_cases[1:]:
        assert case.rin_step_db == pytest.approx(expected_rin_step, abs=1e-6)
        assert case.shot_step_db == pytest.approx(expected_shot_step, abs=1e-6)

    # C5: Common-mode RIN cancels to exact zero for equal balanced arms
    cm_equal = sa.generate_three_power_cases(
        1e-3, 1e-3, scales=(0.5, 1.0, 2.0),
        electronic_dark_psd_a2_per_hz=0.0, fractional_rin_per_hz=1e-14,
        rin_mode="common_mode")
    assert all(case.rin_psd_a2_per_hz == 0.0 for case in cm_equal.power_cases)


def test_sabes_detection_and_bridge_adapters_leave_solve_key_untouched():
    cal = default_calibration()
    settings = SetupSettings()
    chain = build_source_chain(settings, cal)

    # Default tight-focus geometry exceeds 4 W/cm^2 linearity limit -> flagged overloaded
    # C1: computed clearance stays visible alongside the overload warning.
    det_focused = sabes_det.DetectionSettings(pump_leakage_dbm=-20.0)
    geom_f = sabes_det.geometry(chain, settings, det_focused, cal)
    ro_f = sabes_det.readout(geom_f, chain, (14.0, 13.0), settings, det_focused, cal)
    ref_f = sabes_det.bench_reference_from_readout(
        ro_f, geom_f, det_focused, cal, bypass_available_w=5e-3)
    assert ref_f.overloaded is True
    assert ref_f.valid is False
    assert ref_f.ratio_eligible is False
    assert ref_f.clearance_db is not None and ref_f.clearance_db > 0.0

    # Defocused diode stays inside the linearity limit -> valid budget
    det = sabes_det.DetectionSettings(pump_leakage_dbm=-20.0, pd_defocus_mm=30.0)
    geom = sabes_det.geometry(chain, settings, det, cal)
    ro = sabes_det.readout(geom, chain, (14.0, 13.0), settings, det, cal)

    ref = sabes_det.bench_reference_from_readout(
        ro, geom, det, cal, bypass_available_w=5e-3)
    assert ref.overloaded is False
    assert ref.valid is True
    assert ref.bypass is not None and ref.bypass.valid is True
    leak_w = 1e-3 * 10.0 ** (-20.0 / 10.0)
    expected_leak_psd = 2.0 * _E_CHARGE * geom.responsivity_a_per_w * leak_w
    assert ref.leakage_shot_psd_a2_per_hz == pytest.approx(expected_leak_psd, rel=1e-10)

    # No-solve bridge helper produces dark budget without triggering Bloch solve
    res_no_solve = bridge.run(settings, cal, det, solve=False)
    key_before = bridge.solve_key(res_no_solve.params)
    dark_ref = bridge.sa_bench_reference(res_no_solve, det, cal)
    assert dark_ref.mode == "dark"
    assert dark_ref.ratio_eligible is False
    assert bridge.solve_key(res_no_solve.params) == key_before


def test_budget_three_power_and_bypass_use_shared_balanced_vs_single_rf_limit():
    # Balanced budget: arms at 200 uA and 154.1 uA (diff 45.9 uA < 46 uA) -> OK
    b_ok = sa.compute_reference_budget(
        sa.ArmOperatingState("probe", 200e-6, optical_power_w=200e-6 / 0.58),
        sa.ArmOperatingState("conjugate", 154.1e-6, optical_power_w=154.1e-6 / 0.58),
        electronic_dark_psd_a2_per_hz=1e-24,
        rf_transimpedance_v_per_a=1e5,
        monitor_gain_v_per_a=sa.PDB450A_MONITOR_GAIN_V_PER_A,
        monitor_max_v=10.0,
    )
    assert b_ok.overloaded is False
    assert b_ok.monitor_overloaded is False

    # Balanced budget: arms at 200 uA and 153.9 uA (diff 46.1 uA > 46 uA) -> overloaded
    b_sat = sa.compute_reference_budget(
        sa.ArmOperatingState("probe", 200e-6, optical_power_w=200e-6 / 0.58),
        sa.ArmOperatingState("conjugate", 153.9e-6, optical_power_w=153.9e-6 / 0.58),
        electronic_dark_psd_a2_per_hz=1e-24,
        rf_transimpedance_v_per_a=1e5,
    )
    assert b_sat.overloaded is True
    assert any("RF output saturation" in r for r in b_sat.reasons)

    # Single-arm local tap at 46.1 uA -> overloaded; 45.9 uA -> OK
    b_tap_ok = sa.compute_reference_budget(
        sa.ArmOperatingState("tap", 45.9e-6, optical_power_w=45.9e-6 / 0.58),
        None,
        mode="local_tap",
        rf_transimpedance_v_per_a=1e5,
    )
    b_tap_sat = sa.compute_reference_budget(
        sa.ArmOperatingState("tap", 46.1e-6, optical_power_w=46.1e-6 / 0.58),
        None,
        mode="local_tap",
        rf_transimpedance_v_per_a=1e5,
    )
    assert b_tap_ok.overloaded is False
    assert b_tap_sat.overloaded is True

    # SQL bypass: balanced (two arms illuminated) has diff 0 -> no RF bypass warning;
    # single-arm bypass carries total current > 46 uA -> RF bypass warning.
    b_bp_bal = sa.compute_reference_budget(
        sa.ArmOperatingState("probe", 30e-6, optical_power_w=30e-6 / 0.58),
        sa.ArmOperatingState("conjugate", 30e-6, optical_power_w=30e-6 / 0.58),
        mode="balanced",
        bypass_available_w=1e-3,
        rf_transimpedance_v_per_a=1e5,
    )
    assert b_bp_bal.bypass.balanced is True
    assert not b_bp_bal.bypass.warnings

    b_bp_single = sa.compute_reference_budget(
        sa.ArmOperatingState("probe", 60e-6, optical_power_w=60e-6 / 0.58),
        sa.ArmOperatingState("conjugate", 0.0, optical_power_w=0.0),
        mode="balanced",
        bypass_available_w=1e-3,
        rf_transimpedance_v_per_a=1e5,
    )
    assert b_bp_single.bypass.balanced is False
    assert any("RF output saturation" in w for w in b_bp_single.bypass.warnings)

    # Three-power test: balanced vs single-arm decided from modelled currents
    tp_bal = sa.generate_three_power_cases(
        30e-6, 30e-6,
        rf_transimpedance_v_per_a=1e5,
        monitor_gain_v_per_a=sa.PDB450A_MONITOR_GAIN_V_PER_A,
        monitor_max_v=10.0,
    )
    assert tp_bal.balanced is True
    assert not any(c.rf_saturated for c in tp_bal.power_cases)

    tp_single = sa.generate_three_power_cases(
        30e-6, 0.0,
        rf_transimpedance_v_per_a=1e5,
    )
    assert tp_single.balanced is False
    # 0.5x = 15 uA (OK), 1x = 30 uA (OK), 2x = 60 uA (saturated!)
    assert [c.rf_saturated for c in tp_single.power_cases] == [False, False, True]
    assert tp_single.warnings
