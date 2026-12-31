"""Limits of the SABES balanced detector against gain, power and imbalance (BD05)."""
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from gabes import detection as D
from gabes import spectrum_analyzer as sa
from sabes import balanced_detector as B
from sabes.detection import DetectionSettings

REFERENCE = json.loads((Path(__file__).parents[1]/"references"/"balanced_detectors"
                        / "reference_values.json").read_text(encoding="utf-8"))
SIM = (111e-6, 109e-6)          # Sim 2025, W, taken at the photodiode window


def exact(value):
    return pytest.approx(value, rel=1e-12, abs=0)


def detector(gain=1e5, **changes):
    return B.BalancedPhotodetector.from_calibration(
        detection=DetectionSettings(bpd_gain_v_per_a=gain), **changes)


def limit(limits, name):
    return next(item for item in limits if item.name == name)


def test_c13_the_output_swing_comes_before_the_photodiode_saturates():
    own = detector()
    # All light on one diode is all imbalance: 46 uA, 79 uW.
    swing = limit(own.limits((1e-6, 0.0), noise_peak_factor=0.0), "RF output swing")
    assert swing.scale*1e-6 == exact(REFERENCE["gain_limits"][2]["max_imbalance_w"])
    assert swing.scale*1e-6*0.58 == pytest.approx(46e-6, rel=1e-9)
    # Hamamatsu P_sat = (V_Bi + V_R)/(R_S S) for 1 to 20 V and 10 to 1000 ohm lies above it.
    lowest = min(volts/(ohm*0.58) for volts in (1.0, 20.0) for ohm in (10.0, 1000.0))
    assert lowest > 20*swing.scale*1e-6
    # That is the saturation itself. A loss of 1 % of the signal comes at P_sat/200 for n = 1,
    # so a declared law can still be the first limit; the map then says so.
    law = B.Compression(lowest)
    assert law.power_limit_w == exact(lowest/200)
    assert replace(own, compression=law).limits((1e-6, 0.0))[0].name == "probe compression"


def test_c15_power_window_and_first_limit_of_every_gain():
    windows = B.gain_map(detector(data_sheet_noise=True), SIM, noise_peak_factor=0.0)
    today = B.gain_map(detector(), SIM, noise_peak_factor=0.0)
    for window, old, row in zip(windows, today, REFERENCE["gain_limits"], strict=True):
        assert window.gain_v_per_a == row["gain_v_per_a"]
        # The reference holds a flat noise; at 1e5 the noise at 1 MHz is A + B (1 MHz)^2.
        own = detector(window.gain_v_per_a, data_sheet_noise=True)
        shape = own.dark_psd([1e6])[0]/own.amplifier_noise_a_per_rthz**2
        assert window.floor_w == exact(row["power_for_10db_clearance_w"]*shape)
        assert (shape == 1.0) == (window.gain_v_per_a != 1e5)
        assert old.floor_w/window.floor_w == exact((0.58/0.53)**2)
        swing = limit(window.limits, "RF output swing")
        assert swing.value == pytest.approx(row["dc_output_v_at_sim2025"], rel=1e-9)
        assert swing.scale*(SIM[0]-SIM[1]) == pytest.approx(row["max_imbalance_w"], rel=1e-9)
    # At the published 111 and 109 uW the Monitor stops the low gains, the swing the high ones.
    assert [w.first_limit.name for w in windows] == ["probe Monitor output"]*3+["RF output swing"]*2
    # 1e7 V/A is beyond its swing at the published powers, before any squeezing is read.
    assert [w.first_limit.exceeded for w in windows] == [False]*4+[True]
    # Only 1e5 is usable at 1 MHz; 1e6 joins below its 0.3 MHz corner.
    assert [w.is_open for w in windows] == [False, False, True, False, False]
    slow = B.gain_map(detector(), SIM, analysis_frequency_hz=5e4)
    assert [w.is_open for w in slow] == [False, False, True, True, True]
    assert [w.floor_w < 220e-6 < w.ceiling_w for w in slow] == [False, False, True, True, False]


def test_c16_monitor_and_damage_do_not_depend_on_the_gain():
    for gain in B.GAIN_SETTINGS:
        limits = detector(gain).limits((1e-4, 1e-4))
        monitor = limit(limits, "probe Monitor output")
        assert monitor.scale*1e-4 == exact(REFERENCE["monitor_limit_w_per_arm"])
        assert limit(limits, "conjugate damage").scale*1e-4 == exact(20e-3)


def test_c22_compression_stops_the_readout_and_never_bends_it():
    declared = B.Compression(10e-3, exponent=1.0, signal_loss_limit=0.02)
    own, plain = replace(detector(), compression=declared), detector()
    rf = [5e5, 1e6]
    below, above = (99e-6, 90e-6), (101e-6, 90e-6)
    got, expected = own.detector_response(rf, powers_w=below), plain.detector_response(rf)
    for name in ("transmissions", "current_response", "electronics_difference_psd_A2_Hz"):
        assert getattr(got, name).tobytes() == getattr(expected, name).tobytes()
    assert not own.compressed(below) and own.compressed(above)
    with pytest.raises(B.NotAvailable, match="compressed"):
        own.detector_response(rf, powers_w=above)
    with pytest.raises(B.NotAvailable, match="needs the power"):
        own.detector_response(rf)
    # C01 in the limit: (n + 1)(P/P_s)^n reaches the accepted loss at the stated power.
    for n in (1.0, 2.0):
        law = replace(declared, exponent=n)
        assert law.signal_loss(law.power_limit_w) == exact(0.02)
        assert D.photodiode_compression(law.power_limit_w, 10e-3, n)[0] == exact(0.02/(n+1))
        found = limit(replace(own, compression=law).limits(below), "probe compression")
        assert found.scale*below[0] == exact(law.power_limit_w)


@pytest.mark.parametrize("powers", [SIM, (3e-4, 1e-4), (2e-4, 2e-4), (0.0, 5e-5)])
def test_the_swing_scale_solves_its_own_condition(powers):
    for own in (detector(), detector(1e7), detector(stage=B.AmplifierStage(9e6, 2.7, 3e-24, 2e-37)),
                detector(dc_coupled=False)):
        scale = limit(own.limits(powers), "RF output swing").scale
        at = limit(own.limits([scale*p for p in powers]), "RF output swing")
        assert at.value == pytest.approx(at.maximum, rel=1e-9)
        assert at.scale == pytest.approx(1.0, rel=1e-9)


def test_an_ac_coupled_output_carries_no_steady_difference():
    dc, ac = (limit(detector(dc_coupled=flag).limits((3e-4, 1e-4)), "RF output swing")
              for flag in (True, False))
    assert dc.value-ac.value == exact(2e-4*0.58*1e5)
    assert ac.scale > 100*dc.scale


def test_the_shared_checks_and_their_wording_agree_with_the_map():
    """The warnings of the readout come from gabes.spectrum_analyzer; the map uses its limits."""
    own = detector()
    for powers in ((3e-4, 1e-4), (1e-3, 1e-3), SIM):
        currents, limits = own.currents_a(powers), own.limits(powers, noise_peak_factor=0.0)
        rf, *_, text = sa.check_rf_saturation(
            *currents, transimpedance_v_per_a=1e5, balanced=True, max_swing_v=own.setting.rf_swing_v)
        assert rf == limit(limits, "RF output swing").exceeded
        assert (text is not None) == rf
        assert sa.check_monitor_saturation("probe", currents[0])[0] == limit(
            limits, "probe Monitor output").exceeded


def test_the_spot_brings_its_density_limit():
    spot = B.DiodeArm(spot_radius_m=50e-6)
    limits = detector(probe=spot, conjugate=spot).limits(SIM)
    found = limit(limits, "probe power density")
    assert found.value == exact(2*111e-6/(math.pi*50e-6**2)/1e4)
    assert found.maximum == 4.0 and limits[0].scale <= found.scale
    assert not any("density" in item.name for item in detector().limits(SIM))


def test_the_slew_rate_waits_for_a_value():
    assert not any(item.name == "slew rate" for item in detector().limits(SIM))
    found = limit(detector(slew_rate_v_per_s=2e7).limits(SIM), "slew rate")
    noise = 5.0*detector().output_noise_rms_v(SIM)
    assert found.value == exact(2*math.pi*4e6*noise)


def test_a_window_outside_a_measured_band_stays_closed():
    measured = B.MeasuredDetector(1e5, "synthetic", B.SpectrumTable((1e5, 1e6), (4e-14, 5e-14)))
    window = detector(measured=measured).power_window(SIM, analysis_frequency_hz=2e6)
    assert np.isnan(window.floor_w) and not window.is_open


def test_limits_need_light():
    for bad in ((0.0, 0.0), (1e-4,), (-1e-4, 1e-4), (np.nan, 1e-4)):
        with pytest.raises(ValueError):
            detector().limits(bad)
