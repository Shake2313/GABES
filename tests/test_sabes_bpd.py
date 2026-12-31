"""The SABES balanced detector: sources of each quantity and the readout law (BD04).

C numbers: docs/sabes_bpd/design.md section 4. Values from
``references/balanced_detectors/reference_values.json`` were calculated without this code.
"""
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from gabes import detection as D
from gabes.quantum.readout import DetectorResponse
from sabes import balanced_detector as B
from sabes import detection
from sabes.beamline import SetupSettings, build_source_chain
from sabes.calibration import default_calibration

REFERENCE = json.loads((Path(__file__).parents[1]/"references"/"balanced_detectors"
                        / "reference_values.json").read_text(encoding="utf-8"))
SIM = (111e-6, 109e-6)          # Sim 2025, W, taken at the photodiode window
RF = np.array([2e5, 1e6, 3e6])


def exact(value):
    return pytest.approx(value, rel=1e-12, abs=0)


def rows(name):
    return {row["id"]: row for row in REFERENCE[name]}


def detector(**changes):
    return B.BalancedPhotodetector.from_calibration(**changes)


def twin_ratio(gain, efficiencies, *, response=(1.0, 1.0), balance=1.0):
    """The official readout law for ideal twin beams with a bright probe seed."""
    ch, sh = math.sqrt(gain), math.sqrt(gain-1)
    # Rows a_p(W), a_c(W), a_p^dagger(-W), a_c^dagger(-W) from two vacuum inputs.
    transfer = np.array([[ch, 0, 0, sh], [0, ch, sh, 0], [0, sh, ch, 0], [sh, 0, 0, ch]])
    excess = D.excess_covariance(0.5*transfer@transfer.T)
    weights = D.intensity_difference_weights((ch, sh), response, balance)
    return float(D.squeezing_ratio(excess, weights, np.tile(efficiencies, 2)))


def tables(**changes):
    axis = (1e5, 1e6, 5e6)
    base = dict(gain_v_per_a=1e5, source="synthetic",
                dark_v2_per_hz=B.SpectrumTable(axis, (4e-14, 5e-14, 6e-14)))
    return B.MeasuredDetector(**{**base, **changes})


def test_c02_both_noise_conventions_and_todays_default():
    noise = {row["id"]: row["current_asd_a_per_rthz"] for row in REFERENCE["amplifier_current_noise"]}
    today, sheet = detector(), detector(data_sheet_noise=True)
    c = default_calibration().value
    assert today.amplifier_noise_a_per_rthz == c("pd_responsivity_a_per_w")*c("bpd_nep_w_per_rthz")
    assert today.amplifier_noise_a_per_rthz == exact(noise["nep_times_0.58"])
    assert sheet.amplifier_noise_a_per_rthz == exact(noise["nep_times_0.53"])
    assert 20*math.log10(today.amplifier_noise_a_per_rthz/sheet.amplifier_noise_a_per_rthz) == \
        pytest.approx(0.783, abs=5e-4)
    # The convention touches the electronics and nothing else.
    assert sheet.efficiencies == today.efficiencies


def test_datasheet_route_gives_the_numbers_of_the_sabes_readout():
    calibration, settings = default_calibration(), SetupSettings()
    for changes in ({}, {"qe_pct_override": 95.0, "pd_defocus_mm": 1.0}):
        settings_d = detection.DetectionSettings(**changes)
        chain = build_source_chain(settings, calibration)
        geometry = detection.geometry(chain, settings, settings_d, calibration)
        readout = detection.readout(geometry, chain, (14.0, 13.0), settings, settings_d, calibration)
        own = B.BalancedPhotodetector.from_calibration(calibration, settings_d, geometry)
        powers = [arm.power_w for arm in readout.arms]
        # The readout judges the electronics at the analysis frequency, 1 MHz.
        at = B.ANALYSIS_FREQUENCY_HZ
        assert own.electronic_noise_a_per_rthz(at) == readout.electronic_noise_a_per_rthz
        assert own.shot_psd([at], powers)[0] == exact(readout.shot_noise_a_per_rthz**2)
        assert own.clearance_db([at], powers)[0] == exact(readout.clearance_db)
        assert own.efficiencies == (exact(geometry.qe_pct/100),)*2
        assert own.routes["responsivity"] == ("declared" if changes else "datasheet")


def test_the_gain_of_the_settings_selects_the_row():
    for gain, row in B.GAIN_SETTINGS.items():
        got = detector(detection=detection.DetectionSettings(bpd_gain_v_per_a=gain))
        # At 1e5 the calibration holds the same numbers and the noise corner of its fit.
        corner = default_calibration().value("bpd_dark_noise_corner_hz") if gain == 1e5 else None
        assert got.setting == replace(row, dark_corner_hz=corner)
        limits = rows("gain_limits")[f"gain_{gain:.0e}"]
        assert (row.bandwidth_hz, row.rf_swing_v) == (limits["bandwidth_hz"], limits["swing_v"])
    with pytest.raises(ValueError, match="1e3"):
        detector(detection=detection.DetectionSettings(bpd_gain_v_per_a=3e5))
    # A calibration describes its own gain; the other positions stay with the data sheet.
    calibration = default_calibration().with_value("bpd_nep_w_per_rthz", 5e-12)
    assert B.gain_setting(1e5, calibration).nep_w_per_rthz == 5e-12
    assert B.gain_setting(1e6, calibration).nep_w_per_rthz == 1.1e-12


def test_c06_unequal_efficiencies_follow_jasperse_2011():
    for row in REFERENCE["jasperse_eq5"]:
        assert twin_ratio(row["gain"], (row["eta_probe"], row["eta_conjugate"])) == pytest.approx(
            row["noise_figure"], abs=3e-14)


def test_c07_a_response_mismatch_is_a_weight_and_an_efficiency_mismatch_is_a_loss():
    jasperse = rows("jasperse_eq5")
    base = (0.9, 0.9)
    up = twin_ratio(15, base, response=(1, 1.05))
    assert up == twin_ratio(15, base, balance=1.05) == pytest.approx(0.118186298669, abs=1e-12)
    better = twin_ratio(15, (0.9, 0.9*1.05))
    assert better == pytest.approx(jasperse["G15_0.9_0.9450000000000001"]["noise_figure"], abs=1e-13)
    assert better < up
    for factor, expected, other in ((1/1.05, 0.2057, "G15_0.9_0.8571428571428571"),
                                    (0.95, 0.2112, "G15_0.9_0.855")):
        down = twin_ratio(15, base, response=(1, factor))
        assert down == pytest.approx(expected, abs=5e-5)
        lossy = twin_ratio(15, (0.9, 0.9*factor))
        assert lossy == pytest.approx(jasperse[other]["noise_figure"], abs=1e-13)
        assert lossy > down


def test_c08_the_two_best_weights_of_ideal_twin_beams():
    for row in REFERENCE["weight_optimum"]:
        gain, ideal = row["gain"], (1.0, 1.0)
        assert twin_ratio(gain, ideal) == pytest.approx(row["S_unit_weight"], abs=1e-13)
        assert twin_ratio(gain, ideal, balance=row["variance_weight"]) == pytest.approx(
            row["S_at_variance_weight"], abs=1e-13)
        best = row["squeezing_weight"]
        assert twin_ratio(gain, ideal, balance=best) == pytest.approx(row["minimum_S"], abs=1e-13)
        for step in (-1e-3, 1e-3):
            assert twin_ratio(gain, ideal, balance=best+step) > row["minimum_S"]
        # Absolute noise of the difference: the ratio times the weighted shot noise.
        noise = lambda g: twin_ratio(gain, ideal, balance=g)*(gain+g*g*(gain-1))  # noqa: E731
        weight = row["variance_weight"]
        assert noise(weight) == pytest.approx(
            row["minimum_difference_variance_over_unit_weight"]*noise(1.0), rel=1e-12)
        assert min(noise(weight-1e-3), noise(weight+1e-3)) > noise(weight)


def test_c11_the_amplifier_transfer_leaves_the_ratio_to_shot_noise_alone():
    stage = B.AmplifierStage(4e6, 0.7)
    flat, peaked = detector(), detector(stage=stage)
    first, second = (d.detector_response(RF) for d in (flat, peaked))
    assert first.current_response.tobytes() == second.current_response.tobytes()
    assert first.transmissions.tobytes() == second.transmissions.tobytes()
    assert (peaked.power_gain(RF) != flat.power_gain(RF)).all()


def test_c18_every_quantity_names_its_own_source():
    assert set(detector().routes.values()) == {"datasheet"} and detector().route_label == "datasheet"
    dark = detector(measured=tables())
    assert {k for k, v in dark.routes.items() if v != "datasheet"} == {"electronics"}
    assert dark.route_label == "measured + datasheet"
    stage = detector(stage=B.AmplifierStage(9e6, 2.7))
    assert {k for k, v in stage.routes.items() if v == "declared"} == {"transfer"}
    noisy = detector(stage=B.AmplifierStage(9e6, 2.7, 3e-24, 2e-37))
    assert noisy.routes["electronics"] == "declared"
    timed = detector(conjugate=B.DiodeArm(time_constant_s=1e-9))
    assert (timed.routes["arm magnitude"], timed.routes["arm phase"]) == ("declared",)*2
    own = detector(probe=B.DiodeArm(responsivity_a_per_w=0.6))
    assert own.routes["responsivity"] == "declared"
    axis = (1e5, 5e6)
    full = replace(noisy, measured=tables(
        probe_v2_per_a2=B.SpectrumTable(axis, (1e10, 1e10)),
        conjugate_v2_per_a2=B.SpectrumTable(axis, (0.9e10, 0.9e10)),
        phase_rad=B.SpectrumTable(axis, (0.0, 0.02)), responsivities_a_per_w=(0.57, 0.56)))
    assert full.route_label == "measured"
    assert full.detector_response(RF).source == "SABES balanced detector: measured"


def test_c20_a_measured_table_ends_where_the_bench_ended():
    own = detector(measured=tables())
    assert own.dark_psd([2e5, 1e6]) == pytest.approx(
        np.array([4e-14+1e-14/9, 5e-14])/own.power_gain([2e5, 1e6]), rel=1e-12)
    assert np.isnan(own.dark_psd([5e4, 6e6])).all()
    with pytest.raises(B.NotAvailable, match="outside"):
        own.detector_response([1e6, 6e6])
    # The other quantities still answer there.
    assert np.isfinite(own.power_gain([5e4, 6e6])).all()
    with pytest.raises(ValueError, match="another gain"):
        detector(detection=detection.DetectionSettings(bpd_gain_v_per_a=1e6), measured=tables())
    assert own.at_gain(1e6).measured is None


def test_c21_the_datasheet_voltage_noise_is_reported_beside_the_flat_value():
    own = detector(data_sheet_noise=True)
    flat = math.sqrt(own.amplifier_noise_a_per_rthz**2*own._band_v2_hz)
    assert flat == exact(REFERENCE["dark_rms_bound"]["one_pole_4MHz_rms_v"])
    # The limit map uses the stated 1.0 mV. A gain without a noise corner stays flat.
    assert own.output_noise_rms_v((0.0, 0.0)) == exact(REFERENCE["dark_rms_bound"]["datasheet_rms_v"])
    assert len(set(own.at_gain(1e6).dark_psd(RF).tolist())) == 1


def test_the_band_figure_is_kept_when_the_noise_corner_spreads_it():
    """At 1e5 the NEP is the integrated output noise of DC to 4 MHz; A + B f^2 keeps it."""
    own = detector()
    white, quadratic = own.amplifier_noise_coefficients
    assert quadratic == exact(white/default_calibration().value("bpd_dark_noise_corner_hz")**2)
    f = np.linspace(0.0, own.setting.bandwidth_hz, 200001)
    pole = own.power_gain(f)
    band = np.trapezoid(pole*own.dark_psd(f), f)/np.trapezoid(pole, f)
    assert band == pytest.approx(own.amplifier_noise_a_per_rthz**2, rel=1e-9, abs=0)
    assert own.dark_psd([0.0])[0] == exact(white)
    assert np.all(np.diff(own.dark_psd(RF)) > 0.0)


def test_a_loss_enters_the_efficiency_once_and_nothing_enters_twice():
    own = detector()
    response = own.detector_response(RF, upstream_transmissions=(0.95, 0.9))
    assert isinstance(response, DetectorResponse) and response.balance == 1.0
    assert response.transmissions.tolist() == [own.efficiencies[0]*0.95, own.efficiencies[1]*0.9]
    # Light beside the active area is lost; an overfilled diode keeps 1 - exp(-2 a^2/w^2).
    wide = detector(probe=B.DiodeArm(spot_radius_m=0.75e-3))
    assert wide.efficiencies[0]/wide.efficiencies[1] == exact(1-math.exp(-2))
    assert np.array_equal(wide.arm_response(RF), np.ones((3, 2)))
    # A measured responsivity was found with the light on the diode already.
    measured = replace(wide, measured=tables(responsivities_a_per_w=(0.5, 0.58)))
    assert measured.responsivities_a_per_w == (0.5, 0.58)


def test_a_responsivity_already_contains_the_reflection():
    inside = B.DiodeArm(internal_quantum_efficiency=0.95, reflectance=0.04)
    ideal = D.photodiode_responsivity_a_per_w(1.0, B.WAVELENGTH_M)
    assert detector(probe=inside).responsivities_a_per_w[0] == exact(0.95*0.96*ideal)
    for bad in (dict(reflectance=0.04), dict(responsivity_a_per_w=0.58, reflectance=0.04),
                dict(responsivity_a_per_w=0.58, internal_quantum_efficiency=0.9)):
        with pytest.raises(ValueError):
            B.DiodeArm(**bad)


def test_components_give_the_stage_and_its_noise():
    stage = B.AmplifierStage.from_components(
        1e5, 1e9, 18e-12, 0.35e-12, current_noise_a_per_rthz=1.7e-12, voltage_noise_v_per_rthz=4e-9)
    natural, damping = D.transimpedance_parameters(1e5, 1e9, 18e-12, 0.35e-12)
    assert (stage.natural_frequency_hz, stage.damping) == (natural, damping)
    own = detector(stage=stage)
    dark = own.dark_psd(np.array([0.0, 2e6]))
    assert dark[1]-dark[0] == pytest.approx((2*math.pi*18.35e-12*4e-9*2e6)**2, rel=1e-9)
    # Without the noise of the amplifier the electronics stay with the data sheet.
    open_stage = B.AmplifierStage.from_components(1e5, 1e9, 18e-12, 0.35e-12)
    assert detector(stage=open_stage).routes["electronics"] == "datasheet"
    assert own.corner_hz == D.transimpedance_figures(natural, damping)[0]


def test_measured_arms_keep_only_what_the_bench_can_see():
    """|Z h_j|^2 is exact on both arms although Z and h_p are not known apart."""
    truth = detector(stage=B.AmplifierStage(9e6, 2.7),
                     probe=B.DiodeArm(time_constant_s=2e-9), conjugate=B.DiodeArm(delay_s=1e-9))
    axis = np.linspace(1e5, 5e6, 50)
    seen = truth.power_gain(axis)[:, None]*np.abs(truth.arm_response(axis))**2
    ratio = truth.arm_response(axis)[:, 1]/truth.arm_response(axis)[:, 0]
    own = detector(measured=B.MeasuredDetector(
        1e5, "synthetic", truth_dark := B.SpectrumTable(axis, truth.dark_psd(axis)*truth.power_gain(axis)),
        B.SpectrumTable(axis, seen[:, 0]), B.SpectrumTable(axis, seen[:, 1]),
        B.SpectrumTable(axis, np.angle(ratio))))
    assert truth_dark is own.measured.dark_v2_per_hz
    got = own.power_gain(axis)[:, None]*np.abs(own.arm_response(axis))**2
    assert got == pytest.approx(seen, rel=1e-12)
    # Clearance, rejection and squeezing depend on the products only.
    assert own.clearance_db(axis, SIM) == pytest.approx(truth.clearance_db(axis, SIM), abs=1e-10)
    currents = truth.currents_a(SIM)
    assert D.common_mode_rejection(own.arm_response(axis), currents) == pytest.approx(
        D.common_mode_rejection(truth.arm_response(axis), currents), rel=1e-9)
