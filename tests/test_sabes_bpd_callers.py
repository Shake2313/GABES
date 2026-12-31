"""Detector callers behind the shared module (BD07): one product, one unit detector, one knob."""
import re
from pathlib import Path

import numpy as np
import pytest

from gabes import constants, fwm_experiment_noise as fen
from gabes import spectrum_analyzer as sa
from gabes.fwm_quantum import passive_noise as pn
from gabes.quantum.contracts import AnalysisFrequencyAxis
from gabes.quantum.readout import DetectorResponse
from gabes.schemes.fwm.readout import _beta_detector
from sabes import balanced_detector as B
from sabes import detection
from sabes.beamline import SetupSettings, build_source_chain
from sabes.calibration import default_calibration

ROOT = Path(__file__).parents[1]
RF = [1e6, 2e6]
RAW = {"input_seed_power_W": 8e-6, "omega_probe_rad_s": constants.OMEGA_D1}


def _passive():
    drift = np.array([[np.log(0.75)/2, 1.2], [1.2, np.log(0.9)/2]], complex)
    channel = pn.propagate_passive_segments(drift[None], [1.0])[0]
    return {"available": True, "row_index": None, "flux_transfer": channel.transfer[0],
            "noise_greater": channel.noise_greater[0], "noise_lesser": channel.noise_lesser[0]}


def test_the_code_holds_one_product_of_responsivity_and_nep():
    found = []
    for package in ("gabes", "sabes", "gabes_ui"):
        for path in sorted((ROOT/package).rglob("*.py")):
            text = re.sub(r"\s+", " ", path.read_text(encoding="utf-8"))
            found += [path.name for _ in re.finditer(
                r"\* (?:\w+\.)*\w*nep\w*\b|\bnep\w* \*|nep_w_per_rthz\"\) ?\*", text)]
    assert found == ["detection.py"]


def _bench(gain):
    calibration, settings = default_calibration(), SetupSettings()
    chosen = detection.DetectionSettings(bpd_gain_v_per_a=gain, pd_defocus_mm=30.0)
    chain = build_source_chain(settings, calibration)
    geometry = detection.geometry(chain, settings, chosen, calibration)
    readout = detection.readout(geometry, chain, (14.0, 12.5), settings, chosen, calibration)
    return readout, detection.bench_reference_from_readout(readout, geometry, chosen, calibration)


def test_the_gain_knob_reaches_the_readout_and_the_bench():
    default, budget = _bench(1e5)
    high, high_budget = _bench(1e6)
    # Flat at 1e6 V/A; at 1e5 V/A the NEP is the band figure and the readout is at 1 MHz.
    assert high.electronic_noise_a_per_rthz == pytest.approx(1.1e-12*0.58, rel=1e-12, abs=0)
    assert default.electronic_noise_a_per_rthz == pytest.approx(1.0197e-12, rel=1e-4, abs=0)
    assert high_budget.electronic_dark_psd_a2_per_hz == high.electronic_noise_a_per_rthz**2
    assert not any("RF output" in text for text in default.warnings)
    assert any("RF output saturation" in text and "1e+06 V/A" in text for text in high.warnings)
    assert high_budget.overloaded and not budget.overloaded
    # The light on the diodes does not know the gain.
    assert high.arms == default.arms and high.shot_noise_a_per_rthz == default.shot_noise_a_per_rthz


def test_the_product_path_keeps_its_unit_detector_without_an_argument():
    axis = AnalysisFrequencyAxis.from_hz(RF)
    unit = _beta_detector({}, axis)
    assert unit.current_response.tobytes() == np.ones((2, 2), complex).tobytes()
    assert not unit.electronics_difference_psd_A2_Hz.any() and unit.balance == 1.0
    given = B.BalancedPhotodetector.from_calibration().detector_response(RF)
    assert _beta_detector({}, axis, given) is given
    with pytest.raises(ValueError, match="same RF axis"):
        _beta_detector({}, AnalysisFrequencyAxis.from_hz([1e6]), given)
    with pytest.raises(ValueError, match="DetectorResponse"):
        fen.product_detector(axis, 0.9, "x", object())


def test_a_given_detector_replaces_efficiency_and_adds_its_electronics():
    params = {"loss_pct": 5.5, "qe_pct": 92.0}
    eta = (1-0.055)*0.92
    unit = fen.passive_bright_seed_readout(_passive(), RAW, params, rf_hz=RF)
    axis = AnalysisFrequencyAxis.from_hz(RF)
    dark = np.full(2, 3e-24)
    same = DetectorResponse(axis, (eta, eta), np.ones((2, 2), complex), 1.0, dark, "same arms")
    got = fen.passive_bright_seed_readout(_passive(), RAW, params, rf_hz=RF, detector=same)
    assert got["NF"] == pytest.approx(unit["NF"], rel=1e-14)
    record = got["detection"]
    assert np.array(record["total_ratio"])-record["quantum_ratio"] == pytest.approx(
        dark/record["sql_psd_A2_Hz"], rel=1e-10)
    # The controls of the scheme no longer enter once the detector is given.
    other = fen.passive_bright_seed_readout(_passive(), RAW, {"loss_pct": 50.0, "qe_pct": 60.0},
                                            rf_hz=RF, detector=same)
    assert np.array_equal(other["NF"], got["NF"])
    ledger = other["detection_efficiency_ledger"]
    assert ledger["effective_arm_efficiencies"] == (eta, eta) and ledger["mode"] == "given_detector"

    own = B.BalancedPhotodetector.from_calibration(
        conjugate=B.DiodeArm(time_constant_s=5e-9)).detector_response(
            RF, upstream_transmissions=(0.95, 0.90))
    arms = fen.passive_bright_seed_readout(_passive(), RAW, params, rf_hz=RF, detector=own)
    assert arms["detected_probe_gain"] == pytest.approx(
        own.transmissions[0]*arms["probe_photon_flux_gain"], rel=1e-14)
    assert arms["detected_conjugate_gain"] == pytest.approx(
        own.transmissions[1]*arms["conjugate_photon_flux_gain"], rel=1e-14)
    # A slow conjugate diode costs squeezing, more of it at the higher frequency.
    even = B.BalancedPhotodetector.from_calibration().detector_response(
        RF, upstream_transmissions=(0.95, 0.90))
    flat = fen.passive_bright_seed_readout(_passive(), RAW, params, rf_hz=RF, detector=even)
    assert flat["NF"][0] == pytest.approx(flat["NF"][1], rel=1e-12)
    assert flat["NF"][0] < arms["NF"][0] < arms["NF"][1]


def test_the_limit_constants_have_one_home():
    assert B.GAIN_SETTINGS[1e5].rf_swing_v is sa.PDB450A_RF_MAX_SWING_LOW_GAIN_V
    own = B.BalancedPhotodetector.from_calibration()
    assert own.monitor_gain_v_per_a == sa.PDB450A_MONITOR_GAIN_V_PER_A
    assert own.monitor_max_v == sa.PDB450A_MONITOR_MAX_V
