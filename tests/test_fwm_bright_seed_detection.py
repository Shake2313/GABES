"""A06: bright-seed intensity difference and detection of an ordered passive channel.

Reference: Jasperse's eigenbasis NF (gabes.jasperse), independent of the
sideband readout. Limits: empty medium, detector thinning, seed RIN.
"""
import numpy as np
import pytest

from gabes import constants
from gabes import fwm_experiment_noise as fen
from gabes.fwm_quantum import passive_noise as pn
from gabes.jasperse import jasperse_distributed_noise, seed_noise_components
from gabes.quantum import readout as qr
from gabes.quantum.contracts import AnalysisFrequencyAxis

RF = AnalysisFrequencyAxis.from_hz([0.5e6, 1e6, 3e6])
ALPHA = np.sqrt(4e13)


def _transfer(s, ta, tb):
    drift = np.array([[np.log(ta) / 2, s], [s, np.log(tb) / 2]], complex)
    return pn.propagate_passive_segments(drift[None], [1.0])[0]


def _detector(eta_p, eta_c=None, balance=1.0, electronics=0.0):
    eta_c = eta_p if eta_c is None else eta_c
    n = len(RF.omega_rad_s)
    return qr.DetectorResponse(RF, np.array([eta_p, eta_c]), np.ones((n, 2), complex), balance,
                               np.full(n, electronics), "test detector")


@pytest.mark.parametrize("s, ta, tb, eta, fano", [
    (1.1, 1.0, 1.0, 1.0, 1.0),
    (1.1, 0.72, 0.86, 0.87, 1.0),
    (1.1, 0.72, 0.86, 0.87, 3.0),
    (0.6, 1.0, 0.8, 0.5, 1.5),
    (0.0, 0.6, 0.9, 0.8, 2.0),
    (2.5, 0.9, 0.95, 0.95, 1.0),
])
def test_matches_independent_jasperse_nf(s, ta, tb, eta, fano):
    spec, _ = qr.bright_seed_intensity_difference(_transfer(s, ta, tb), ALPHA, _detector(eta),
                                                  seed_fano=fano)
    ref = jasperse_distributed_noise(s, ta, tb, seed_fano=fano, probe_efficiency=eta,
                                     conjugate_efficiency=eta)
    np.testing.assert_allclose(spec.quantum_ratio, float(ref["NF"]), rtol=1e-11)
    assert np.all(spec.sql_psd_A2_Hz > 0)
    assert spec.maximum_readout_commutator_absolute <= 1e-10 * spec.sql_psd_A2_Hz.max()


def test_high_gain_keeps_the_squeezed_variance():
    s = 4.0   # probe gain cosh^2(4) ~ 750
    spec, carriers = qr.bright_seed_intensity_difference(_transfer(s, 0.8, 0.8), ALPHA,
                                                         _detector(0.9))
    ref = jasperse_distributed_noise(s, 0.8, 0.8, probe_efficiency=0.9, conjugate_efficiency=0.9)
    np.testing.assert_allclose(spec.quantum_ratio, float(ref["NF"]), rtol=1e-10)
    assert spec.quantum_ratio[0] < 1
    assert abs(carriers[0]) ** 2 / ALPHA ** 2 > 500


def test_seed_phase_and_conjugate_phase_gauge_do_not_change_detection():
    t = _transfer(1.3, 0.7, 0.9)
    base, _ = qr.bright_seed_intensity_difference(t, ALPHA, _detector(0.8), seed_fano=2.5)
    for phase in (0.4, 2.0, -2.9):
        turned, _ = qr.bright_seed_intensity_difference(t, ALPHA * np.exp(1j * phase),
                                                        _detector(0.8), seed_fano=2.5)
        np.testing.assert_allclose(turned.quantum_psd_A2_Hz, base.quantum_psd_A2_Hz, rtol=1e-12)
        np.testing.assert_allclose(turned.sql_psd_A2_Hz, base.sql_psd_A2_Hz, rtol=1e-12)
    # Rephasing the conjugate output, b -> e^{i theta} b (b^dagger -> e^{-i theta} b^dagger).
    u = np.diag([1, np.exp(-0.7j)])
    rephased = type(t)(t.frequency_axis, t.signs, t.mode_labels, u @ t.transfer,
                       u @ t.noise_greater @ u.conj().T, u @ t.noise_lesser @ u.conj().T)
    other, _ = qr.bright_seed_intensity_difference(rephased, ALPHA, _detector(0.8), seed_fano=2.5)
    np.testing.assert_allclose(other.quantum_ratio, base.quantum_ratio, rtol=1e-12)


def test_empty_medium_vacuum_ports_detector_thinning_and_rin():
    empty = _transfer(0.0, 1.0, 1.0)
    for eta in (1.0, 0.6, 0.1):
        spec, carriers = qr.bright_seed_intensity_difference(empty, ALPHA, _detector(eta))
        np.testing.assert_allclose(spec.quantum_ratio, 1.0, rtol=1e-13)
        np.testing.assert_allclose(carriers, [ALPHA, 0], atol=1e-12 * ALPHA)
        rin, _ = qr.bright_seed_intensity_difference(empty, ALPHA, _detector(eta), seed_fano=4.0)
        np.testing.assert_allclose(rin.quantum_ratio, eta * 4.0 + 1 - eta, rtol=1e-12)


def test_input_covariance_is_vacuum_plus_amplitude_excess_only():
    v = qr.bright_seed_input_covariance(ALPHA * np.exp(0.3j), 3.0)
    np.testing.assert_allclose(v[[2, 3, 6, 7]][:, [2, 3, 6, 7]], np.eye(4) / 2)  # conjugate vacuum
    assert np.min(np.linalg.eigvalsh(v)) >= 0.5 - 1e-12
    np.testing.assert_allclose(qr.bright_seed_input_covariance(ALPHA, 1.0), np.eye(8) / 2)
    with pytest.raises(ValueError, match="Fano"):
        qr.bright_seed_input_covariance(ALPHA, 0.5)


def test_balance_and_electronics_follow_the_shared_detector_model():
    t = _transfer(1.1, 0.8, 0.9)
    plain, _ = qr.bright_seed_intensity_difference(t, ALPHA, _detector(0.9))
    noisy, _ = qr.bright_seed_intensity_difference(t, ALPHA, _detector(0.9, electronics=1e-22))
    np.testing.assert_allclose(noisy.quantum_ratio, plain.quantum_ratio, rtol=1e-13)
    np.testing.assert_allclose(noisy.total_ratio - noisy.quantum_ratio,
                               1e-22 / noisy.sql_psd_A2_Hz, rtol=1e-12)
    unbalanced, _ = qr.bright_seed_intensity_difference(t, ALPHA, _detector(0.9, balance=0.5))
    assert np.all(unbalanced.quantum_ratio > plain.quantum_ratio)


def _record(s, ta, tb):
    t = _transfer(s, ta, tb)
    return {"available": True, "row_index": None, "flux_transfer": t.transfer[0],
            "noise_greater": t.noise_greater[0], "noise_lesser": t.noise_lesser[0]}


RAW = {"input_seed_power_W": 8e-6, "omega_probe_rad_s": constants.OMEGA_D1}


def test_product_readout_applies_external_efficiency_once():
    params = {"loss_pct": 5.5, "qe_pct": 92.0, "seed_classical_rin_scaled": 3.0}
    out = fen.passive_bright_seed_readout(_record(1.2, 0.75, 0.9), RAW, params, rf_hz=[1e6, 2e6])
    assert out["available"] and out["model_id"] == fen.PASSIVE_MODEL_ID
    eta = (1 - 0.055) * 0.92
    fano = seed_noise_components(8e-6, constants.OMEGA_D1, classical_rin_per_Hz=3e-14)["seed_fano"]
    ref = jasperse_distributed_noise(1.2, 0.75, 0.9, seed_fano=fano, probe_efficiency=eta,
                                     conjugate_efficiency=eta)
    np.testing.assert_allclose(out["NF"], float(ref["NF"]), rtol=1e-11)
    np.testing.assert_allclose(out["detected_probe_gain"], float(ref["detected_probe_gain"]),
                               rtol=1e-11)
    np.testing.assert_allclose(out["detected_conjugate_gain"],
                               float(ref["detected_conjugate_gain"]), rtol=1e-11)
    assert out["detection_efficiency_ledger"]["effective_arm_efficiencies"] == (eta, eta)
    # The effective inverse's fitted common loss is not applied on top.
    again = fen.passive_bright_seed_readout(_record(1.2, 0.75, 0.9), RAW,
                                            dict(params, jasperse_loss_pct=30.0), rf_hz=[1e6, 2e6])
    np.testing.assert_array_equal(again["NF"], out["NF"])
    assert out["fitted_common_loss_applied"] is False


def test_product_readout_refuses_dark_invalid_and_ineligible_channels():
    dark = fen.passive_bright_seed_readout(_record(1.0, 0.8, 0.8), RAW, {"after_cell_eff_pct": 0})
    assert not dark["available"] and dark["reason"] == fen.UNAVAILABLE_DARK and "NF" not in dark
    bad = _record(1.0, 0.8, 0.8)
    bad["noise_greater"] = -np.eye(2)
    invalid = fen.passive_bright_seed_readout(bad, RAW, {})
    assert not invalid["available"] and invalid["reason"] == fen.UNAVAILABLE_INVALID_CHANNEL
    refused = fen.passive_bright_seed_readout(
        {"available": False, "status": "NOT_PASSIVE_VACUUM", "reasons": ["NONRECIPROCAL_COUPLING"]},
        RAW, {})
    assert refused == {**refused, "available": False, "reason": fen.UNAVAILABLE_NOT_PASSIVE}
    assert "NF" not in refused and refused["passive_reasons"] == ["NONRECIPROCAL_COUPLING"]


@pytest.fixture(scope="module")
def plus_50():
    from gabes.schemes import fwm
    scheme = fwm.FWMScheme()
    inputs = scheme._seeded_compute_inputs(dict(scheme.defaults()))
    center = fwm.branch_center_GHz(inputs["D_GHz"], -1)
    inputs.update(scan_min=center + .049, scan_max=center + .051, coarse_points=3)
    return fwm.compute_spectrum(**inputs)


def test_default_production_row_stays_unavailable(plus_50):
    passive = pn.production_row_passive_noise(plus_50, plus_50["probe_axis_GHz"][1])
    out = fen.passive_bright_seed_readout(passive, plus_50, {})
    assert out["available"] is False and out["reason"] == fen.UNAVAILABLE_NOT_PASSIVE
    assert "NONRECIPROCAL_COUPLING" in out["passive_reasons"]


def test_product_readout_reads_the_selected_row_of_scan_arrays():
    raw = {"input_seed_power_W": np.array([1e-6, 8e-6, 3e-6]),
           "omega_probe_rad_s": np.full(3, constants.OMEGA_D1)}
    record = dict(_record(1.0, 0.9, 0.9), row_index=1)
    out = fen.passive_bright_seed_readout(record, raw, {"seed_classical_rin_scaled": 5.0})
    fano = seed_noise_components(8e-6, constants.OMEGA_D1, classical_rin_per_Hz=5e-14)["seed_fano"]
    eta = fen._external_efficiency_inputs(raw, {"seed_classical_rin_scaled": 5.0})[0]
    ref = jasperse_distributed_noise(1.0, 0.9, 0.9, seed_fano=fano, probe_efficiency=eta,
                                     conjugate_efficiency=eta)
    np.testing.assert_allclose(out["NF"], float(ref["NF"]), rtol=1e-11)
