"""A12: microscopic beta connected to the detected quantity at one point.

Independent checks: the vacuum SQL (empty medium), the detected-flux SQL
formula with balance, additive electronics, the linear beam-splitter law of
equal detector loss, covariance and commutator audits, the seed condition,
contract refusals, and the A11 two-photon sign against the production
carriers and the lab convention TPD = f_EOM - nu_HF = -delta.
"""
import numpy as np
import pytest

from gabes import constants as c
from gabes import fwm_measured_gain
from gabes.fwm_quantum import readout as fr
from gabes.fwm_quantum.inputs import ReducedPowerInputs, power_normalized_readout, signed_rf_axis
from gabes.fwm_quantum.normalization import optical_carriers
from gabes.quantum.contracts import AnalysisFrequencyAxis, OpticalDetunings
from gabes.quantum.readout import DetectorResponse

TWO_PI = 2 * np.pi
RF_HZ = (1e6, 2e6)


def _inputs(density=1e18, seed=8e-6, delta_mhz=8.0):
    return ReducedPowerInputs(
        pump_power_W=.6, pump_waist_m=530e-6, number_density_m3=density,
        uniform_area_m2=np.pi * (330e-6) ** 2 / 2, length_m=.0125, seed_power_W=seed,
        one_photon_rad_s=TWO_PI * .9e9, two_photon_rad_s=TWO_PI * delta_mhz * 1e6,
        transit_rate_s_inverse=TWO_PI * 100e3)


def _detector(eta=(1.0, 1.0), balance=1.0, electronics=(0.0, 0.0), response=None):
    axis = AnalysisFrequencyAxis.from_hz(RF_HZ)
    h = np.ones((2, 2), complex) if response is None else np.asarray(response, complex)
    return DetectorResponse(axis, eta, h, balance, np.asarray(electronics, float), "test detector")


def test_empty_medium_is_the_vacuum_sql_at_every_rf():
    result = fr.selected_point_detection(_inputs(density=0.0), _detector(electronics=(2e-24, 1e-24)))
    assert result["available"] and result["status"] == fr.DETECTED_AT_SELECTED_POINT
    record = result["detection"]
    np.testing.assert_allclose(record["quantum_ratio"], 1.0, atol=1e-12)
    np.testing.assert_allclose(record["total_ratio"],
                               1 + np.array([2e-24, 1e-24]) / np.array(record["sql_psd_A2_Hz"]),
                               rtol=1e-12)
    assert result["probe_power_gain"] == pytest.approx(1.0, abs=1e-12)
    assert result["conjugate_power_gain"] == 0.0
    assert result["seed_condition"]["ratio"] == [np.inf, np.inf]


def test_finite_density_squeezes_and_passes_covariance_and_commutator_audits():
    result = fr.selected_point_detection(_inputs(), _detector())
    record = result["detection"]
    assert all(value < -0.5 for value in record["quantum_db"])
    assert record["minimum_covariance_uncertainty_eigenvalue"] > -1e-9
    assert record["maximum_readout_commutator_absolute"] <= 1e-10 * min(record["sql_psd_A2_Hz"])
    assert max(result["transfer_commutator_relative_residual"].values()) < 1e-10
    assert result["probe_power_gain"] > 1 and result["conjugate_power_gain"] > 0
    assert record["rf_hz"] == list(RF_HZ)
    assert result["selector"].startswith("none")
    assert result["experimental_validation"] is False


def test_sql_is_the_detected_shot_noise_with_balance_and_response():
    response = [[0.9, 0.8], [0.7, 0.95]]
    for balance in (1.0, 0.8):
        result = fr.selected_point_detection(_inputs(), _detector(eta=(.9, .8), balance=balance,
                                                                  response=response))
        record = result["detection"]
        flux = np.array(record["detected_carrier_flux_s_inverse"])
        h = np.abs(np.asarray(response)) ** 2
        expected = 2 * c.ELEMENTARY_CHARGE ** 2 * (h[:, 0] * flux[0] + balance ** 2 * h[:, 1] * flux[1])
        np.testing.assert_allclose(record["sql_psd_A2_Hz"], expected, rtol=1e-12)
        carrier = np.array(result["seed_condition"]["carrier_flux_s_inverse"])
        np.testing.assert_allclose(flux, np.array([.9, .8]) * carrier, rtol=1e-12)


def test_unbalanced_subtraction_raises_the_detected_noise():
    balanced = fr.selected_point_detection(_inputs(), _detector())["detection"]["quantum_db"]
    unbalanced = fr.selected_point_detection(_inputs(), _detector(balance=.7))["detection"]["quantum_db"]
    assert all(u > b + .1 for u, b in zip(unbalanced, balanced))


def test_electronics_add_to_the_quantum_psd_without_subtraction():
    electronics = (3e-25, 7e-25)
    record = fr.selected_point_detection(_inputs(), _detector(electronics=electronics))["detection"]
    sql = np.array(record["sql_psd_A2_Hz"])
    np.testing.assert_allclose(np.array(record["total_ratio"]) - np.array(record["quantum_ratio"]),
                               np.array(electronics) / sql, rtol=1e-12)
    np.testing.assert_allclose(record["electronics_clearance_db"], 10 * np.log10(sql / electronics))
    assert fr.selected_point_detection(_inputs(), _detector())["detection"][
        "electronics_clearance_db"] == [np.inf, np.inf]


def test_equal_detector_loss_follows_the_beam_splitter_law():
    ideal = np.array(fr.selected_point_detection(_inputs(), _detector())["detection"]["quantum_ratio"])
    for eta in (.9, .6, .3):
        lossy = fr.selected_point_detection(_inputs(), _detector(eta=(eta, eta)))
        np.testing.assert_allclose(lossy["detection"]["quantum_ratio"], 1 - eta + eta * ideal, rtol=1e-9)


def test_a_seed_that_is_not_bright_refuses_the_point():
    result = fr.selected_point_detection(_inputs(seed=1e-15), _detector())
    assert result["available"] is False and result["status"] == fr.SEED_NOT_BRIGHT
    assert "detection" not in result
    assert min(result["seed_condition"]["ratio"]) < fr.SEED_BRIGHTNESS_MIN
    ok = fr.selected_point_detection(_inputs(), _detector())
    assert min(ok["seed_condition"]["ratio"]) > 1e6


@pytest.mark.parametrize("kwargs, reason", [
    (dict(geometry_angle_deg=.32), "noncollinear_geometry"),
    (dict(unsupported=("seed_classical_rin",)), "seed_classical_rin"),
    (dict(unsupported=("jasperse_common_loss",)), "jasperse_common_loss"),
])
def test_unsupported_contract_inputs_refuse_the_point(kwargs, reason):
    result = fr.selected_point_detection(_inputs(), _detector(), **kwargs)
    assert result["available"] is False and result["status"] == fr.UNSUPPORTED_INPUTS
    assert reason in result["reasons"] and "detection" not in result


def test_contract_round_trip_gives_the_same_detection():
    from gabes.fwm_quantum.inputs import beta_contract

    inputs, detector = _inputs(), _detector(eta=(.87, .87))
    contract = beta_contract(inputs, signed_rf_axis(RF_HZ), detector)
    assert fr.inputs_from_beta_contract(contract) == inputs
    direct = power_normalized_readout(inputs, signed_rf_axis(RF_HZ), detector).spectrum.quantum_ratio
    np.testing.assert_allclose(fr.selected_point_detection(inputs, detector)["detection"]["quantum_ratio"],
                               direct, rtol=0, atol=0)


@pytest.mark.parametrize("delta_mhz", [8.0, -8.0, 30.0])
def test_a11_two_photon_sign_matches_production_carriers_and_lab_tpd(delta_mhz):
    from gabes.schemes import fwm
    from gabes.schemes.fwm.phase_matching import seeded_option_a_wavenumbers

    d_ghz = 0.9
    probe_ghz = fwm.branch_center_GHz(d_ghz, -1) + delta_mhz * 1e-3
    k_pump, k_probe, k_conj = seeded_option_a_wavenumbers(d_ghz, np.array([probe_ghz]))
    production = c.C_LIGHT * np.array([k_pump, k_probe[0], k_conj[0]])
    beta = optical_carriers(OpticalDetunings(TWO_PI * d_ghz * 1e9, TWO_PI * delta_mhz * 1e6))
    np.testing.assert_allclose(beta, production, rtol=1e-15)
    # Lab TPD = f_EOM - nu_HF with f_EOM = (pump - probe)/2 pi.
    lab_tpd_mhz = ((beta[0] - beta[1]) / TWO_PI - c.NU_HF) / 1e6
    assert lab_tpd_mhz == pytest.approx(-delta_mhz, abs=1e-6)
    eom = fwm_measured_gain.eom_mhz_from_internal_delta(delta_mhz)
    assert eom - c.OMEGA_HF / TWO_PI / 1e6 == pytest.approx(-delta_mhz, abs=1e-9)


def test_a11_two_photon_sign_puts_beta_and_production_features_on_the_same_side():
    """Spectral check at the product default point: the probe absorption dip."""
    from gabes.schemes import fwm
    from gabes.schemes.fwm.readout import microscopic_beta_contract

    scheme = fwm.FWMScheme()
    params = dict(scheme.defaults())
    inputs = scheme._seeded_compute_inputs(params)
    center = fwm.branch_center_GHz(inputs["D_GHz"], -1)
    inputs.update(scan_min=center - .2, scan_max=center + .2, coarse_points=41, fine_points=0)
    raw = fwm.compute_spectrum(**inputs)
    delta = (raw["probe_axis_GHz"] - center) * 1e3
    contract = microscopic_beta_contract(raw, params, [1e6])
    base = fr.inputs_from_beta_contract(contract)
    detector = DetectorResponse(AnalysisFrequencyAxis.from_hz([1e6]), (1., 1.), np.ones((1, 2), complex),
                                1., np.zeros(1), "test")
    # The product default is noncollinear, so the detected readout refuses it.
    refused = fr.selected_point_detection(
        base, detector, geometry_angle_deg=contract["geometry"]["angle_deg"])
    assert refused["status"] == fr.UNSUPPORTED_INPUTS
    assert "noncollinear_geometry" in refused["reasons"]

    def beta_gain(sign):
        gains = []
        for value in delta:
            point = ReducedPowerInputs(**{**base.__dict__, "two_photon_rad_s": sign * TWO_PI * value * 1e6})
            gains.append(power_normalized_readout(point, signed_rf_axis([1e6]), detector).probe_power_gain)
        return np.log(gains)
    production = np.log(raw["G_s"])
    declared, flipped = beta_gain(+1), beta_gain(-1)
    assert delta[np.argmin(production)] > 0 and delta[np.argmin(declared)] > 0
    assert delta[np.argmin(flipped)] < 0
    assert np.corrcoef(production, declared)[0, 1] > np.corrcoef(production, flipped)[0, 1] + .2
