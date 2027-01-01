"""A11: input, geometry and detection contract of the microscopic (beta) readout.

Contract only. No beta selector or default exists; the smoke solve uses the
opt-in reduced model directly.
"""
import json

import numpy as np
import pytest

from gabes.fwm_quantum.inputs import (
    BETA_ASSUMPTIONS, BETA_UNSUPPORTED_CONTROLS, INPUT_UNITS, ReducedPowerInputs,
    beta_contract, power_normalized_readout, rf_contract, signed_rf_axis,
)
from gabes.quantum.contracts import AnalysisFrequencyAxis
from gabes.quantum.readout import DetectorResponse
from gabes import constants as c
from gabes.schemes import fwm
from gabes.schemes.fwm.readout import microscopic_beta_contract

TWO_PI = 2 * np.pi
RF_HZ = (1e6, 2e6)


def _inputs(density):
    return ReducedPowerInputs(
        pump_power_W=.6, pump_waist_m=530e-6, number_density_m3=density,
        uniform_area_m2=np.pi * (330e-6) ** 2 / 2, length_m=.0125, seed_power_W=8e-6,
        one_photon_rad_s=TWO_PI * .9e9, two_photon_rad_s=TWO_PI * 8e6,
        transit_rate_s_inverse=TWO_PI * 100e3)


def _detector(eta=1.):
    axis = AnalysisFrequencyAxis.from_hz(RF_HZ)
    return DetectorResponse(axis, (eta, eta), np.ones((2, 2), complex), 1.,
                            np.zeros(2), "ideal unit detector (test)")


def test_signed_rf_axis_holds_zero_and_both_signs():
    axis = signed_rf_axis([2e6, 1e6])
    np.testing.assert_allclose(axis.frequency_hz, [-2e6, -1e6, 0., 1e6, 2e6])
    record = rf_contract(axis, _detector())
    assert record["detector_axis_hz"] == pytest.approx(list(RF_HZ))
    for bad in ([0., 1e6], [-1e6], [1e6, 1e6], []):
        with pytest.raises(ValueError):
            signed_rf_axis(bad)
    with pytest.raises(ValueError, match="zero"):
        rf_contract(AnalysisFrequencyAxis.from_hz([-2e6, -1e6, 1e6, 2e6]), _detector())
    with pytest.raises(ValueError, match="both signs"):
        rf_contract(AnalysisFrequencyAxis.from_hz([-1e6, 0., 1e6, 2e6]), _detector())


def test_zero_density_plus_minus_rf_smoke_reaches_the_sql():
    inputs, axis, detector = _inputs(0.), signed_rf_axis(RF_HZ), _detector()
    contract = beta_contract(inputs, axis, detector)
    assert contract["status"] == "CONTRACT_COMPLETE"
    readout = power_normalized_readout(inputs, axis, detector)
    np.testing.assert_allclose(readout.spectrum.quantum_ratio, 1., atol=1e-12)
    assert readout.probe_power_gain == pytest.approx(1., abs=1e-12)
    assert readout.conjugate_power_gain == pytest.approx(0., abs=1e-12)


def test_data_inputs_and_assumptions_are_separate_and_strict_json():
    contract = beta_contract(_inputs(9.34497e18), signed_rf_axis(RF_HZ), _detector(.8694))
    assert json.loads(json.dumps(contract, allow_nan=False)) == contract
    assert set(contract["data_inputs"]) == set(INPUT_UNITS)
    for key, entry in contract["data_inputs"].items():
        assert entry["unit"] == INPUT_UNITS[key]
    assert not set(contract["assumptions"]) & set(contract["data_inputs"])
    assert set(BETA_ASSUMPTIONS) <= set(contract["assumptions"])
    derived = contract["derived"]
    assert derived["one_photon_hz"] == pytest.approx(.9e9)
    assert derived["two_photon_hz"] == pytest.approx(8e6)
    assert contract["detection"]["transmissions"] == [pytest.approx(.8694)] * 2
    assert contract["experimental_validation"] is False


def test_angled_geometry_is_unsupported_not_projected():
    contract = beta_contract(_inputs(1e18), signed_rf_axis(RF_HZ), _detector(),
                             geometry_angle_deg=.32)
    assert contract["status"] == "UNSUPPORTED_INPUTS"
    assert contract["geometry"] == {"required": "collinear", "angle_deg": .32,
                                    "status": "unsupported"}
    assert "noncollinear_geometry" in contract["unsupported_controls"]
    with pytest.raises(ValueError, match="unknown"):
        beta_contract(_inputs(1e18), signed_rf_axis(RF_HZ), _detector(), unsupported=("doppler",))


@pytest.fixture(scope="module")
def default_case():
    scheme = fwm.FWMScheme()
    params = dict(scheme.defaults(), seeded_gain_model=fwm.SEEDED_GAIN_LUMPED)
    return scheme, params, scheme.compute(params)


def test_product_mapping_uses_solved_si_values(default_case):
    scheme, params, raw = default_case
    contract = microscopic_beta_contract(raw, params, RF_HZ)
    data = {key: entry["value"] for key, entry in contract["data_inputs"].items()}
    assert data["pump_power_W"] == pytest.approx(params["pump_mw"] * 1e-3)
    assert data["seed_power_W"] == pytest.approx(params["probe_uw"] * 1e-6)
    assert data["pump_waist_m"] == pytest.approx(params["pump_waist_um"] * 1e-6)
    assert data["uniform_area_m2"] == pytest.approx(np.pi * (params["probe_waist_um"] * 1e-6) ** 2 / 2)
    assert data["length_m"] == pytest.approx(params["cell_mm"] * 1e-3)
    assert data["number_density_m3"] == raw["N_atoms"]
    assert data["one_photon_rad_s"] == pytest.approx(TWO_PI * params["opd"] * 1e9)
    assert data["two_photon_rad_s"] == pytest.approx(TWO_PI * params["tpd"] * 1e6)
    assert data["transit_rate_s_inverse"] == raw["transit_reset_rate_rad_s"]
    assert data["phase_mismatch_rad_m"] == 0. and data["seed_phase_rad"] == 0.
    eta = params["after_cell_eff_pct"] * params["qe_pct"] / 1e4
    assert contract["detection"]["transmissions"] == [pytest.approx(eta)] * 2
    assert set(contract["product_mapping"]) >= set(INPUT_UNITS)
    # The product geometry is angled: unsupported, never made collinear.
    assert list(contract["unsupported_controls"]) == ["noncollinear_geometry"]
    assert json.loads(json.dumps(contract, allow_nan=False)) == contract


@pytest.mark.parametrize("change, control", [
    (dict(seed_classical_rin_scaled=2.), "seed_classical_rin"),
    (dict(experimental_gain_calibration=True), "empirical_gain_calibration"),
    (dict(seeded_gain_model=fwm.SEEDED_GAIN_ZEEMAN24), "zeeman24_gains"),
    (dict(jasperse_loss_pct=10.), "jasperse_common_loss"),
])
def test_unsupported_product_controls_are_listed(default_case, change, control):
    scheme, params, raw = default_case
    contract = microscopic_beta_contract(raw, dict(params, **change), RF_HZ)
    assert contract["status"] == "UNSUPPORTED_INPUTS"
    assert contract["unsupported_controls"][control] == BETA_UNSUPPORTED_CONTROLS[control]


def test_contract_adds_no_selector_or_default(default_case):
    scheme, params, raw = default_case
    names = {spec.name for spec in scheme.param_schema()}
    # The contract adds no control; A14 owns the only beta control and keeps the default.
    assert {name for name in names | set(params)
            if "beta" in name or "microscopic" in name} == {"beta_option"}
    assert params["noise_channel"] == fwm.NOISE_CHANNEL_EFFECTIVE
    selected = fwm.seeded_operating_readout(raw, params)
    assert not any("beta" in key for key in selected)


@pytest.mark.parametrize("delta_mhz", [8.0, -8.0, 30.0])
def test_two_photon_label_is_gabes_delta_and_lab_tpd_is_its_negative(default_case, delta_mhz):
    """A11f: the consumed value stays 2 pi x params['tpd']; only labels change."""
    scheme, params, raw = default_case
    contract = microscopic_beta_contract(raw, dict(params, tpd=delta_mhz), RF_HZ)
    assert contract["data_inputs"]["two_photon_rad_s"]["value"] == pytest.approx(
        TWO_PI * delta_mhz * 1e6, rel=1e-15)
    mapping = contract["product_mapping"]["two_photon_rad_s"]
    assert "delta" in mapping and "lab TPD = -delta" in mapping and "x TPD [MHz]" not in mapping
    sign = contract["two_photon_sign"]
    assert sign["gabes_delta_mhz"] == delta_mhz and sign["lab_tpd_mhz"] == -delta_mhz
    hf_mhz = c.OMEGA_HF / TWO_PI / 1e6
    assert sign["lab_eom_mhz"] - hf_mhz == pytest.approx(-delta_mhz, abs=1e-6)
    carriers = contract["derived"]["optical_carriers_rad_s"]
    assert (carriers[0] - carriers[1]) / TWO_PI / 1e6 == pytest.approx(sign["lab_eom_mhz"], abs=1e-3)
    assert "lab TPD" in contract["derived"]["two_photon_convention"]
