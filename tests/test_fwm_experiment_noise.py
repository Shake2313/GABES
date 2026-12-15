"""Experimental effective-medium closure and observable noise behavior."""

from copy import deepcopy

import numpy as np
import pytest

from gabes.fwm_experiment_noise import (
    _cached_parameters, effective_parameters, experimental_jasperse_readout,
)
from gabes.jasperse import jasperse_distributed_noise
from gabes.passive_readout import passive_l1_readout


def raw_from_transfer(matrix):
    return {
        "G_s": np.abs(matrix[..., 0, 0]) ** 2,
        "G_c": np.abs(matrix[..., 1, 0]) ** 2,
        "input_seed_power_W": 3e-6,
        "eta": 1.0,
    }


@pytest.mark.parametrize("gain", [1., 1.01, 2., 10., 1000.])
def test_lossless_limit_matches_analytic_bright_twin_beam_noise(gain):
    result = experimental_jasperse_readout(
        {"G_s": np.array([gain]), "G_c": np.array([gain - 1.])}, {})
    assert result["NF"][0] == pytest.approx(1. / (2. * gain - 1.), rel=1e-9)
    assert result["effective_squeeze"][0] == pytest.approx(np.arccosh(np.sqrt(gain)))
    assert result["probe_transmission"][0] == pytest.approx(1.)
    assert result["conjugate_transmission"][0] == pytest.approx(1.)


def test_conjugate_reservoir_produces_finite_nf_where_passive_l1_is_invalid():
    reference = jasperse_distributed_noise(1., 1., .8)
    raw = raw_from_transfer(reference["transfer"])
    assert not passive_l1_readout(reference["transfer"])["passive_completion_valid"]
    result = experimental_jasperse_readout(
        raw, {"after_cell_eff_pct": 71., "qe_pct": 100.})
    assert result["NF"] == pytest.approx(.542363992958049, abs=2e-12)
    assert result["effective_squeeze"] == pytest.approx(1., abs=1e-11)
    assert result["conjugate_transmission"] == pytest.approx(.8, abs=1e-11)
    assert result["fit_relative_residual"] < 1e-11


def test_both_arm_losses_are_recovered_with_the_explicit_common_loss_closure():
    # Independent forward medium fixes the otherwise unidentified parameter.
    reference = jasperse_distributed_noise(1.2, .8, .35, seed_fano=1.)
    raw = raw_from_transfer(reference["transfer"])
    result = experimental_jasperse_readout(raw, {"jasperse_loss_pct": 20.})
    assert result["effective_squeeze"] == pytest.approx(1.2, abs=2e-11)
    assert result["probe_transmission"] == pytest.approx(.8, abs=2e-11)
    assert result["conjugate_transmission"] == pytest.approx(.35, abs=2e-11)
    assert result["NF"] == pytest.approx(reference["NF"], abs=2e-11)


def test_pure_attenuation_does_not_invent_squeezing():
    result = experimental_jasperse_readout({"G_s": np.array([.5]), "G_c": np.array([0.])}, {})
    assert result["NF"][0] == pytest.approx(1.)
    assert result["effective_squeeze"][0] == 0.


def test_conjugate_brighter_than_probe_has_finite_distributed_noise():
    reference = jasperse_distributed_noise(3., .1, 1.)
    raw = raw_from_transfer(reference["transfer"])
    assert raw["G_c"] > raw["G_s"]
    result = experimental_jasperse_readout(raw, {})
    assert np.isfinite(result["NF"]) and result["NF"] > 0.
    assert result["NF"] == pytest.approx(reference["NF"], rel=1e-10)
    assert result["fit_relative_residual"] < 1e-10


def test_readout_only_controls_reuse_inference_and_preserve_input():
    raw = {"G_s": np.array([2.3, 8., 1.2]), "G_c": np.array([1.2, 7.1, .1]),
           "input_seed_power_W": 3e-6}
    saved = deepcopy(raw)
    _cached_parameters.cache_clear()
    baseline = experimental_jasperse_readout(raw, {})
    before = _cached_parameters.cache_info()
    changed = experimental_jasperse_readout(
        raw, {"seed_classical_rin_scaled": 100., "after_cell_eff_pct": 80., "qe_pct": 90.})
    after = _cached_parameters.cache_info()
    assert after.hits == before.hits + 1
    np.testing.assert_array_equal(changed["effective_squeeze"], baseline["effective_squeeze"])
    assert not np.array_equal(changed["NF"], baseline["NF"])
    assert changed["eta_after_cell_QE"] == pytest.approx(.72)
    ledger = changed["detection_efficiency_ledger"]
    assert ledger["effective_arm_efficiencies"] == pytest.approx((.72, .72))
    assert ledger["optical_transmission_applied_in_product"] == .8
    assert ledger["quantum_efficiency_applied_in_product"] == .9
    for key in ("G_s", "G_c"):
        np.testing.assert_array_equal(raw[key], saved[key])


def test_seed_excess_and_external_loss_have_expected_monotonic_effects():
    raw = {"G_s": np.array([10.]), "G_c": np.array([9.]), "input_seed_power_W": 3e-6}
    baseline = experimental_jasperse_readout(raw, {})
    excess = experimental_jasperse_readout(raw, {"seed_classical_rin_scaled": 10.})
    lossy = experimental_jasperse_readout(raw, {"after_cell_eff_pct": 50., "qe_pct": 100.})
    assert excess["NF"][0] > baseline["NF"][0]
    assert lossy["NF"][0] == pytest.approx(.5 + .5 * baseline["NF"][0])


def test_empirical_gains_are_used_as_a_declared_effective_approximation():
    raw = {"G_s": np.array([2.]), "G_c": np.array([1.])}
    gains = {"G_s": np.array([20.]), "G_c": np.array([19.]), "applied": True,
             "gain_quantity": "pump-off reference"}
    result = experimental_jasperse_readout(raw, {}, gains=gains)
    assert result["NF"][0] == pytest.approx(1 / 39.)
    assert result["empirical_gain_calibration_applied"]
    assert result["gain_basis"] == "pump-off reference"
    assert "effective" in result["scope"]
    assert raw["G_s"][0] == 2.


def test_scalar_seed_inputs_expand_to_the_spectrum_for_sidebar_interpolation():
    raw = {"G_s": np.array([2., 3., 4.]), "G_c": np.array([1., 2., 3.]),
           "input_seed_power_W": 3e-6, "omega_probe_rad_s": 2.37e15}
    result = experimental_jasperse_readout(raw, {})
    for name in ("shot_rin_per_Hz", "seed_fano", "seed_power_W"):
        assert result["seed_noise"][name].shape == (3,)


@pytest.mark.parametrize("settings,eta", [
    ({"detection_eff_pct": 80., "loss_pct": 5.5, "qe_pct": 92.}, .8),
    ({"detection_eff_pct": 80., "loss_pct": 10., "qe_pct": 92.}, .9*.92),
    ({"detection_eff_pct": 80., "qe_pct": 85.}, .945*.85),
])
def test_direct_efficiency_alias_preserves_explicit_legacy_overrides(settings, eta):
    result = experimental_jasperse_readout({"G_s": np.array([2.]), "G_c": np.array([1.])}, settings)
    assert result["eta_after_cell_QE"] == pytest.approx(eta)
    ledger = result["detection_efficiency_ledger"]
    assert ledger["effective_arm_efficiencies"] == pytest.approx((eta, eta))
    assert (ledger["quantum_efficiency_applied_in_product"] is None) == (eta == .8)


def test_near_unity_probe_and_extreme_conjugate_tails_remain_finite():
    result = experimental_jasperse_readout(
        {"G_s": np.array([1., .999999, 1.000001]),
         "G_c": np.array([0., 1e-100, 1e-12])}, {})
    assert np.all(np.isfinite(result["NF"]))
    assert np.all(result["NF"] > 0.)


@pytest.mark.parametrize("raw,params", [
    ({"G_s": np.array([0.]), "G_c": np.array([0.])}, {}),
    ({"G_s": np.array([2.]), "G_c": np.array([1.])}, {"after_cell_eff_pct": 0.}),
    ({"G_s": np.array([2.]), "G_c": np.array([1.])}, {"qe_pct": 0.}),
])
def test_dark_detection_has_no_normalized_nf(raw, params):
    result = experimental_jasperse_readout(raw, params)
    assert np.all(np.isnan(result["NF"]))
    assert np.all(result["status"] == "NO_DETECTED_BRIGHT_OUTPUT")


def test_unrepresentable_zero_conjugate_amplifier_is_marked_as_approximate():
    result = experimental_jasperse_readout({"G_s": np.array([2.]), "G_c": np.array([0.])}, {})
    assert np.isfinite(result["NF"][0])
    assert result["inference_approximate"][0]
    assert result["status"][0] == "EFFECTIVE_JASPERSE_GAIN_APPROXIMATION"
    assert result["fit_relative_residual"][0] > 0.


def test_large_loss_fallback_keeps_the_reservoir_instead_of_inventing_a_twin_beam():
    # Actual changed-condition spectrum: the former lossless fallback replaced
    # conjugate .0143 with13.609 and incorrectly predictedNF .1614.
    probe, conjugate = 14.609208115154768, .014328900148894413
    result = experimental_jasperse_readout(
        {"G_s": np.array([probe]), "G_c": np.array([conjugate])}, {})
    assert result["inference_approximate"][0]
    assert result["G_s"][0] == pytest.approx(probe, rel=1e-11)
    assert result["G_c"][0] < .1
    assert result["fit_relative_residual"][0] < 4.
    assert result["conjugate_transmission"][0] < 1e-250
    assert result["NF"][0] > 1.


@pytest.mark.parametrize("probe,conjugate", [(.2, 1e-5), (.1, 1e-7)])
def test_strong_common_loss_fallback_preserves_dominant_gain_and_reservoir_noise(probe, conjugate):
    result = experimental_jasperse_readout(
        {"G_s": np.array([probe]), "G_c": np.array([conjugate])},
        {"jasperse_loss_pct": 95.})
    assert result["inference_approximate"][0]
    assert result["G_s"][0] == pytest.approx(probe, rel=1e-11)
    # A lossless fallback after common loss generated probe-.05 conjugate;
    # bounded distributed loss substantially improves that discrepancy.
    old_conjugate = probe - .05
    old_residual = abs(old_conjugate - conjugate) / conjugate
    assert result["fit_relative_residual"][0] < old_residual / 100.
    assert result["NF"][0] > 1.


def test_bounded_loss_fallback_matches_the_same_forward_distributed_medium():
    result = experimental_jasperse_readout({"G_s": np.array([2.]), "G_c": np.array([0.])}, {})
    expected = jasperse_distributed_noise(
        result["effective_squeeze"], result["probe_transmission"], result["conjugate_transmission"])
    np.testing.assert_allclose(result["NF"], expected["NF"])
    assert np.any(expected["reservoir_quadrature_covariance"] > 0.)


@pytest.mark.parametrize("probe,conjugate,loss", [
    (np.nan, 1., 0.), (-1., 1., 0.), (1., -1., 0.),
    (1., 1., 100.), (1., 1., -.1), (1., 1., np.nan),
])
def test_invalid_effective_inputs_raise(probe, conjugate, loss):
    with pytest.raises(ValueError):
        effective_parameters(probe, conjugate, common_loss_pct=loss)


def test_resolved_carriers_convert_power_gains_to_jasperse_photon_gains():
    G = np.array([10., 10_000.])
    omega_p = 2 * np.pi * np.array([377.1e12, 377.1001e12])
    omega_c = omega_p + 2 * np.pi * 6.1e9
    ratio = omega_c / omega_p
    raw = dict(G_s=G, G_c=(G-1.)*ratio,
               omega_probe_rad_s=omega_p, omega_conjugate_rad_s=omega_c)
    readout = experimental_jasperse_readout(raw, {})
    np.testing.assert_allclose(readout["input_conjugate_photon_flux_gain"], G-1.)
    np.testing.assert_allclose(readout["detected_conjugate_gain"], G-1.)
    np.testing.assert_allclose(readout["G_c"], raw["G_c"])
    np.testing.assert_allclose(readout["NF"], 1. / (2.*G-1.), rtol=5e-7)
    assert np.all(readout["probe_transmission"] == 1.)
    assert np.all(readout["conjugate_transmission"] == 1.)


def test_efficiency_defaults_and_legacy_precedence_preserve_both_apis():
    from gabes.fwm_experiment_noise import _external_efficiency_inputs
    from gabes.schemes.fwm.readout import _detection_efficiency_from_params as settings_eta

    raw = {"eta": .41}
    assert settings_eta({}) == .92 * (1. - .055)
    assert _external_efficiency_inputs(raw, {}) == (.41, None, None, "raw_external_efficiency")
    assert _external_efficiency_inputs({}, {})[0] == 1.
    direct = dict(detection_eff_pct=23., loss_pct=5.5, qe_pct=92.)
    assert settings_eta(direct) == .23
    assert _external_efficiency_inputs(raw, direct) == (.23, None, None, "total_efficiency_override")
    for loss, qe in [(5.5, 76.), (11., 92.), (13., 79.)]:
        changed = dict(direct, loss_pct=loss, qe_pct=qe)
        after = 1. - loss / 100.
        assert settings_eta(changed) == (qe / 100.) * after
        assert _external_efficiency_inputs(raw, changed) == (
            after * qe / 100., after, qe / 100., "post_cell_transmission_times_QE")
    modern = dict(direct, after_cell_eff_pct=80., loss_pct=40.)
    assert settings_eta(modern) == .8 * .92
    assert _external_efficiency_inputs(raw, modern) == (
        .8 * .92, .8, .92, "post_cell_transmission_times_QE")
    with pytest.raises(ValueError, match="after-cell transmission"):
        settings_eta(dict(modern, qe_pct=101.))
    with pytest.raises(ValueError, match="after-cell transmission"):
        _external_efficiency_inputs(raw, dict(modern, after_cell_eff_pct=-1.))


def test_numba_2d_batch_matches_scalar_reference_and_disable_numba_subprocess():
    import json
    import os
    import subprocess
    import sys

    gp = np.array([
        [1.0, 2.5, 4.0, 12.0, 25.0, 1.8, 0.5, 1.0 + 1e-15, 0.2, 6.5, 15.0, 3.2],
        [1.1, 3.1, 5.2, 18.0, 40.0, 2.2, 0.8, 1.4, 0.0, 9.5, 1e6, 2.0],
    ], dtype=float)
    gc = np.array([
        [0.0, 1.5, 3.0, 10.5, 22.0, 1.2, 0.4, 0.0, 0.1, 5.0, 13.5, 2.9],
        [0.05, 2.0, 4.8, 16.0, 38.0, 1.9, 0.7, 0.9, 0.0, 8.2, 1e6 - 1.0, 0.0],
    ], dtype=float)
    params = {"jasperse_loss_pct": 5.0, "after_cell_eff_pct": 90.0, "qe_pct": 92.0, "probe_uw": 8.0}
    nb_out = experimental_jasperse_readout({}, params, gains={"G_s": gp, "G_c": gc})
    assert nb_out["NF_dB"].shape == (2, 12)

    code = r'''
import json, sys, numpy as np
from gabes import fwm_experiment_noise as en, kernels

assert "numba" not in sys.modules
assert not kernels.available()
gp = np.array([
    [1.0, 2.5, 4.0, 12.0, 25.0, 1.8, 0.5, 1.0 + 1e-15, 0.2, 6.5, 15.0, 3.2],
    [1.1, 3.1, 5.2, 18.0, 40.0, 2.2, 0.8, 1.4, 0.0, 9.5, 1e6, 2.0],
], dtype=float)
gc = np.array([
    [0.0, 1.5, 3.0, 10.5, 22.0, 1.2, 0.4, 0.0, 0.1, 5.0, 13.5, 2.9],
    [0.05, 2.0, 4.8, 16.0, 38.0, 1.9, 0.7, 0.9, 0.0, 8.2, 1e6 - 1.0, 0.0],
], dtype=float)
params = {"jasperse_loss_pct": 5.0, "after_cell_eff_pct": 90.0, "qe_pct": 92.0, "probe_uw": 8.0}
out = en.experimental_jasperse_readout({}, params, gains={"G_s": gp, "G_c": gc})
assert "numba" not in sys.modules
print(json.dumps({
    "nf_db": out["NF_dB"].tolist(),
    "sq": out["effective_squeeze"].tolist(),
    "ta": out["probe_transmission"].tolist(),
    "tb": out["conjugate_transmission"].tolist(),
    "app": out["inference_approximate"].tolist(),
}))
'''
    env = dict(os.environ, GABES_DISABLE_NUMBA="1")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8", env=env, timeout=30)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    ref = json.loads(proc.stdout.strip().splitlines()[-1])
    np.testing.assert_array_equal(nb_out["inference_approximate"], ref["app"])
    np.testing.assert_allclose(nb_out["NF_dB"], ref["nf_db"], rtol=1e-11, atol=1e-10, equal_nan=True)
    for k, rk in (("effective_squeeze", "sq"), ("probe_transmission", "ta"), ("conjugate_transmission", "tb")):
        np.testing.assert_allclose(nb_out[k], ref[rk], rtol=1e-11, atol=1e-12)
