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


# ---------------------------------------------------------------------------
# DAG A00: pin the current inverse contract before any noise-model change.
# The effective closure is a declared approximation, so these tests record
# what it returns today and check each number against an independent
# relation (forward Jasperse model, linear detection thinning, or an
# alternative valid channel), not against the inverse itself.
# ---------------------------------------------------------------------------

# Equal photon gains, equal carriers, bright shot-limited probe, zero common
# loss.  Columns: gain, fitted probe transmission, NF dB at eta=1, NF dB at
# eta=0.865.  Values were recorded at 7e6afb6 (Codex track-a review).
_EQUAL_GAIN_ETA_TABLE = [
    (.05, .035158157270959764, -1.5294389982353356, -1.2887319207477272),
    (.5, .19923974764128197, -3.99594021355908, -3.1904407613034986),
    (1., .30023192175795743, -5.2254313385723075, -4.037321998591927),
    (2., .42325842496856775, -6.744243841554397, -4.974919438083589),
    (5., .5982202641278995, -9.221088840895845, -6.225259919287637),
    (100., .9431615588243791, -20.254139084329754, -8.441833234337096),
]


@pytest.mark.parametrize("gain,ta,db_unit,db_865", _EQUAL_GAIN_ETA_TABLE)
def test_equal_gain_inverse_under_two_detection_efficiencies(gain, ta, db_unit, db_865):
    readouts = {
        eta: experimental_jasperse_readout(
            dict(G_s=np.array([gain]), G_c=np.array([gain]), eta=eta), {})
        for eta in (1., .865)
    }
    for eta, result in readouts.items():
        assert result["detection_efficiency_ledger"]["mode"] == "raw_external_efficiency"
        assert result["eta_after_cell_QE"] == eta
        assert result["status"][0] == "EFFECTIVE_JASPERSE_ESTIMATE"
        assert not result["inference_approximate"][0]
        # g_p - g_c = 0 <= 1 puts the remaining loss on the probe arm.
        assert result["conjugate_transmission"][0] == 1.
        assert result["probe_transmission"][0] == pytest.approx(ta, rel=1e-9)
        assert result["fit_relative_residual"][0] < 1e-10
    unit, partial = readouts[1.], readouts[.865]
    # The inferred medium does not depend on detection.
    for key in ("effective_squeeze", "probe_transmission", "conjugate_transmission"):
        np.testing.assert_array_equal(unit[key], partial[key])
    assert unit["NF_dB"][0] == pytest.approx(db_unit, abs=1e-9)
    assert partial["NF_dB"][0] == pytest.approx(db_865, abs=1e-9)
    # Independent: one thinning operation per arm after the cell.
    assert partial["NF"][0] == pytest.approx(1. - .865 + .865 * unit["NF"][0], rel=1e-12)
    # Independent: the forward distributed medium reproduces both gains and NF.
    forward = jasperse_distributed_noise(unit["effective_squeeze"][0], ta, 1.)
    assert abs(forward["transfer"][0, 0]) ** 2 == pytest.approx(gain, rel=1e-9)
    assert abs(forward["transfer"][1, 0]) ** 2 == pytest.approx(gain, rel=1e-9)
    assert forward["NF"] == pytest.approx(unit["NF"][0], rel=1e-9)


@pytest.mark.parametrize("loss,squeeze,ta,tb,db", [
    (0., 1.0979420173808148, .30023192175795743, 1., -4.037321998591927),
    (50., 1.3215410866412636, .21162921248428387, .5, -3.7358942010247076),
])
def test_same_gains_with_different_common_loss_give_different_noise(loss, squeeze, ta, tb, db):
    raw = dict(G_s=np.array([1.]), G_c=np.array([1.]), eta=.865)
    result = experimental_jasperse_readout(raw, {"jasperse_loss_pct": loss})
    assert result["assumed_common_loss_pct"] == loss
    assert result["eta_after_cell_QE"] == .865
    assert result["effective_squeeze"][0] == pytest.approx(squeeze, rel=1e-9)
    assert result["probe_transmission"][0] == pytest.approx(ta, rel=1e-9)
    assert result["conjugate_transmission"][0] == pytest.approx(tb, rel=1e-12)
    assert result["NF_dB"][0] == pytest.approx(db, abs=1e-9)
    # Both closures reproduce the same two gains; only the noise differs.
    assert result["fit_relative_residual"][0] < 1e-10
    forward = jasperse_distributed_noise(squeeze, ta, tb, probe_efficiency=.865,
                                         conjugate_efficiency=.865)
    assert abs(forward["transfer"][0, 0]) ** 2 == pytest.approx(1., rel=1e-9)
    assert abs(forward["transfer"][1, 0]) ** 2 == pytest.approx(1., rel=1e-9)
    assert forward["NF"] == pytest.approx(result["NF"][0], rel=1e-9)


def test_equal_gains_also_fit_a_different_valid_channel_than_the_closure_selects():
    # Ideal squeezer r=asinh(1), then probe transmission tanh^2 r: gains (1, 1)
    # and NF = sech^2 r = 1/2.  The current closure instead reports the
    # distributed one-arm medium, so the inverse is a choice, not a measurement.
    r = np.arcsinh(1.)
    t = np.tanh(r)
    lumped = np.array([[t * np.cosh(r), t * np.sinh(r)], [np.sinh(r), np.cosh(r)]])
    assert abs(lumped[0, 0]) ** 2 == pytest.approx(1.)
    assert abs(lumped[1, 0]) ** 2 == pytest.approx(1.)
    reference = passive_l1_readout(lumped)
    assert reference["passive_completion_valid"]
    assert reference["NF"] == pytest.approx(1. / np.cosh(r) ** 2)
    closure = experimental_jasperse_readout(dict(G_s=np.array([1.]), G_c=np.array([1.])), {})
    assert closure["NF_dB"][0] == pytest.approx(-5.2254313385723075, abs=1e-9)
    assert 10. * np.log10(reference["NF"]) == pytest.approx(-3.010299956639812)


@pytest.mark.parametrize("loss,tb", [(0., 1.), (20., .8)])
@pytest.mark.parametrize("eta", [1., .865])
def test_pure_attenuation_stays_at_the_shot_noise_level(loss, tb, eta):
    result = experimental_jasperse_readout(
        dict(G_s=np.array([.5]), G_c=np.array([0.]), eta=eta), {"jasperse_loss_pct": loss})
    assert result["status"][0] == "EFFECTIVE_JASPERSE_ESTIMATE"
    assert result["effective_squeeze"][0] == 0.
    assert result["probe_transmission"][0] == pytest.approx(.5, rel=1e-15)
    # The zero-conjugate branch keeps the common transmission on the conjugate.
    assert result["conjugate_transmission"][0] == pytest.approx(tb, rel=1e-15)
    assert not result["inference_approximate"][0]
    assert result["NF"][0] == pytest.approx(1., abs=1e-14)
    assert result["NF_dB"][0] == pytest.approx(0., abs=1e-12)


@pytest.mark.parametrize("loss", [0., 50.])
@pytest.mark.parametrize("eta", [1., .865])
def test_dark_spectrum_has_no_normalized_nf_under_any_closure(loss, eta):
    result = experimental_jasperse_readout(
        dict(G_s=np.array([0., 2.]), G_c=np.array([0., 1.]), eta=eta),
        {"jasperse_loss_pct": loss})
    assert np.isnan(result["NF"][0]) and np.isnan(result["NF_dB"][0])
    assert result["status"][0] == "NO_DETECTED_BRIGHT_OUTPUT"
    # The neighbouring bright row is unaffected by the dark one.
    assert np.isfinite(result["NF"][1])
    assert result["status"][1] == "EFFECTIVE_JASPERSE_ESTIMATE"


# A01: noise-source descriptor and withheld rows. Metadata only.

def test_withheld_rows_leave_no_placeholder_parameters():
    from gabes.fwm_experiment_noise import UNAVAILABLE_WITHHELD_GAIN, withhold_invalid_rows

    raw = {"G_s": np.array([2., 1., 1.]), "G_c": np.array([1.5, 1., 1.])}
    full = experimental_jasperse_readout(raw, {})
    masked = withhold_invalid_rows(deepcopy(full), np.array([True, False, True]))
    for key, value in full.items():
        if isinstance(value, np.ndarray) and value.dtype.kind == "f" and key not in (
                "input_G_s", "input_G_c"):
            assert np.all(np.isnan(masked[key][1])), key
            np.testing.assert_array_equal(masked[key][[0, 2]], value[[0, 2]])
    np.testing.assert_array_equal(masked["input_G_s"], full["input_G_s"])
    assert list(masked["status"]) == [
        "EFFECTIVE_JASPERSE_ESTIMATE", UNAVAILABLE_WITHHELD_GAIN, "EFFECTIVE_JASPERSE_ESTIMATE"]
    assert not masked["inference_approximate"][1]
    np.testing.assert_array_equal(masked["seed_noise"]["seed_fano"], full["seed_noise"]["seed_fano"])


@pytest.mark.parametrize("inside, gains, eta, nf, code", [
    (False, (1., 1.), .9, np.nan, "OUTSIDE_GAIN_AXIS"),
    (True, (np.nan, 1.), .9, np.nan, "WITHHELD_GAIN_INPUT"),
    (True, (0., 0.), .9, np.nan, "NO_DETECTED_BRIGHT_OUTPUT"),
    (True, (1., 1.), 0., np.nan, "NO_DETECTED_BRIGHT_OUTPUT"),
    (True, (1., 1.), .9, np.inf, "NONFINITE_NOISE"),
    (True, (1., 1.), .9, .4, None),
])
def test_point_unavailable_reason_codes(inside, gains, eta, nf, code):
    from gabes.fwm_experiment_noise import point_unavailable_reason

    assert point_unavailable_reason(
        inside_axis=inside, input_gains=gains, efficiency=eta, nf=nf) == code


def test_noise_source_descriptor_is_strict_json_and_drops_reason_when_available():
    import json
    from gabes.fwm_experiment_noise import MODEL_ID, noise_source_descriptor

    ledger = experimental_jasperse_readout(
        {"G_s": np.array([2.]), "G_c": np.array([1.])}, {})["detection_efficiency_ledger"]
    common = dict(gain_source="uncalibrated_lumped", gain_basis="atomic-medium power gain",
                  coordinates={"noise": "AXIS_ROW", "atomic_source": "NATIVE_SOURCE_GRID"},
                  common_loss_pct=12.5, efficiency_ledger=ledger)
    ok = noise_source_descriptor("selected_point", available=True,
                                 reason="OUTSIDE_GAIN_AXIS", **common)
    missing = noise_source_descriptor("selected_point", available=False,
                                      reason="WITHHELD_GAIN_INPUT", **common)
    for descriptor in (ok, missing):
        assert json.loads(json.dumps(descriptor, allow_nan=False)) == descriptor
        assert descriptor["model_id"] == MODEL_ID
        assert any("12.5%" in text for text in descriptor["assumptions"])
    assert ok["reason"] is None and ok["reason_text"] is None
    assert missing["reason"] == "WITHHELD_GAIN_INPUT" and missing["reason_text"]
    with pytest.raises(ValueError):
        noise_source_descriptor("cursor", available=True, **common)
