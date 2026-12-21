"""A10: verified active channels are linked only under their own model ID.

References: the ideal phase-insensitive amplifier (NF = 2G - 1 in the bright
limit) and scipy solve_ivp on dN/dz = M N + N M^dagger + D for a correlated
active sector. The production replay supplies the drift each recorded
generator must equal.
"""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from gabes import constants
from gabes import fwm_experiment_noise as fen
from gabes import observables
from gabes.fwm_quantum import active_channel as ac
from gabes.fwm_quantum.eligibility import production_row_eligibility
from gabes.quantum.contracts import GeneratorFrequencyAxis
from gabes.quantum.traveling import LocalNambuGenerator, ordered_noise_difference
from gabes.schemes import fwm
from gabes.schemes.fwm import readout as R

SIGNS = np.array([1., -1.])
PROVENANCE = {"model": "test atomic sector", "derivation": "hand-written reservoirs",
              "reservoirs_source": "test"}
RAW = {"input_seed_power_W": 8e-6, "omega_probe_rad_s": constants.OMEGA_D1}


def _split_bath(drift):
    """Positive orderings with D_greater - D_lesser = K from the eigen split of K."""
    k = ordered_noise_difference(drift[None], SIGNS)[0]
    values, vectors = np.linalg.eigh((k + k.conj().T) / 2)
    greater = vectors @ np.diag(np.maximum(values, 0)) @ vectors.conj().T
    lesser = vectors @ np.diag(np.maximum(-values, 0)) @ vectors.conj().T
    return greater, lesser


def _generator(drift, greater=None, lesser=None):
    if greater is None:
        greater, lesser = _split_bath(drift)
    return LocalNambuGenerator(GeneratorFrequencyAxis(np.zeros(1), "static test drift"), SIGNS,
                               ("probe a", "conjugate b^dagger"), np.asarray(drift, complex)[None],
                               np.asarray(greater, complex)[None, None],
                               np.asarray(lesser, complex)[None, None], ("bath",))


def _record_of(transfer):
    return {"available": True, "row_index": None, "flux_transfer": transfer.transfer[0],
            "noise_greater": transfer.noise_greater[0], "noise_lesser": transfer.noise_lesser[0]}


def test_ideal_amplifier_has_the_closed_form_intensity_noise():
    g, length = 40.0, 0.02            # G = exp(g L) = e^0.8
    gain = np.exp(g * length)
    local = _generator(np.diag([g / 2, 0.0]), np.zeros((2, 2)), np.diag([g, 0.0]))
    transfer, conv = ac.propagate_active_segments([local], [length])
    assert conv["converged"]
    for eta in (1.0, 0.7):
        out = fen.ordered_channel_bright_seed_readout(
            _record_of(transfer), RAW, {"after_cell_eff_pct": 100 * eta, "qe_pct": 100.0},
            model_id=ac.ACTIVE_MODEL_ID)
        np.testing.assert_allclose(out["NF"], eta * (2 * gain - 1) + 1 - eta, rtol=1e-10)
        assert out["model_id"] == ac.ACTIVE_MODEL_ID
        assert out["probe_photon_flux_gain"] == pytest.approx(gain, rel=1e-12)


def _ode(drifts, lengths):
    y = np.r_[np.eye(2).ravel(), np.diag([1., 0.]).ravel(), np.diag([0., 1.]).ravel()].astype(complex)
    for m, length in zip(drifts, lengths):
        dg, dl = _split_bath(m)

        def rhs(_, v, m=m, dg=dg, dl=dl):
            t, g, l = v[:4].reshape(2, 2), v[4:8].reshape(2, 2), v[8:].reshape(2, 2)
            return np.r_[(m @ t).ravel(), (m @ g + g @ m.conj().T + dg).ravel(),
                         (m @ l + l @ m.conj().T + dl).ravel()]
        y = solve_ivp(rhs, (0, length), y, rtol=1e-11, atol=1e-13).y[:, -1]
    return y[:4].reshape(2, 2), y[4:8].reshape(2, 2), y[8:].reshape(2, 2)


def test_correlated_active_segments_match_the_covariance_ode():
    drifts = [np.array([[15. + 20j, 160. - 40j], [130. + 30j, -9. - 10j]]),
              np.array([[4. - 8j, 90. + 70j], [120. - 20j, -15. + 5j]])]
    lengths = [4e-3, 6e-3]
    transfer, conv = ac.propagate_active_segments([_generator(m) for m in drifts], lengths)
    assert conv["converged"] and conv["refinement_relative_change"] < 1e-12
    t, g, l = _ode(drifts, lengths)
    greater, lesser = transfer.vacuum_output()
    np.testing.assert_allclose(transfer.transfer[0], t, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(greater[0], g, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(lesser[0], l, rtol=1e-8, atol=1e-10)


def test_verification_refuses_mismatched_drift_and_diagonal_substitutes():
    m = np.array([[10. + 5j, 100.], [80., -5.]])
    good = ac.verify_active_segments([m], [_generator(m)], provenance=PROVENANCE)
    assert good["accepted"], good
    mismatch = ac.verify_active_segments([m * 1.01], [_generator(m)], provenance=PROVENANCE)
    assert mismatch["reasons"] == [ac.REFERENCE_MISMATCH]
    k = ordered_noise_difference(m[None], SIGNS)[0]
    diag = _generator(m, np.diag(np.maximum(np.diag(k).real, 0)),
                      np.diag(np.maximum(-np.diag(k).real, 0)))
    assert ac.verify_active_segments([m], [diag], provenance=PROVENANCE)["reasons"] == [
        ac.BATH_REJECTED]
    assert not ac.verify_active_segments([m], [_generator(m)], provenance={})["accepted"]


def test_refinement_failure_is_reported_as_not_converged():
    m = np.array([[10. + 5j, 100.], [80., -5.]])
    transfer, conv = ac.propagate_active_segments([_generator(m)], [5e-3], refine_rtol=1e-30)
    assert transfer is None and conv["converged"] is False


@pytest.fixture(scope="module")
def plus_50():
    scheme = fwm.FWMScheme()
    inputs = scheme._seeded_compute_inputs(dict(scheme.defaults()))
    center = fwm.branch_center_GHz(inputs["D_GHz"], -1)
    inputs.update(scan_min=center + .049, scan_max=center + .051, coarse_points=3)
    return fwm.compute_spectrum(**inputs)


def _active_raw(plus_50, *, validated=None, scale=1.0):
    raw = dict(plus_50)
    probe = float(raw["probe_axis_GHz"][1])
    flux = production_row_eligibility(raw, probe)["flux_drift_per_m"]
    raw[R.ACTIVE_CHANNEL_RECORD_KEY] = {
        "rows": {1: tuple(_generator(m * scale) for m in flux)}, "provenance": PROVENANCE,
        "validated_probe_GHz": validated or (probe - 1e-3, probe + 1e-3)}
    return raw, probe, flux


def test_production_row_links_a_verified_active_channel_under_its_own_id(plus_50):
    raw, probe, flux = _active_raw(plus_50)
    params = {"after_cell_eff_pct": 94.5, "qe_pct": 92.0}
    matched = R.matched_noise_channel(raw, params, gain_source=fen.GAIN_SOURCE_LUMPED,
                                      probe_GHz=probe, inside_axis=True, input_gains=(2., 1.))
    assert matched["available"] and matched["channel_id"] == ac.ACTIVE_MODEL_ID
    assert "NONRECIPROCAL_COUPLING" in matched["passive_reasons"]
    assert matched["active_channel"]["provenance"] == PROVENANCE
    direct = ac.production_row_active_noise(raw, probe, raw[R.ACTIVE_CHANNEL_RECORD_KEY])
    readout = fen.ordered_channel_bright_seed_readout(direct, raw, params,
                                                      model_id=ac.ACTIVE_MODEL_ID)
    assert matched["NF"] == float(readout["NF"][0])
    lengths = np.broadcast_to(fwm.selected_row_segments(raw, probe)["segment_length_m"],
                              (len(flux),))
    t, g, l = _ode(flux, lengths)
    np.testing.assert_allclose(direct["flux_transfer"], t, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(direct["vacuum_output_greater"], g, rtol=1e-7, atol=1e-9)
    # The production gains are reproduced by the same transfer.
    eligibility = production_row_eligibility(raw, probe)
    np.testing.assert_allclose(direct["flux_transfer"], eligibility["flux_transfer"], rtol=1e-9,
                               atol=1e-12)


def test_active_refusals_keep_their_reasons(plus_50):
    probe = float(plus_50["probe_axis_GHz"][1])
    common = dict(gain_source=fen.GAIN_SOURCE_LUMPED, probe_GHz=probe, inside_axis=True,
                  input_gains=(2., 1.))
    none = R.matched_noise_channel(plus_50, {}, **common)
    assert none["reason"] == "NOT_PASSIVE_VACUUM"
    assert none["active_channel"]["status"] == ac.NO_VERIFIED_ACTIVE_SOURCE
    outside, _, _ = _active_raw(plus_50, validated=(0.0, 0.1))
    out = R.matched_noise_channel(outside, {}, **common)
    assert out["reason"] == ac.OUTSIDE_VALIDATED_RANGE and out["channel_id"] == ac.ACTIVE_MODEL_ID
    wrong, _, _ = _active_raw(plus_50, scale=1.001)
    mis = R.matched_noise_channel(wrong, {}, **common)
    assert mis["reason"] == ac.REFERENCE_MISMATCH and "NF" not in mis
    bare, _, _ = _active_raw(plus_50)
    bare[R.ACTIVE_CHANNEL_RECORD_KEY] = dict(bare[R.ACTIVE_CHANNEL_RECORD_KEY], provenance={})
    assert R.matched_noise_channel(bare, {}, **common)["reason"] == ac.NO_VERIFIED_ACTIVE_SOURCE
