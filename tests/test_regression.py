"""
Seeded-FWM regression on the only seeded model (dynamic pump depletion,
Gaussian overlap, vacuum plus pump-index phase mismatch).

This snapshot intentionally changed for the coupling-ledger correction, thermal
transit reset, the production promotion from fixed N_F=1 to a full-scan-
checked N_F=3/N_F=2 Floquet pair, and the 2026-12-08 retirement of the
frozen-pump compatibility path and post-hoc pump cap. Its manifest preserves the
prior anchors and states which Option-A/quantum contracts it does not cover.

    python -m pytest -q tests/test_regression.py

Baseline file: tests/baseline_focused.npz  (see capture_baseline.py).
"""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np


from gabes.schemes import fwm  # noqa: E402
from gabes import constants, hyperfine  # noqa: E402

BASELINE = Path(__file__).resolve().parent / "baseline_focused.npz"
BASELINE_MANIFEST = (
    Path(__file__).resolve().parent / "baseline_focused_manifest.json")
WINDOW_GHZ = 0.55
CONFIGS = {
    "sim_optimum": dict(D_GHz=0.9, T=394.15, P_pump=0.6, P_probe=8e-6,
                        line_strength=1.0, loss_frac=0.055),
    "detuned": dict(D_GHz=1.5, T=383.15, P_pump=0.4, P_probe=10e-6,
                    line_strength=1.0, loss_frac=0.0),
}
KEYS = ("probe_axis_GHz", "G_s", "G_c", "gain_referred_noise_dB", "S_dB")


def _spectrum(cfg):
    center = fwm.branch_center_GHz(cfg["D_GHz"], -1)
    return fwm.compute_spectrum(
        cfg["D_GHz"], T=cfg["T"], P_pump=cfg["P_pump"], P_probe=cfg["P_probe"],
        line_strength=cfg["line_strength"], loss_frac=cfg["loss_frac"],
        coarse_points=121, fine_points=0,
        scan_min=center - WINDOW_GHZ, scan_max=center + WINDOW_GHZ,
        velocity_step=5.0, velocity_cutoff=3.0, branch=-1,
    )


def test_regression():
    base = np.load(BASELINE)
    for name, cfg in CONFIGS.items():
        spec = _spectrum(cfg)
        for key in KEYS:
            ref = base[f"{name}__{key}"]
            assert np.allclose(spec[key], ref, rtol=1e-9, atol=1e-12), \
                f"{name}/{key} drifted from baseline"


def test_baseline_provenance_manifest_matches_artifact():
    manifest = json.loads(BASELINE_MANIFEST.read_text(encoding="utf-8"))
    digest = hashlib.sha256(BASELINE.read_bytes()).hexdigest()
    assert digest == manifest["sha256"]
    assert "p_F/12 to 1/12" in manifest["change_reason"]
    assert "trace-preserving thermal transit reset" in manifest["change_reason"]
    assert "N_F=1" in manifest["change_reason"]
    assert "N_F=3" in manifest["change_reason"]
    assert "Option-A mismatch sign" in manifest["contracts_not_covered"]
    assert "post-hoc Manley-Rowe pump cap were retired" in manifest["change_reason"]
    assert manifest["classification"].startswith("full-model snapshot")
    assert "pre_full_model_retirement_anchors" in manifest

    base = np.load(BASELINE)
    current = manifest["current_anchors"]
    assert current["floquet_order"] == 3
    assert current["comparison_order"] == 2
    assert np.max(base["sim_optimum__G_s"]) == current["sim_optimum_max_G_s"]
    assert np.max(base["sim_optimum__G_c"]) == current["sim_optimum_max_G_c"]
    assert np.max(base["detuned__G_s"]) == current["detuned_max_G_s"]
    assert np.max(base["detuned__G_c"]) == current["detuned_max_G_c"]


def test_seeded_doppler_interpolation_geometry_built_once():
    original = fwm.doppler.interpolation_weights
    center = fwm.branch_center_GHz(0.9, -1)
    with patch.object(fwm.doppler, "interpolation_weights",
                      wraps=original) as counted:
        spec = fwm.compute_spectrum(
            0.9, coarse_points=3, fine_points=0,
            scan_min=center - 0.01, scan_max=center + 0.01,
            velocity_step=200.0, velocity_cutoff=0.1, branch=-1)

    assert counted.call_count == 1
    assert np.all(np.isfinite(spec["G_s"]))


def test_seeded_coupling_factorization_preserves_legacy_api_bitwise():
    center = fwm.branch_center_GHz(0.9, -1)
    common = dict(
        T=394.15, P_pump=0.6, P_probe=8e-6, line_strength=0.74,
        coarse_points=3, fine_points=0,
        scan_min=center - 0.01, scan_max=center + 0.01,
        velocity_step=200.0, velocity_cutoff=0.1, branch=-1,
    )
    legacy = fwm.compute_spectrum(0.9, **common)
    factorized = fwm.compute_spectrum(
        0.9, **common, mode_overlap_penalty=1.0,
        polarization_penalty=1.0, zeeman_participation_penalty=1.0)

    for key in KEYS:
        assert np.array_equal(legacy[key], factorized[key])
    assert factorized["line_strength_residual"] == 0.74
    assert factorized["combined_line_strength_residual"] == 0.74

    scaled = fwm.compute_spectrum(
        0.9, **common, mode_overlap_penalty=0.9,
        polarization_penalty=0.75, zeeman_participation_penalty=0.6)
    expected_residual = 0.74 * 0.9 * 0.75 * 0.6
    assert scaled["lab_coupling_factor"] == 0.9 * 0.75 * 0.6
    assert scaled["combined_line_strength_residual"] == expected_residual
    assert scaled["effective_line_strength"] == (
        expected_residual * scaled["coupling_norm"])
    parameter_ledger = scaled["parameter_provenance"]
    assert parameter_ledger["mode_overlap_penalty"]["value"] == 0.9
    assert parameter_ledger["polarization_penalty"]["value"] == 0.75
    assert parameter_ledger["zeeman_participation_penalty"]["value"] == 0.6
    assert all(entry["uncertainty_interval"] is None for entry in parameter_ledger.values())

    override = fwm.compute_spectrum(0.9, **common, qe=0.8, loss_frac=0.5,
                                    detection_efficiency=0.45)
    detection_ledger = override["coupling_normalization_ledger"]["detection"]
    assert detection_ledger["effective_arm_efficiencies"] == (0.45, 0.45)
    assert detection_ledger["quantum_efficiency_applied_in_product"] is None
    assert detection_ledger["optical_transmission_applied_in_product"] is None
    np.testing.assert_array_equal(override["G_s"], legacy["G_s"])
    np.testing.assert_array_equal(override["G_c"], legacy["G_c"])


def test_seeded_coupling_factors_multiply_without_hidden_rescaling():
    factors = fwm.SeededCouplingFactors(
        reference_residual=0.8,
        mode_overlap_penalty=0.9,
        polarization_penalty=0.75,
        zeeman_participation_penalty=0.6,
    )
    assert factors.lab_factor == 0.9 * 0.75 * 0.6
    assert factors.combined_residual == 0.8 * factors.lab_factor


def test_seeded_factorized_and_collapsed_coupling_match_in_ultra():
    center = fwm.branch_center_GHz(0.9, -1)
    factors = fwm.SeededCouplingFactors(
        reference_residual=0.74,
        mode_overlap_penalty=0.9,
        polarization_penalty=0.75,
        zeeman_participation_penalty=0.6,
    )
    common = dict(
        T=394.15, P_pump=0.6, P_probe=8e-6,
        coarse_points=3, fine_points=0,
        scan_min=center - 0.01, scan_max=center + 0.01,
        velocity_step=200.0, velocity_cutoff=0.1, branch=-1,
    )
    factor_kwargs = dict(
        line_strength=factors.reference_residual,
        mode_overlap_penalty=factors.mode_overlap_penalty,
        polarization_penalty=factors.polarization_penalty,
        zeeman_participation_penalty=factors.zeeman_participation_penalty,
    )

    factorized = fwm.compute_spectrum(0.9, **common, **factor_kwargs)
    collapsed = fwm.compute_spectrum(
        0.9, **common, line_strength=factors.combined_residual)
    for key in KEYS:
        assert np.array_equal(factorized[key], collapsed[key])
    assert factorized["ultra_spatial_overlap_min"] == (
        collapsed["ultra_spatial_overlap_min"])
    assert factorized["effective_line_strength"] == (
        collapsed["effective_line_strength"])


def test_branch_summation_rejected():
    center = fwm.branch_center_GHz(0.9, -1)
    try:
        fwm.compute_spectrum(
            0.9, coarse_points=3, fine_points=0,
            scan_min=center - 0.01, scan_max=center + 0.01,
            velocity_step=20.0, velocity_cutoff=1.0, branches=fwm.BRANCHES)
    except ValueError as exc:
        assert "separate probe/conjugate mode pairs" in str(exc)
    else:
        raise AssertionError("multi-branch susceptibility summation must fail")


def test_seeded_sideband_beat_matches_tpd_convention():
    delta = 2 * np.pi * 12.0e6
    assert np.isclose(
        fwm.seeded_sideband_beat(delta, -1),
        constants.OMEGA_HF - delta)
    assert np.isclose(
        fwm.seeded_sideband_beat(delta, +1),
        constants.OMEGA_HF + delta)


def test_fwm_uses_rb85_d1_hyperfine_strengths():
    mapping = {
        (fwm.G1, fwm.E2): (2, 2),
        (fwm.G1, fwm.E3): (2, 3),
        (fwm.G2, fwm.E2): (3, 2),
        (fwm.G2, fwm.E3): (3, 3),
    }
    for (g, e), key in mapping.items():
        expected = 3.0 * hyperfine.CF2[key]
        assert np.isclose(fwm.LEGACY_TRANSITION_DIPOLE_SCALE[g, e] ** 2, expected)

    decay = {(e, g): rate for e, g, rate in fwm.ATOM.decay}
    for e, fe in ((fwm.E2, 2), (fwm.E3, 3)):
        total = decay[(e, fwm.G1)] + decay[(e, fwm.G2)]
        assert np.isclose(total, constants.GAMMA)
        w2 = hyperfine.CF2[(2, fe)]
        w3 = hyperfine.CF2[(3, fe)]
        assert np.isclose(decay[(e, fwm.G1)] / total, w2 / (w2 + w3))
        assert np.isclose(decay[(e, fwm.G2)] / total, w3 / (w2 + w3))


def test_fwm_defaults_match_sim_preset():
    scheme = fwm.FWMScheme()
    defaults = scheme.defaults()
    sim = scheme.recommended_defaults(defaults)[fwm.MODE_SEEDED]
    assert "loss_pct" not in defaults  # single control: after_cell_eff_pct
    for key in ("opd", "tpd", "temp_c", "pump_mw", "probe_uw",
                "after_cell_eff_pct", "qe_pct", "seed_classical_rin_scaled",
                "line_strength", "mode_overlap_penalty", "polarization_penalty",
                "zeeman_participation_penalty"):
        assert defaults[key] == sim[key]
    assert defaults["line_strength"] == 1.0
    assert defaults["floquet_order"] == fwm.SEEDED_FLOQUET_ORDER == 3
    assert defaults["mode_overlap_penalty"] == 1.0
    assert defaults["polarization_penalty"] == 1.0
    assert defaults["zeeman_participation_penalty"] == 1.0
