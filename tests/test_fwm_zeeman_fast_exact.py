"""Exact parity, stress, and fallback tests for Rank 1 + Rank 2 Zeeman24 acceleration."""
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from gabes import _fwm_zeeman_optical as optical
from gabes import fwm_zeeman_gain as gain
from gabes import fwm_zeeman_response as zeeman
from gabes import kernels
from gabes.schemes.fwm import FWMScheme, readout


def _rel_err(actual, expected):
    denom = np.maximum(np.linalg.norm(expected, axis=(-2, -1)), 1e-30)
    return float(np.max(np.linalg.norm(actual - expected, axis=(-2, -1)) / denom))


@pytest.mark.parametrize("name,opd,temp_c,power_w,waist_m", [
    ("default_107c", 0.9, 107.0, 0.6, 530e-6),
    ("hot_150c", 0.9, 150.0, 0.6, 530e-6),
    ("strong_pump", 0.9, 107.0, 1.5, 200e-6),
    ("weak_pump", 0.9, 107.0, 1e-3, 530e-6),
    ("pump_off", 0.9, 107.0, 0.0, 530e-6),
    ("neg_opd_kim", -0.8, 107.0, 0.4, 500e-6),
    ("near_res", 0.05, 107.0, 0.6, 530e-6),
])
def test_exact_tridiagonal_and_pump_elimination_stress_parity(name, opd, temp_c, power_w, waist_m):
    T = temp_c + 273.15
    # Keep tests fast with a representative velocity grid that still hits resonance.
    full = zeeman.prepare_response(
        opd, T=T, pump_power_W=power_w, pump_waist_m=waist_m,
        velocity_step=8.0, velocity_cutoff=4.0, mirror_pump=False,
    )
    fast = zeeman.prepare_response(
        opd, T=T, pump_power_W=power_w, pump_waist_m=waist_m,
        velocity_step=8.0, velocity_cutoff=4.0, mirror_pump=True,
    )
    np.testing.assert_allclose(fast.pump_state, full.pump_state, rtol=1e-7, atol=5e-12)
    assert fast.diagnostics["max_pump_normalized_residual"] <= 1e-11
    expected_min_eig = float(np.min(np.linalg.eigvalsh(fast.pump_state)))
    assert fast.diagnostics["minimum_pump_eigenvalue"] == pytest.approx(expected_min_eig, rel=1e-12, abs=1e-15)

    # Test both serial (< 32) and parallel (>= 32) sweeps
    for delta_mhz in (np.array([-16.0, 8.0, 26.0]), np.linspace(-80.0, 80.0, 35)):
        delta_rad = delta_mhz * 2.0 * np.pi * 1e6
        ref = zeeman.evaluate_prepared(
            full, delta_rad, method="direct", use_mirror_symmetry=False, return_velocity_chi=True,
        )
        ref_same = zeeman.evaluate_prepared(
            fast, delta_rad, method="direct", use_mirror_symmetry=False, return_velocity_chi=True,
        )
        tri = zeeman.evaluate_prepared(
            fast, delta_rad, method=zeeman.OPTICAL_ELIMINATION, return_velocity_chi=True,
        )
        assert tri.diagnostics["optical_elimination_used"]
        assert tri.diagnostics["max_response_normalized_residual"] <= 1e-11
        assert _rel_err(tri.chi_matrix, ref.chi_matrix) <= 1e-12
        assert _rel_err(tri.chi_matrix, ref_same.chi_matrix) <= 1e-12
        assert _rel_err(tri.velocity_chi_matrix, ref_same.velocity_chi_matrix) <= 1e-12
        assert _rel_err(tri.velocity_chi_matrix, ref.velocity_chi_matrix) <= 1e-9


def test_long_angled_gain_and_nf_parity():
    scheme = FWMScheme()
    params = dict(
        scheme.defaults(),
        seeded_gain_model="zeeman24_b0",
        temp_c=150.0,
        cell_mm=25.0,
        seeded_angle_deg=0.8,
        two_photon_detuning_mhz=8.0,
    )
    raw = gain.context_from_params(params, legacy_hz_first=True)
    delta = np.array([-40.0, -8.0, 0.0, 8.0, 40.0])

    resolved_fast = gain.build_response(raw, delta, velocity_step=8.0, velocity_cutoff=4.0, method=zeeman.OPTICAL_ELIMINATION)
    resolved_direct = gain.build_response(raw, delta, velocity_step=8.0, velocity_cutoff=4.0, method="direct")

    gains_fast = readout.zeeman_reference_gains(raw, resolved_fast)
    gains_direct = readout.zeeman_reference_gains(raw, resolved_direct)
    np.testing.assert_allclose(gains_fast["G_s"], gains_direct["G_s"], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(gains_fast["G_c"], gains_direct["G_c"], rtol=1e-12, atol=1e-14)

    _, kp, kc = scheme.defaults(), None, None
    from gabes.schemes import fwm
    _, kp, kc = fwm.seeded_option_a_wavenumbers(raw["D_GHz"], resolved_fast["probe_axis_GHz"])
    source = dict(raw, omega_probe_rad_s=zeeman.constants.C_LIGHT * kp,
                  omega_conjugate_rad_s=zeeman.constants.C_LIGHT * kc)
    nf_fast = readout._zeeman_jasperse(source, params, gains_fast)["NF_dB"]
    nf_direct = readout._zeeman_jasperse(source, params, gains_direct)["NF_dB"]
    np.testing.assert_allclose(nf_fast, nf_direct, rtol=1e-11, atol=1e-12, equal_nan=True)


def test_dense_fallback_when_tridiagonal_disabled_or_numpy_only():
    prep = zeeman.prepare_response(
        0.9, T=380.15, pump_power_W=0.6, pump_waist_m=530e-6,
        velocities=[-200.0, -10.0, 20.0, 200.0], velocity_weights=[0.1, 0.4, 0.3, 0.2],
        mirror_pump=True,
    )
    blocks = zeeman._direct_blocks(prep, True)
    base, dopp, src, ro, _ = blocks[0]
    i, j = np.divmod(prep.model.sectors[-1], zeeman.N_LEVELS)
    mask = (i < zeeman.N_GROUND) != (j < zeeman.N_GROUND)
    ri = i[~mask]
    recipe_tri = optical.prepare_blocks(
        base, dopp, ro, mask,
        retained_m=prep.model.level_m[ri],
        retained_is_ee=(ri >= zeeman.N_GROUND).astype(np.int64),
    )
    assert recipe_tri.tridiagonal is not None
    recipe_dense = replace(recipe_tri, tridiagonal=None)

    rhs_ret = np.ascontiguousarray(-src[:, ~mask])
    rhs_opt = np.ascontiguousarray(-src[:, mask])
    freqs = -zeeman.constants.OMEGA_HF + np.array([-16.0, 0.0, 16.0]) * 2.0 * np.pi * 1e6

    out_tri, raw_tri, res_tri = optical.evaluate(
        recipe_tri, rhs_ret, rhs_opt, prep.delta_eff_axis_rad_s,
        prep.frequency_doppler_scale, prep.velocity_weights, freqs, True,
    )
    out_dense, raw_dense, res_dense = optical.evaluate(
        recipe_dense, rhs_ret, rhs_opt, prep.delta_eff_axis_rad_s,
        prep.frequency_doppler_scale, prep.velocity_weights, freqs, True,
    )
    with kernels.numpy_only():
        out_np, raw_np, res_np = optical.evaluate(
            recipe_tri, rhs_ret, rhs_opt, prep.delta_eff_axis_rad_s,
            prep.frequency_doppler_scale, prep.velocity_weights, freqs, True,
        )

    assert max(res_tri, res_dense, res_np) <= 1e-11
    assert _rel_err(out_tri, out_dense) <= 1e-12
    assert _rel_err(out_np, out_dense) <= 1e-12
    assert _rel_err(raw_tri, raw_dense) <= 1e-12
    assert _rel_err(raw_np, raw_dense) <= 1e-12


def test_row_residual_triggers_dense_fallback(monkeypatch):
    prep = zeeman.prepare_response(
        0.9, T=380.15, pump_power_W=0.6, pump_waist_m=530e-6,
        velocities=[-50.0, 50.0], velocity_weights=[0.5, 0.5], mirror_pump=True,
    )
    blocks = zeeman._direct_blocks(prep, True)
    base, dopp, src, ro, _ = blocks[0]
    i, j = np.divmod(prep.model.sectors[-1], zeeman.N_LEVELS)
    mask = (i < zeeman.N_GROUND) != (j < zeeman.N_GROUND)
    ri = i[~mask]
    recipe = optical.prepare_blocks(
        base, dopp, ro, mask,
        retained_m=prep.model.level_m[ri],
        retained_is_ee=(ri >= zeeman.N_GROUND).astype(np.int64),
    )
    rhs_ret = np.ascontiguousarray(-src[:, ~mask])
    rhs_opt = np.ascontiguousarray(-src[:, mask])
    freqs = -zeeman.constants.OMEGA_HF + np.array([-10.0, 10.0]) * 2.0 * np.pi * 1e6

    expected_out, expected_raw, _ = optical.evaluate(
        replace(recipe, tridiagonal=None), rhs_ret, rhs_opt, prep.delta_eff_axis_rad_s,
        prep.frequency_doppler_scale, prep.velocity_weights, freqs, True,
    )

    # Inject a corrupted residual on row 0 to force dense replay on row 0 only.
    real_serial = optical._solve_tridiag_serial

    def fake_serial(*args, **kwargs):
        avg, raw, res = real_serial(*args, **kwargs)
        avg[0] = np.nan
        res[0] = 1.0
        return avg, raw, res

    monkeypatch.setattr(optical, "_solve_tridiag_serial", fake_serial)
    repaired_out, repaired_raw, repaired_res = optical.evaluate(
        recipe, rhs_ret, rhs_opt, prep.delta_eff_axis_rad_s,
        prep.frequency_doppler_scale, prep.velocity_weights, freqs, True,
    )
    assert np.isfinite(repaired_out).all()
    assert repaired_res <= 1e-11
    assert _rel_err(repaired_out, expected_out) <= 1e-12
    assert _rel_err(repaired_raw, expected_raw) <= 1e-12


def test_disabled_numba_subprocess_parity():
    script = textwrap.dedent("""
        import sys
        import numpy as np
        from gabes import fwm_zeeman_response as zeeman, _fwm_zeeman_optical as optical

        assert not optical.NUMBA_AVAILABLE
        prep = zeeman.prepare_response(
            0.9, T=380.15, pump_power_W=0.6, pump_waist_m=530e-6,
            velocities=[-100.0, 100.0], velocity_weights=[0.4, 0.6], mirror_pump=True,
        )
        delta = np.array([-16.0, 16.0]) * 2.0 * np.pi * 1e6
        opt = zeeman.evaluate_prepared(prep, delta, method=zeeman.OPTICAL_ELIMINATION)
        direct = zeeman.evaluate_prepared(prep, delta, method="direct", use_mirror_symmetry=False)
        rel = np.max(np.abs(opt.chi_matrix - direct.chi_matrix)) / np.max(np.abs(direct.chi_matrix))
        assert rel <= 1e-12
        assert "numba" not in sys.modules
    """)
    subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "GABES_DISABLE_NUMBA": "1"},
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        timeout=120,
    )


def test_v4_non_mirror_offgrid_guard_and_cold_cache_dir(tmp_path):
    # 1. Non-mirror prepare_pump (mirror_pump=False) + non-mirror direct vs elimination parity
    v_off = np.array([-220.0, -70.0, 40.0, 190.0])
    w_off = np.array([0.1, 0.4, 0.35, 0.15])
    delta = np.array([-18.0, 8.0]) * 2.0 * np.pi * 1e6
    prep_m = zeeman.prepare_response(
        0.9, T=380.15, pump_power_W=0.55, pump_waist_m=530e-6,
        velocities=v_off, velocity_weights=w_off, mirror_pump=True,
    )
    prep_d = zeeman.prepare_response(
        0.9, T=380.15, pump_power_W=0.55, pump_waist_m=530e-6,
        velocities=v_off, velocity_weights=w_off, mirror_pump=False,
    )
    opt = zeeman.evaluate_prepared(prep_m, delta, method=zeeman.OPTICAL_ELIMINATION)
    direct = zeeman.evaluate_prepared(prep_d, delta, method="direct", use_mirror_symmetry=False)
    assert _rel_err(opt.chi_matrix, direct.chi_matrix) <= 1e-12

    # 2. compute_mean_pump=False guard & identical chi / pump_state
    omitted = zeeman.evaluate_prepared(
        prep_m, delta, method=zeeman.OPTICAL_ELIMINATION,
        return_velocity_chi=True, compute_mean_pump=False,
    )
    with pytest.raises(ValueError, match="compute_mean_pump=False"):
        _ = omitted.mean_pump_state
    full = zeeman.evaluate_prepared(
        prep_m, delta, method=zeeman.OPTICAL_ELIMINATION, return_velocity_chi=True,
    )
    assert _rel_err(omitted.velocity_chi_matrix, full.velocity_chi_matrix) == 0.0
    assert _rel_err(omitted.pump_state, full.pump_state) == 0.0

    # 3. Cold NUMBA_CACHE_DIR subprocess verifying zero stale-cache dispatcher refs
    script = textwrap.dedent("""
        import numpy as np
        from gabes import fwm_zeeman_scan as scan, fwm_experiment_noise as en
        from gabes.schemes import fwm
        from gabes.schemes.fwm import detuning_map as dmap

        p = dict(fwm.FWMScheme().defaults(), temp_c=107.0)
        m = scan.map_scan(p, opd_ghz=[0.8, 0.9], delta_mhz=[-8.0, 0.0])
        pt = dmap._inspect_point(p, -8.0, 0.9)
        idx = int(np.argmin(np.abs(m["opd_ghz"] - 0.9)))
        assert np.isfinite(pt["NF_dB"])
        gp = np.linspace(1.2, 18.0, 20)
        gc = gp - 1.0
        noise = en.experimental_jasperse_readout({}, p, gains={"G_s": gp, "G_c": gc})
        assert np.all(np.isfinite(noise["NF_dB"]))
    """)
    env = dict(os.environ, NUMBA_CACHE_DIR=str(tmp_path / "cold_nb_cache"))
    env.pop("GABES_DISABLE_NUMBA", None)
    subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        timeout=120,
    )


def test_candidate2_sources_bit_identical_to_full_commutator():
    from gabes import core

    with core.blas_single_thread():
        for mirror in (True, False):
            for omega in (0.0, 2.0 * np.pi * 1e7):
                prep = zeeman.prepare_pump(
                    omega, np.linspace(-1e9, 1e9, 32), T=380.15, mirror_pump=mirror,
                )
                rho = prep.pump_state
                lower = prep.model.weak_coupling
                pert = np.stack((0.5 * lower.conj().T, 0.5 * lower))
                naive = (
                    -1j * (pert[:, None, :, :] @ rho[None, :, :, :] - rho[None, :, :, :] @ pert[:, None, :, :])
                ).transpose(1, 2, 3, 0).reshape(len(rho), zeeman.N_LEVELS ** 2, 2)
                for q in (-1, 1):
                    expected = naive[:, prep.model.sectors[q], :]
                    assert np.array_equal(prep.sources[q], expected)
