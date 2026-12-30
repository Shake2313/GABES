"""Scanner conventions and same-engine historical replay contracts."""

import importlib.util
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

from gabes import observables
from gabes.schemes import fwm
from gabes_lab.pipelines.squeezing import (
    scan_squeezing_delta_T as delta,
    scan_squeezing_theory_max as theory,
    scan_squeezing_tpd_angle_detail as angle,
    scan_squeezing_v6_tolerance as v6,
)


@pytest.fixture
def frontier(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    path = root / ".agents/skills/fwm-squeezing-frontier/scripts/scan_squeezing_frontier.py"
    spec = importlib.util.spec_from_file_location("frontier_replay", path)
    scanner = importlib.util.module_from_spec(spec)
    monkeypatch.syspath_prepend(str(root))
    spec.loader.exec_module(scanner)
    return scanner


def test_delta_t_uses_the_engine_spectrum(monkeypatch):
    monkeypatch.setattr(delta, "DELTA_GHZ", np.array([0.9]))
    monkeypatch.setattr(delta, "TEMP_C", np.array([121.0]))
    monkeypatch.setattr(delta, "COARSE_POINTS", 41)
    monkeypatch.setattr(delta, "RESPONSE_METHOD", fwm.RESPONSE_POLE)
    # The frozen-pump + post-hoc cap replay was retired on 2026-12-08.
    assert not hasattr(delta, "_best_from_tables")
    center = fwm.branch_center_GHz(0.9, delta.BRANCH)
    spec = fwm.compute_spectrum(
        0.9, T=394.15, P_pump=delta.P_PUMP, P_probe=delta.P_SEED,
        line_strength=delta.LINE_STRENGTH, loss_frac=delta.LOSS_FRAC, qe=delta.QE,
        coarse_points=41, fine_points=0, scan_min=center - delta.WINDOW_GHZ,
        scan_max=center + delta.WINDOW_GHZ, response_method=fwm.RESPONSE_POLE,
        velocity_measure="exact", velocity_step=1.0, velocity_cutoff=4.0, floquet_order=3)
    i = np.nanargmin(spec["gain_referred_noise_dB"])
    expected_engine = np.array([spec["gain_referred_noise_dB"][i], spec["G_s"][i],
                                spec["G_c"][i], (spec["probe_axis_GHz"][i] - center) * 1e3])
    actual_engine = np.asarray(delta.run_grid()).reshape(-1)
    np.testing.assert_allclose(actual_engine, expected_engine, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("historical_replay", [True, False])
def test_frontier_uses_engine_noise_and_replays_original_grid(frontier, historical_replay):
    d, temperature, window, qe = 0.9, 394.15, 0.7, 0.86
    ref, _ = frontier.load_reference()
    center = fwm.branch_center_GHz(d, -1)
    grid = (5.0, 3.0) if historical_replay else (1.0, 4.0)
    engine_options = (dict(qe=fwm.QE_DETECTOR) if historical_replay else
                      dict(qe=qe, response_method=fwm.RESPONSE_POLE, velocity_measure="exact"))
    spec = fwm.compute_spectrum(
        d, T=temperature, P_pump=ref["P_pump"], P_probe=ref["P_probe"],
        line_strength=ref["line_strength"], loss_frac=ref["loss_frac"],
        coarse_points=41, fine_points=0, scan_min=center-window, scan_max=center+window,
        velocity_step=grid[0], velocity_cutoff=grid[1], branch=-1,
        model_fidelity=fwm.FIDELITY_ULTRA, **engine_options)
    gs, gc, noise = spec["G_s"], spec["G_c"], spec["gain_referred_noise_dB"]
    if historical_replay:
        noise = fwm.seeded_balanced_gain_noise_dB(
            gs, gc, spec["eta"], spec["eta"],
            seed_excess_noise=spec["hardened_noise"]["pump_scatter_noise"])
    gap = gs - gc
    eligible = np.isfinite(noise) & (gap >= frontier.GAP_MIN) & (gap <= frontier.GAP_MAX)
    assert eligible.any()
    idx = np.nanargmin(np.where(eligible, noise, np.inf))

    actual = frontier.best_squeezing(
        d, temperature, ref, window, 41, *grid, -1, frontier.FIDELITY_KW["ultra"],
        qe=qe, historical_replay=historical_replay)
    np.testing.assert_array_equal([actual["G_s"], actual["G_c"]], [gs[idx], gc[idx]])
    if historical_replay:
        hn = spec["hardened_noise"]
        od = spec["segment_absorption_od"]
        od_s, od_c = hn["od_probe_lin_arr"][idx], hn["od_conj_arr"][idx]
        eta = qe * (1.0 - ref["loss_frac"])
        eta_s, eta_c = eta * np.exp(-(od + od_s)), eta * np.exp(-od_c)
        var = observables.balanced_twin_beam_noise(
            gs[idx], gc[idx], eta_s, eta_c, reference_weight="dc")
        expected = 10.0 * np.log10(max(var + hn["pump_scatter_noise"], 1e-30))
        value = frontier.squeezing_map(
            actual["G_s"], actual["G_c"], actual["seg_od"], eta,
            od_conj=actual["od_conj"], od_probe=actual["od_probe"],
            pump_scatter=actual["pump_scatter"])
        # The replay and the reference reach the same value by different operation
        # orders; with the G1 line data they can differ by one ulp on some platforms
        # (Linux, NumPy 2.5), so compare within a few ulps instead of byte for byte.
        np.testing.assert_allclose(value, expected, rtol=1e-14, atol=0.0)
    else:
        assert actual["gain_noise_db"] == noise[idx]
        no_loss = observables.seeded_dc_readout(
            gs[idx], gc[idx], qe, qe,
            reference_excess_noise=spec["hardened_noise"]["pump_scatter_noise"])
        assert actual["gain_noise_qe_db"] == no_loss.readout_db


def test_frontier_excludes_a_scan_without_any_available_sql(frontier, monkeypatch):
    def spectrum(_d, **kwargs):
        axis = np.linspace(kwargs["scan_min"], kwargs["scan_max"], 5)
        unavailable = np.full(5, np.nan)
        return dict(probe_axis_GHz=axis, G_s=np.ones(5), G_c=np.zeros(5),
                    gain_referred_noise_dB=unavailable,
                    gain_referred_noise_status=np.full(5, "UNAVAILABLE_DC_SQL"),
                    legacy_gain_diagnostic={"unmasked_noise_dB": unavailable},
                    hardened_noise={"pump_scatter_noise": 0.0})

    monkeypatch.setattr(fwm, "compute_spectrum", spectrum)
    ref, _ = frontier.load_reference()
    result = frontier.best_squeezing(0.9, 394.15, ref, 0.7, 5, 1.0, 4.0, -1,
                                     frontier.FIDELITY_KW["ultra"])
    assert result["gap_bad"] and not result["power_rejected"]
    assert np.isnan([result[key] for key in ("gain_noise_db", "gain_noise_qe_db", "floor_check_db")]).all()


@pytest.mark.parametrize("raw_noise, failure", [
    (0.4, "raw optical gains exceeded the pump-plus-seed power budget"),
    (-14.0, "points fall BELOW the detection floor"),
])
def test_frontier_guards_check_even_rejected_readouts(frontier, monkeypatch, tmp_path,
                                                      capsys, raw_noise, failure):
    def spectrum(d, **kwargs):
        axis = np.linspace(kwargs["scan_min"], kwargs["scan_max"], 5)
        bad = d < 0.0
        status = np.full(5, "UPSTREAM_REJECTED" if bad else "AVAILABLE_EFFECTIVE_ONLY")
        return dict(probe_axis_GHz=axis, G_s=np.full(5, 0.2 if bad else 3.0),
                    G_c=np.full(5, 1e9 if bad else 2.0),
                    gain_referred_noise_dB=np.full(5, np.nan) if bad else np.array([0., 0., -1., 0., 0.]),
                    gain_referred_noise_status=status,
                    legacy_gain_diagnostic={"unmasked_noise_dB": np.full(5, raw_noise if bad else -1.0)},
                    hardened_noise={"pump_scatter_noise": 0.0})

    monkeypatch.setattr(fwm, "compute_spectrum", spectrum)
    out = tmp_path / "frontier"
    monkeypatch.setattr(sys, "argv", ["scan_squeezing_frontier.py", "--opd-min", "-1", "--opd-max", "1",
                                   "--opd-step", "2", "--t-min", "120", "--t-max", "120", "--jobs", "1",
                                   "--coarse", "5", "--no-plot", "--out", str(out)])
    frontier.main()
    assert f"VERDICT: FAIL -- {failure}" in capsys.readouterr().out
    with np.load(out / "squeezing_frontier.npz") as scan:
        assert scan["power_rejected"].tolist() == [[True], [False]]
        assert scan["gap_bad"].tolist() == [[True], [False]]
        assert scan["opt_iD"] == 1
        assert np.isnan(scan["xi_dB"][0, 0]) and np.isnan(scan["xi_qe_dB"][0, 0])
        assert scan["xi_floor_check_dB"][0, 0] == raw_noise


def test_v6_loss_sweep_matches_engine_at_base_and_replays_detected_scatter():
    loss_axis = np.array([0.0, v6.LOSS0, 0.775])
    sol = v6._solve(0.9, 121.0, v6.P_PROBE0, coarse=41)
    _, best = v6._readouts(sol)
    idx = best["idx"]
    default = v6._xi_of_loss(sol, idx, loss_axis)
    assert default[1] == pytest.approx(sol["xi"][idx], rel=1e-13, abs=1e-13)

    eta = v6.QE * (1.0 - loss_axis)
    eta_s = eta * np.exp(-(sol["seg_od"] + sol["od_probe"][idx]))
    eta_c = eta * np.exp(-sol["od_conj"][idx])
    original = np.array([
        10.0 * np.log10(max(observables.balanced_twin_beam_noise(
            sol["Gs"][idx], sol["Gc"][idx], es, ec, reference_weight="dc")
            + sol["pump_scatter"], 1e-30))
        for es, ec in zip(eta_s, eta_c, strict=True)
    ])
    replay = v6._xi_of_loss(sol, idx, loss_axis, historical_replay=True)
    assert replay.tobytes() == original.tobytes()
    assert replay[1] != default[1]


def test_angle_and_theory_replay_solver_options(monkeypatch):
    calls = []

    def compute(_d, **kwargs):
        calls.append(kwargs)
        detuning = np.linspace(kwargs["scan_min"], kwargs["scan_max"], kwargs["coarse_points"])
        return dict(probe_axis_GHz=detuning, gain_referred_noise_dB=np.full(detuning.size, -1.0),
                    G_s=np.full(detuning.size, 3.0), G_c=np.full(detuning.size, 2.0),
                    delta_k_z=np.zeros(detuning.size), hardened_noise=None,
                    G_s_smallsignal_peak=3.0, pump_depletion_cap=10.0)

    monkeypatch.setattr(fwm, "compute_spectrum", compute)
    monkeypatch.setattr(theory, "RESPONSE_METHOD", fwm.RESPONSE_POLE)
    config = angle.ScanConfig("v6", np.array([0.9]), np.array([121.0]), np.array([0.3]),
                              np.array([-550.0, 0.0, 550.0]), 0.9, 121.0)
    angle._compute_one(config, 0, 0, 0)
    angle._compute_one(replace(config, historical_replay=True, velocity_step=4.0,
                               velocity_cutoff=3.0), 0, 0, 0)
    new = theory.deepest_point(0.9, 394.15, coarse=3)
    replay = theory.deepest_point(
        0.9, 394.15, coarse=3, vstep=3.0, vcut=3.0, historical_replay=True)
    assert [(c["response_method"], c["velocity_measure"]) for c in calls] == [
        (fwm.RESPONSE_POLE, "exact"), (fwm.RESPONSE_GRID, "truncated"),
        (fwm.RESPONSE_POLE, "exact"), (fwm.RESPONSE_POLE, "truncated"),
    ]
    assert calls[2]["qe"] == 1.0
    assert calls[3]["qe"] == theory.QE
    # The conservative objective selects δ; S_ideal_dB is the ideal law there (DAG R12).
    assert new["objective"] == theory.OBJECTIVE_CONSERVATIVE and new["objective_dB"] == -1.0
    assert new["S_ideal_dB"] == observables.gain_referred_noise_dB(3.0, 2.0, 1.0)
    assert replay["objective"] == theory.OBJECTIVE_IDEAL
    assert replay["S_ideal_dB"] == replay["objective_dB"] == observables.gain_referred_noise_dB(3.0, 2.0, 1.0)


def test_angle_reuses_only_the_historical_atomic_grid(monkeypatch):
    config = angle.ScanConfig("v6", np.array([-1.5]), np.array([110.]), np.array([.32, .4]),
                              np.array([-300., -280., -260.]), -1.5, 110.,
                              *angle.HISTORICAL_VELOCITY_GRID, historical_replay=True)
    calculate = fwm.chi_matrix_table
    calls = []

    def counted(*args, **kwargs):
        calls.append(kwargs["n_f"])
        return calculate(*args, **kwargs)

    monkeypatch.setattr(fwm, "chi_matrix_table", counted)
    with angle.blas_single_thread():
        independent = angle._compute_one(config, 0, 0, 1)
        one_angle = calls.copy()
        calls.clear()
        with angle._reuse_atomic_tables():
            rows = angle._compute_delta_temperature(config, 0, 0)
    assert calls == one_angle and calls
    for key in ("xi", "Gs", "Gc", "delta_k_z"):
        np.testing.assert_array_equal(rows[1][key], independent[key])


def test_angle_lab_plot_and_summary_share_original_indices(monkeypatch, tmp_path):
    import matplotlib.pyplot as plt

    internal = np.array([-300., -290., -280., -270., -260.])
    config = angle.ScanConfig("v6", np.array([-1.5, -1.4]), np.array([108., 110.]),
                              np.array([.32, .4]), internal, -1.5, 110.)
    noise = np.array([[-13., -14., -15., -16., -17.], [-17., -18., -15., -14., -13.]])

    def spectrum(_d, **kw):
        axis = np.linspace(kw["scan_min"], kw["scan_max"], kw["coarse_points"])
        i = int(kw["pump_probe_angle_deg"] > .32)
        return dict(probe_axis_GHz=axis, gain_referred_noise_dB=noise[i],
                    G_s=np.full(5, 3.), G_c=np.full(5, 2.), delta_k_z=np.zeros(5), hardened_noise=None)

    monkeypatch.setattr(fwm, "compute_spectrum", spectrum)
    monkeypatch.setattr(plt.Figure, "savefig", lambda *_a, **_kw: None)
    angle.run(config, out=tmp_path / "angle")
    with np.load(tmp_path / "angle" / "squeezing_tpd_angle_detail.npz") as scan:
        np.testing.assert_array_equal(scan["tpd_mhz"], internal)
        np.testing.assert_array_equal(scan["lab_tpd_mhz"], -internal)
        np.testing.assert_allclose(scan["f_eom_mhz"], 3035.732439 - internal, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(scan["xi_dB"][0, 0], noise)
        assert scan["summary_values"].shape == (3, 11)
        np.testing.assert_array_equal(scan["summary_values"][:, 3], [-290., -270., -290.])
        np.testing.assert_array_equal(scan["summary_lab_tpd_mhz"], [290., 270., 290.])
        np.testing.assert_array_equal(scan["summary_f_eom_mhz"], scan["f_eom_mhz"][[1, 3, 1]])
    fig = plt.gcf()
    try:
        image = fig.axes[0].images[0]
        assert list(image.get_extent()[2:]) == [260., 300.]
        np.testing.assert_array_equal(image.get_array()[1:-1], noise[:, -2:0:-1].T)
        assert fig.axes[0].collections[0].get_offsets()[0, 1] == 290.
        assert [t.get_text() for t in fig.axes[1].texts] == ["270", "290"]
    finally:
        plt.close(fig)


def test_v6_asymmetric_lab_drift_preserves_saved_order(monkeypatch, tmp_path):
    internal = np.array([-300., -290., -280., -270., -260.])
    xi = np.array([0., -1., -3., -2., 0.])
    gap = np.array([.25, .75, 1., 1.25, 1.5])
    record = v6.start_run
    monkeypatch.setattr(v6, "start_run", lambda *a, **kw: record(*a, out=tmp_path / "v6", **kw))
    monkeypatch.setattr(sys, "argv", ["scan_squeezing_v6_tolerance.py"])
    for key in ("OPD_AXIS_GHZ", "TEMP_AXIS_C", "PPROBE_FACTORS"):
        monkeypatch.setattr(v6, key, getattr(v6, key)[:1])
    monkeypatch.setattr(v6, "_solve", lambda *a, **kw: dict(
        tpd_mhz=internal, xi=xi, Gs=2.+gap, Gc=np.full(5, 2.), pump_scatter=0.))

    def check_plot(_, scans, table, plotted_gap, trust, *args):
        name, axis, y, center, _unit = scans[1]
        assert name == "Lab TPD [MHz]" and center == 280.
        np.testing.assert_array_equal(axis, -internal[::-1])
        np.testing.assert_array_equal(y, xi[::-1])
        np.testing.assert_array_equal(plotted_gap, gap[::-1])
        np.testing.assert_array_equal(trust[name], [True, True, True, True, False])
        assert table[name][.5] == (275., 282.5)

    monkeypatch.setattr(v6, "_plot", check_plot)
    v6.main()
    with np.load(tmp_path / "v6" / "squeezing_v6_tolerance.npz") as scan:
        assert scan["center"][2] == -280.
        np.testing.assert_array_equal(scan["tpd_mhz"], internal)
        np.testing.assert_array_equal(scan["xi_tpd"], xi)
        np.testing.assert_array_equal(scan["gap_tpd"], gap)
        np.testing.assert_array_equal(scan["lab_tpd_mhz"], -internal)
        np.testing.assert_allclose(scan["f_eom_mhz"], 3035.732439 - internal, rtol=0, atol=1e-12)
