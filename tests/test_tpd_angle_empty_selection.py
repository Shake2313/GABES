"""TPD/angle detail scans save and finish with empty selections (DAG R15)."""
import types

import numpy as np
import pytest

from gabes_lab.pipelines.squeezing import scan_squeezing_tpd_angle_detail as scan

# 1 Δ × 1 T × 2 angles × 3 δ; angle 0.32° is the default panel.
CONFIG = scan.ScanConfig("test", np.array([0.9]), np.array([121.0]), np.array([0.32, 0.5]),
                         np.array([-10.0, 0.0, 10.0]), 0.9, 121.0)


def stub(monkeypatch, tmp_path, gap_by_angle):
    finished = []

    def start_run(*_args, **_kwargs):
        return types.SimpleNamespace(dir=tmp_path, finish=lambda: finished.append(True))

    def group(config, i_delta, i_temp):
        size = config.two_photon_axis_mhz.size
        return [dict(i_delta=i_delta, i_temp=i_temp, i_angle=i, xi=np.full(size, -7.0),
                     Gs=np.full(size, 3.0), Gc=np.full(size, 3.0 - gap_by_angle[i]),
                     delta_k_z=np.zeros(size), od_conj=np.zeros(size), od_probe=np.zeros(size),
                     segment_od=0.0, pump_scatter=0.0, od_pump=0.0,
                     spatial_overlap_min=1.0, phase_max_change=0.0)
                for i in range(config.angle_axis_deg.size)]

    monkeypatch.setattr(scan, "start_run", start_run)
    monkeypatch.setattr(scan, "_compute_delta_temperature", group)
    return finished


def test_all_rejected_scan_still_saves_and_finishes(monkeypatch, tmp_path, capsys):
    finished = stub(monkeypatch, tmp_path, {0: 0.0, 1: 0.0})   # gap 0 fails the gate
    scan.run(CONFIG)
    saved = np.load(tmp_path / "squeezing_tpd_angle_detail.npz")
    assert finished == [True]
    assert not saved["trusted"].any()
    np.testing.assert_array_equal(saved["best_idx"], [-1, -1, -1, -1])
    np.testing.assert_array_equal(saved["default_angle_idx"], [-1, -1, -1, -1])
    assert saved["summary_available"].tolist() == [False, False, True]
    assert np.isnan(saved["summary_values"][0]).all()
    assert "no valid point" in capsys.readouterr().out
    assert (tmp_path / "squeezing_frontier_ideal_test_tpd_angle_detail.png").exists()


def test_empty_default_panel_with_a_valid_other_angle(monkeypatch, tmp_path):
    finished = stub(monkeypatch, tmp_path, {0: 0.0, 1: 1.0})   # only 0.5° passes
    scan.run(CONFIG)
    saved = np.load(tmp_path / "squeezing_tpd_angle_detail.npz")
    assert finished == [True]
    assert saved["summary_available"].tolist() == [True, False, True]
    assert saved["best_idx"][2] == 1                          # the 0.5° angle
    np.testing.assert_array_equal(saved["default_angle_idx"], [-1, -1, -1, -1])
    assert saved["summary_values"][0][4] == -7.0


def test_validity_gates_are_unchanged(monkeypatch, tmp_path):
    stub(monkeypatch, tmp_path, {0: 1.0, 1: 1.0})
    scan.run(CONFIG)
    saved = np.load(tmp_path / "squeezing_tpd_angle_detail.npz")
    # Edge δ samples stay excluded; only the middle δ is trusted.
    assert saved["trusted"][0, 0, :, :].tolist() == [[False, True, False], [False, True, False]]
    assert saved["summary_available"].all()
