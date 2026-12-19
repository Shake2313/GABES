"""Theory-max scan: δ objective vs ideal-law η report (DAG R12)."""
import numpy as np
import pytest

from gabes import observables
from gabes.schemes import fwm
from gabes_lab.pipelines.squeezing import scan_squeezing_theory_max as theory

# Review case: three δ samples with gains (3,2), (2,1), (5,3) at Δ=0.9 GHz,
# 394.15 K; the conservative readout uses the real seeded_dc_readout with the
# pump-scatter excess noise N=0.02987267.
GAINS = np.array([[3., 2.], [2., 1.], [5., 3.]])
SCATTER = .02987267


def stub(objective):
    def compute(_d, **kwargs):
        detuning = np.linspace(kwargs["scan_min"], kwargs["scan_max"], kwargs["coarse_points"])
        return dict(probe_axis_GHz=detuning, gain_referred_noise_dB=np.asarray(objective, float),
                    G_s=GAINS[:, 0].copy(), G_c=GAINS[:, 1].copy(),
                    G_s_smallsignal_peak=5.0, pump_depletion_cap=10.0)
    return compute


def conservative():
    return observables.seeded_dc_readout(GAINS[:, 0], GAINS[:, 1], 1.0, 1.0,
                                         reference_excess_noise=SCATTER).readout_db


def test_conservative_objective_and_ideal_report_are_kept_apart(monkeypatch):
    objective = conservative()
    monkeypatch.setattr(fwm, "compute_spectrum", stub(objective))
    new = theory.deepest_point(.9, 394.15, coarse=3)
    replay = theory.deepest_point(.9, 394.15, coarse=3, historical_replay=True)
    i = int(np.nanargmin(objective))
    assert new["objective"] == theory.OBJECTIVE_CONSERVATIVE
    assert new["objective_dB"] == pytest.approx(-6.385127, abs=5e-7)
    assert new["S_ideal_dB"] == pytest.approx(-6.989700, abs=5e-7)
    assert (new["G_s"], new["G_c"]) == tuple(GAINS[i])
    assert replay["objective"] == theory.OBJECTIVE_IDEAL
    assert replay["objective_dB"] == replay["S_ideal_dB"] == pytest.approx(-6.989700, abs=5e-7)
    # Same minimum index here; the two formulas still differ by 0.6 dB.
    assert new["delta_mhz"] == replay["delta_mhz"]


def test_objective_can_select_a_different_point_than_the_ideal_law(monkeypatch):
    # A budget mask hides the (3,2) row; the conservative objective then picks (5,3).
    objective = conservative()
    objective[:2] = np.nan
    monkeypatch.setattr(fwm, "compute_spectrum", stub(objective))
    new = theory.deepest_point(.9, 394.15, coarse=3)
    assert (new["G_s"], new["G_c"]) == (5.0, 3.0) and new["valid_points"] == 1
    assert new["S_ideal_dB"] == observables.intensity_difference_squeezing_dB(5.0, 3.0, 1.0)
    assert theory.deepest_point(.9, 394.15, coarse=3, historical_replay=True)["G_s"] == 3.0


def test_all_gap_point_is_a_nan_record_not_an_error(monkeypatch):
    monkeypatch.setattr(fwm, "compute_spectrum", stub(np.full(3, np.nan)))
    record = theory.deepest_point(.9, 394.15, coarse=3)
    assert record["valid"] is False and record["valid_points"] == 0
    assert np.isnan(record["objective_dB"]) and np.isnan(record["S_ideal_dB"])


def test_eta_report_skips_gaps_and_handles_an_all_gap_grid(capsys):
    shape = (theory.DELTA_GHZ.size, theory.TEMP_C.size)
    gs, gc, delta = (np.full(shape, np.nan) for _ in range(3))
    S = theory.report_eta("test", theory.ETA_QE, gs, gc, delta)
    assert np.all(np.isnan(S)) and "no valid point" in capsys.readouterr().out
    gs[0, 0], gc[0, 0], delta[0, 0] = 3., 2., 1.
    S = theory.report_eta("test", theory.ETA_QE, gs, gc, delta)
    assert S[0, 0] == observables.intensity_difference_squeezing_dB(3., 2., theory.ETA_QE)
    assert "objective-selected" in capsys.readouterr().out
