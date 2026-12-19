"""Theory-max scan: matched selection and report objective (DAG R12v)."""
import numpy as np
import pytest

from gabes import observables
from gabes.schemes import fwm
from gabes_lab.pipelines.squeezing import scan_squeezing_theory_max as theory


def stub(spectra):
    """spectra: T_K -> (gains (n,2), pump-scatter noise)."""
    def compute(_d, **kwargs):
        gains, scatter = spectra[round(kwargs["T"], 2)]
        detuning = np.linspace(kwargs["scan_min"], kwargs["scan_max"], len(gains))
        Gs, Gc = gains[:, 0].copy(), gains[:, 1].copy()
        allowance = 1 + kwargs["P_pump"] / kwargs["P_probe"]
        readout = observables.seeded_dc_readout(
            Gs, Gc, 1.0, 1.0, reference_excess_noise=scatter,
            upstream_valid=(Gs <= allowance) & (Gc <= allowance - Gs)).readout_db
        return dict(probe_axis_GHz=detuning, gain_referred_noise_dB=readout, G_s=Gs, G_c=Gc,
                    G_s_smallsignal_peak=float(Gs.max()), pump_depletion_cap=10.0,
                    hardened_noise=dict(pump_scatter_noise=scatter))
    return compute


GAINS = np.array([[3., 2.], [2., 1.], [5., 3.]])
SCATTER = .02987267


def test_matched_report_at_eta_one_is_the_selection(monkeypatch):
    monkeypatch.setattr(fwm, "compute_spectrum", stub({394.15: (GAINS, SCATTER)}))
    record = theory.deepest_point(.9, 394.15, matched_etas=(1.0, theory.ETA_QE))
    matched = record["matched"][1.0]
    assert matched["objective_eta_dB"] == record["objective_dB"]
    assert matched["delta_mhz"] == record["delta_mhz"]
    assert (matched["G_s"], matched["G_c"]) == (record["G_s"], record["G_c"])
    # At η<1 the same formula is re-minimized and reported, not the ideal law.
    qe = record["matched"][theory.ETA_QE]
    readout = observables.seeded_dc_readout(GAINS[:, 0], GAINS[:, 1], theory.ETA_QE,
                                            theory.ETA_QE, reference_excess_noise=SCATTER)
    assert qe["objective_eta_dB"] == np.nanmin(readout.readout_db)
    assert "matched" not in theory.deepest_point(.9, 394.15)      # default record unchanged


def test_replay_matched_report_equals_the_ideal_remap(monkeypatch):
    monkeypatch.setattr(fwm, "compute_spectrum", stub({394.15: (GAINS, SCATTER)}))
    record = theory.deepest_point(.9, 394.15, historical_replay=True,
                                  matched_etas=(theory.ETA_QE, theory.ETA_REF))
    for eta in (theory.ETA_QE, theory.ETA_REF):
        remap = theory.gain_diagnostic_dB(np.array(record["G_s"]), np.array(record["G_c"]), eta)
        assert record["matched"][eta]["objective_eta_dB"] == float(remap)
        assert record["matched"][eta]["delta_mhz"] == record["delta_mhz"]


def test_matched_report_ranks_temperatures_like_the_selection(monkeypatch):
    # T1: deeper ideal law but strong pump scatter; T2: shallower, clean.
    hot, warm = 433.15, 403.15
    spectra = {hot: (np.array([[9., 8.], [4., 3.]]), .8), warm: (np.array([[3., 2.], [2., 1.]]), 0.)}
    monkeypatch.setattr(fwm, "compute_spectrum", stub(spectra))
    eta = theory.ETA_QE
    rec = {T: theory.deepest_point(.9, T, matched_etas=(eta,)) for T in spectra}
    ideal = {T: float(theory.gain_diagnostic_dB(np.array(r["G_s"]), np.array(r["G_c"]), eta))
             for T, r in rec.items()}
    matched = {T: r["matched"][eta]["objective_eta_dB"] for T, r in rec.items()}
    selection = {T: r["objective_dB"] for T, r in rec.items()}
    # The mismatched (default) report prefers the hot cell, the objective the warm one.
    assert ideal[hot] < ideal[warm] and selection[warm] < selection[hot]
    assert matched[warm] < matched[hot]


def test_matched_minimum_respects_the_power_budget_mask(monkeypatch):
    # allowance = 1 + P_pump/P_seed = 5 masks the (5, 3) row at every η.
    monkeypatch.setattr(fwm, "compute_spectrum", stub({394.15: (GAINS, 0.)}))
    record = theory.deepest_point(.9, 394.15, P_pump=4e-6, P_seed=1e-6,
                                  matched_etas=(1.0, theory.ETA_REF))
    for eta in (1.0, theory.ETA_REF):
        assert record["matched"][eta]["G_s"] != 5.0
        assert record["matched"][eta]["valid_points"] == 2
    gaps = stub({394.15: (np.array([[50., 49.], [60., 59.]]), 0.)})
    monkeypatch.setattr(fwm, "compute_spectrum", gaps)
    empty = theory.deepest_point(.9, 394.15, P_pump=4e-6, P_seed=1e-6, matched_etas=(1.0,))
    assert empty["matched"][1.0]["valid"] is False and np.isnan(empty["matched"][1.0]["objective_eta_dB"])


def test_objective_at_eta_reproduces_the_solver_readout_on_a_real_spectrum():
    center = fwm.branch_center_GHz(.9, theory.BRANCH)
    spec = fwm.compute_spectrum(.9, T=394.15, P_pump=theory.P_PUMP, P_probe=theory.P_SEED,
                                line_strength=theory.LINE_STRENGTH, loss_frac=0.0, qe=1.0,
                                coarse_points=15, fine_points=0,
                                scan_min=center - .3, scan_max=center + .3,
                                velocity_step=10.0, velocity_cutoff=3.0, branch=theory.BRANCH)
    values = theory.objective_at_eta(spec, 1.0, theory.P_PUMP, theory.P_SEED)
    np.testing.assert_array_equal(values, spec["gain_referred_noise_dB"])
    with pytest.raises(ValueError, match="hardened_noise"):
        theory.objective_at_eta({"G_s": [1.], "G_c": [0.]}, 1.0, 1., 1.)
