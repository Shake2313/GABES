"""Extended search for the minimum gain-derived mean-field diagnostic.

Differences from scan_squeezing_delta_T.py (the validated/loss=5.5% map):
  * loss = 0           -> detection-loss asymptote is 10log10(1-QE) = -10.2 dB
  * also reports eta=1 -> ideal-law gain diagnostic S_ideal
  * wider one-photon-detuning range -> Δ in [-4, +8] GHz
  * higher resolution   -> finer δ scan, finer velocity grid, more points
  * cap sweep           -> how the diagnostic scales with the
                           Manley-Rowe pump-depletion ceiling 1 + P_pump/(2 P_seed)

The δ selection and the η report are two different formulas:
  * objective: the quantity minimized over δ at each (Δ,T). By default it is
    the solver's conservative gain_referred_noise_dB (DC-balanced closure with
    pump-scatter excess noise, η=1, power-budget mask); with
    --historical-replay it is the ideal twin-beam law at η=1, as in the report.
  * report: the ideal law S(η)=η·S_ideal+(1−η) with
    S_ideal=(G_s−G_c)²/(G_s+G_c), evaluated on the gains at the selected δ.
G_s and G_c do not depend on η, so the grid is solved once and remapped for
each η. The remap is exact for the ideal objective (S(η) is monotone in
S_ideal); for the conservative objective it reports the ideal law at the
conservatively selected δ and is not re-minimized. Both are saved: objective_dB
and S_ideal_dB. Points with no finite objective are kept as NaN gaps.

--matched-report (DAG R12v) reports with the selection formula instead: for
each η the same objective, evaluated at that η, is re-minimized over δ and
reported (objective_eta_dB). For the ideal objective this equals the remap.
For the conservative objective it is the DC-balanced readout with the
solver's pump-scatter excess noise and power-budget mask at that η, so the
selection and the report rank temperatures and respect masks identically.
The default objective and the default report are unchanged; the matched
grids are saved next to them only in this mode.

    python -m gabes_lab.pipelines.squeezing.scan_squeezing_theory_max

Outputs (squeezing_theory_max.npz, .png) go to a new run folder under
runs/squeezing/theory_max/ with its run.json record.
"""
import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count() or 1))

import numpy as np

from gabes_lab.pipelines.squeezing._velocity_measure import (
    CONVERGED_VELOCITY_GRID, velocity_measure,
)
from gabes_lab.blocks.runner import start_run  # noqa: E402

from gabes.optical_frequency import RB85_D1_SEEDED_MAP as FREQUENCY  # noqa: E402
from gabes.schemes import fwm                       # noqa: E402
from gabes.core import blas_single_thread           # noqa: E402
from gabes import observables as ob                 # noqa: E402

# Probe responses as exact pole–residue Maxwell sums on the same velocity nodes
# (analysis/pole_reuse); GABES_FWM_RESPONSE=maxwell_grid reruns the Floquet grid.
RESPONSE_METHOD = os.environ.get("GABES_FWM_RESPONSE", fwm.RESPONSE_POLE)

# ---- Fixed reference values (Sim et al.), EXCEPT loss=0 ---------------------
P_PUMP = 0.6
P_SEED = 8e-6
LINE_STRENGTH = 0.74  # residual (Sim et al. anchored); physical p_F/[2(2I+1)] in-engine
QE = fwm.QE_DETECTOR          # 0.9047
BRANCH = -1
WINDOW_GHZ = 0.60             # half-width of the focused δ (probe) scan

# Detection efficiencies we read off the same gains:
ETA_IDEAL = 1.0                       # ideal-law gain diagnostic
ETA_QE = QE                           # lossless detection, QE-limited
ETA_REF = QE * (1.0 - 0.055)          # original 5.5%-loss reference

def floor_dB(eta):
    return 10.0 * np.log10(max(1.0 - eta, 1e-300))

# ---- High-resolution scan grid ---------------------------------------------
DELTA_GHZ = np.round(np.arange(-4.0, 8.0 + 1e-9, 0.2), 3)
TEMP_C = np.round(np.arange(70.0, 185.0 + 1e-9, 5.0), 3)      # up to 185 C
COARSE_POINTS = 201          # δ resolution ~6 MHz over the window
VELOCITY_STEP, VELOCITY_CUTOFF = CONVERGED_VELOCITY_GRID  # sampled grid (m/s, sigma)
HISTORICAL_VELOCITY_GRID = (3.0, 3.0)


OBJECTIVE_CONSERVATIVE = "gain_referred_noise_dB"   # hardened solver readout, η=1
OBJECTIVE_IDEAL = "ideal_law_eta1"                  # (G_s−G_c)²/(G_s+G_c), η=1


def objective_name(historical_replay=False):
    return OBJECTIVE_IDEAL if historical_replay else OBJECTIVE_CONSERVATIVE


def objective_at_eta(spec, eta, P_pump, P_seed, *, historical_replay=False):
    """The selection objective of ``deepest_point`` evaluated at detection η.

    Ideal objective: (G_s−G_c)²/(G_s+G_c) law at η. Conservative objective:
    the same ``seeded_dc_readout`` the solver uses for gain_referred_noise_dB
    (pump-scatter excess noise from ``spec["hardened_noise"]`` and the
    raw-power budget mask), with η on both arms. At η=1 it reproduces
    ``spec["gain_referred_noise_dB"]``.
    """
    Gs, Gc = np.asarray(spec["G_s"], float), np.asarray(spec["G_c"], float)
    if historical_replay:
        return ob.intensity_difference_squeezing_dB(Gs, Gc, eta)
    noise = spec.get("hardened_noise")
    if not noise:
        raise ValueError("the conservative objective needs the solver's hardened_noise record")
    allowance = 1.0 + float(P_pump) / float(P_seed) if P_seed > 0 else 0.0
    within_budget = (Gs <= allowance) & (Gc <= allowance - Gs)
    return ob.seeded_dc_readout(Gs, Gc, eta, eta,
                                reference_excess_noise=float(noise["pump_scatter_noise"]),
                                upstream_valid=within_budget).readout_db


def _matched_record(spec, eta, P_pump, P_seed, center, historical_replay):
    values = np.asarray(objective_at_eta(spec, eta, P_pump, P_seed,
                                         historical_replay=historical_replay), float)
    usable = ~np.isnan(values)
    if not usable.any():
        return dict(valid=False, objective_eta_dB=np.nan, G_s=np.nan, G_c=np.nan,
                    delta_mhz=np.nan, valid_points=0)
    i = int(np.nanargmin(values))
    return dict(valid=True, objective_eta_dB=float(values[i]),
                G_s=float(spec["G_s"][i]), G_c=float(spec["G_c"][i]),
                delta_mhz=float((spec["probe_axis_GHz"][i] - center) * 1e3),
                valid_points=int(usable.sum()))


def deepest_point(D_GHz, T_K, coarse=COARSE_POINTS, vstep=VELOCITY_STEP,
                  P_pump=P_PUMP, P_seed=P_SEED, ls=LINE_STRENGTH,
                  vcut=VELOCITY_CUTOFF, *, historical_replay=False, matched_etas=()):
    """Select δ by the objective on the (-) branch; report both formulas there.

    ``objective_dB`` is the minimized value (see the module docstring);
    ``S_ideal_dB`` is the ideal law at η=1 on the gains at that δ. With no
    finite objective sample the record is a NaN gap with ``valid=False``.
    ``matched_etas`` adds ``matched[η]``: the objective at η re-minimized over
    δ on the same spectrum (``objective_at_eta``), DAG R12v.
    """
    center = fwm.branch_center_GHz(D_GHz, BRANCH)
    with blas_single_thread():
        spec = fwm.compute_spectrum(
            D_GHz, T=T_K, P_pump=P_pump, P_probe=P_seed,
            line_strength=ls, loss_frac=0.0, qe=QE if historical_replay else 1.0,
            coarse_points=coarse, fine_points=0,
            scan_min=center - WINDOW_GHZ, scan_max=center + WINDOW_GHZ,
            velocity_step=vstep, velocity_cutoff=vcut,
            velocity_measure=velocity_measure(RESPONSE_METHOD, vstep, vcut), branch=BRANCH,
            response_method=RESPONSE_METHOD)
    Gs, Gc = np.asarray(spec["G_s"], float), np.asarray(spec["G_c"], float)
    ideal = ob.intensity_difference_squeezing_dB(Gs, Gc, 1.0)
    objective = ideal if historical_replay else np.asarray(spec["gain_referred_noise_dB"], float)
    # -inf (ideal zero) is a valid minimum; NaN rows are gaps.
    usable = ~np.isnan(objective)
    n = Gs.size
    record = dict(objective=objective_name(historical_replay), valid_points=int(usable.sum()),
                  smallsignal_peak=float(spec["G_s_smallsignal_peak"]),
                  cap=float(spec["pump_depletion_cap"]))
    if matched_etas:
        record["matched"] = {float(eta): _matched_record(spec, eta, P_pump, P_seed, center,
                                                         historical_replay)
                             for eta in matched_etas}
    if not usable.any():
        return dict(record, valid=False, objective_dB=np.nan, S_ideal_dB=np.nan, G_s=np.nan,
                    G_c=np.nan, delta_mhz=np.nan, at_edge=False)
    i = int(np.nanargmin(objective))
    return dict(
        record, valid=True,
        objective_dB=float(objective[i]),
        S_ideal_dB=float(ideal[i]),
        G_s=float(Gs[i]), G_c=float(Gc[i]),
        delta_mhz=float((spec["probe_axis_GHz"][i] - center) * 1e3),
        at_edge=bool(i <= 1 or i >= n - 2),
    )


def run_grid(vstep=VELOCITY_STEP, vcut=VELOCITY_CUTOFF, *, historical_replay=False,
             matched_etas=()):
    """Solve the (Δ,T) grid. With ``matched_etas`` a seventh item maps each η
    to its matched grids (objective_eta_dB, G_s, G_c, delta_mhz), DAG R12v."""
    jobs = [(iD, iT, float(D), float(T) + 273.15)
            for iD, D in enumerate(DELTA_GHZ)
            for iT, T in enumerate(TEMP_C)]
    nD, nT = DELTA_GHZ.size, TEMP_C.size
    Obj = np.full((nD, nT), np.nan)
    Sid = np.full((nD, nT), np.nan)
    Gs = np.full((nD, nT), np.nan)
    Gc = np.full((nD, nT), np.nan)
    Dlt = np.full((nD, nT), np.nan)
    Edge = np.zeros((nD, nT), dtype=bool)
    matched = {float(eta): {key: np.full((nD, nT), np.nan)
                            for key in ("objective_eta_dB", "G_s", "G_c", "delta_mhz")}
               for eta in matched_etas}

    t0 = time.time()
    workers = min(os.cpu_count() or 1, 8)
    print(f"  {len(jobs)} points on {workers} workers ...", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(deepest_point, D, T, vstep=vstep, vcut=vcut,
                          historical_replay=historical_replay,
                          matched_etas=tuple(matched_etas)): (iD, iT)
                for (iD, iT, D, T) in jobs}
        done = 0
        for fut in as_completed(futs):
            iD, iT = futs[fut]
            r = fut.result()
            Obj[iD, iT] = r["objective_dB"]
            Sid[iD, iT] = r["S_ideal_dB"]
            Gs[iD, iT] = r["G_s"]
            Gc[iD, iT] = r["G_c"]
            Dlt[iD, iT] = r["delta_mhz"]
            Edge[iD, iT] = r["at_edge"]
            for eta, grids in matched.items():
                for key, grid in grids.items():
                    grid[iD, iT] = r["matched"][eta][key]
            done += 1
            if done % 100 == 0 or done == len(jobs):
                print(f"    {done}/{len(jobs)}  ({time.time()-t0:.0f}s)", flush=True)
    if matched_etas:
        return Obj, Sid, Gs, Gc, Dlt, Edge, matched
    return Obj, Sid, Gs, Gc, Dlt, Edge


def _detuning_text(delta_mhz):
    tpd = FREQUENCY.lab_tpd_mhz_from_delta_mhz(delta_mhz, BRANCH)
    return f"internal δ = {delta_mhz:.1f} MHz, lab TPD = {tpd:+.1f} MHz"


def report_eta_matched(name, eta, grids, *, historical_replay=False):
    """Report the objective at η re-minimized over δ (selection = report)."""
    S = grids["objective_eta_dB"]
    print(f"\n--- η = {eta:.4f}  ({name}; matched: {objective_name(historical_replay)} "
          "selects and is reported) ---")
    if np.all(np.isnan(S)):
        print(f"  no valid point: all {S.size} grid points are gaps")
        return S
    iD, iT = np.unravel_index(int(np.nanargmin(S)), S.shape)
    print(f"  minimum objective = {S[iD, iT]:8.3f} dB at Δ = {DELTA_GHZ[iD]:+.2f} GHz, "
          f"T = {TEMP_C[iT]:.0f} °C, {_detuning_text(grids['delta_mhz'][iD, iT])}")
    best_by_temperature = np.array([np.nanmin(S[:, j]) if np.isfinite(S[:, j]).any() else np.nan
                                    for j in range(S.shape[1])])
    order = [f"{TEMP_C[j]:.0f}" for j in np.argsort(np.where(np.isnan(best_by_temperature),
                                                              np.inf, best_by_temperature))[:5]
             if np.isfinite(best_by_temperature[j])]
    print(f"  best temperatures by this objective [°C]: {', '.join(order)}")
    return S


def gain_diagnostic_dB(Gs, Gc, eta):
    """Evaluate the gain-derived mean-field diagnostic for one η."""
    flat = ob.intensity_difference_squeezing_dB(
        np.asarray(Gs).ravel(), np.asarray(Gc).ravel(), eta)
    return flat.reshape(np.asarray(Gs).shape)


def report_eta(name, eta, Gs, Gc, Dlt):
    """Ideal-law η remap of the gains at each objective-selected δ (not re-minimized)."""
    S = gain_diagnostic_dB(Gs, Gc, eta)
    fl = floor_dB(eta)
    print(f"\n--- η = {eta:.4f}  ({name}; ideal law at the objective-selected δ) ---")
    if np.all(np.isnan(S)):
        print(f"  no valid point: all {S.size} grid points are gaps")
        return S
    flat = int(np.nanargmin(S))
    iD, iT = np.unravel_index(flat, S.shape)
    print(f"  detection-loss asymptote = {fl:8.3f} dB"
          if eta < 1 else "  detection-loss asymptote = -inf")
    print(f"  minimum gain diagnostic  = {S[iD,iT]:8.3f} dB")
    print(f"    at Δ = {DELTA_GHZ[iD]:+.2f} GHz, T = {TEMP_C[iT]:.0f} °C, "
          f"{_detuning_text(Dlt[iD, iT])}")
    print(f"    G_s = {Gs[iD,iT]:.3e}, G_c = {Gc[iD,iT]:.3e}")
    if eta < 1:
        n_floor = int(np.sum(S < fl + 0.01))
        print(f"  points within 0.01 dB of asymptote: {n_floor}/{S.size}")
        # Lowest temperature that reaches the detection-loss asymptote.
        reached = S < fl + 0.05
        if reached.any():
            iTs = np.where(reached.any(axis=0))[0]
            jT = iTs.min()
            iD_best = int(np.nanargmin(S[:, jT]))
            print(f"  asymptote first reached at "
                  f"T = {TEMP_C[jT]:.0f} °C, Δ = {DELTA_GHZ[iD_best]:+.2f} GHz "
                  f"(G_s = {Gs[iD_best,jT]:.1f}), {_detuning_text(Dlt[iD_best, jT])}")
    return S


def cap_sweep(vstep=VELOCITY_STEP, vcut=VELOCITY_CUTOFF, *, historical_replay=False):
    """Minimum η=1 gain diagnostic versus the pump-depletion ceiling.

    cap = 1 + P_pump/(2 P_seed). Pushed to a high T so the small-signal gain
    saturates against the cap. The conserved-(N_s−N_c) ideal squeezing is
    S_ideal = (G_s−G_c)²/(G_s+G_c); in the LOSSLESS limit the twin-beam relation
    G_c = G_s−1 holds and this reduces to the reference law S_ideal ≈ 1/(2G−1).

    Caveat (collisional decoherence, `fwm.collisional_atom`): at the high T needed
    to saturate the cap, Rb self-broadening adds real in-cell absorption, so the
    propagation no longer preserves G_s−G_c = 1 (gap < 1). The lossless formula
    then reports S_ideal below the 1/(2G−1) reference. This is the ideal expression
    outside its lossless domain, not a source-noise prediction. A lossy model needs
    the quantum-Langevin noise channel (docs/checklist.json
    `fwm-quantum-langevin-noise`); until then treat the η=1 column as a lossless
    gain-only diagnostic; use `gap` as its trust check.
    """
    print("\n================  CAP SWEEP (η=1 diagnostic)  ================")
    print("  using Δ = +2.0 GHz, T = 180 °C (high gain), loss = 0")
    print(f"  objective: {objective_name(historical_replay)}; "
          "η=1 ideal = (G_s−G_c)²/(G_s+G_c) at the selected δ")
    print(f"  {'P_pump[W]':>9} {'P_seed[uW]':>10} {'cap':>12} {'G_s':>12} "
          f"{'gap Gs-Gc':>10} {'objective[dB]':>13} {'η=1 ideal[dB]':>13} {'1/(2G-1)[dB]':>13} "
          f"{'lab TPD[MHz]':>12}")
    combos = [
        (0.6, 8e-6), (0.6, 1e-6), (1.2, 1e-6),
        (1.2, 1e-7), (2.0, 1e-8),
    ]
    rows = []
    for P_pump, P_seed in combos:
        r = deepest_point(2.0, 180.0 + 273.15, coarse=161, vstep=vstep, vcut=vcut,
                          P_pump=P_pump, P_seed=P_seed,
                          historical_replay=historical_replay)
        cap = 1.0 + P_pump / (2.0 * P_seed)
        gap = r["G_s"] - r["G_c"]
        with np.errstate(divide="ignore", invalid="ignore"):
            pred = 10.0 * np.log10(1.0 / (2.0 * r["G_s"] - 1.0))
        print(f"  {P_pump:9.2f} {P_seed*1e6:10.4g} {cap:12.3e} "
              f"{r['G_s']:12.3e} {gap:10.3f} {r['objective_dB']:13.3f} "
              f"{r['S_ideal_dB']:13.3f} {pred:13.3f} "
              f"{FREQUENCY.lab_tpd_mhz_from_delta_mhz(r['delta_mhz'], BRANCH):+12.1f}")
        rows.append((cap, r["G_s"], r["objective_dB"], r["S_ideal_dB"]))
    print("  (gap Gs-Gc → 1 in the lossless limit; gap < 1 flags collisional "
          "absorption\n   breaking the twin-beam relation, so the η=1 diagnostic is below "
          "the 1/(2G-1) reference.)")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--historical-replay", "--historical-velocity-grid", action="store_true",
                    help="use the sampled velocity grid from the historical report")
    ap.add_argument("--matched-report", action="store_true",
                    help="also report each η with the selection objective re-minimized "
                         "at that η (DAG R12v); the default report is unchanged")
    args = ap.parse_args()
    matched_etas = (ETA_QE, ETA_REF, ETA_IDEAL) if args.matched_report else ()
    vstep, vcut = (HISTORICAL_VELOCITY_GRID if args.historical_replay
                   else (VELOCITY_STEP, VELOCITY_CUTOFF))
    run = start_run("squeezing/theory_max", config=dict(
        delta_ghz=DELTA_GHZ, temp_c=TEMP_C, eta_qe=ETA_QE, eta_ref=ETA_REF,
        coarse_points=COARSE_POINTS, velocity_step=vstep, velocity_cutoff=vcut,
        response_method=RESPONSE_METHOD,
        velocity_measure=velocity_measure(RESPONSE_METHOD, vstep, vcut),
        historical_replay=args.historical_replay, matched_report=bool(args.matched_report)))
    print("Gain-derived mean-field diagnostic search (loss = 0)")
    print(f"  QE = {QE}, asymptote(η=QE) = {floor_dB(ETA_QE):.3f} dB")
    print(f"  grid: {DELTA_GHZ.size} one-photon detunings Δ "
          f"({DELTA_GHZ[0]}..{DELTA_GHZ[-1]} GHz) "
          f"x {TEMP_C.size} T ({TEMP_C[0]}..{TEMP_C[-1]} °C) "
          f"= {DELTA_GHZ.size*TEMP_C.size} points")
    measure = velocity_measure(RESPONSE_METHOD, vstep, vcut)
    print("  Red seed convention (internal δ, lab TPD = −δ)")
    print(f"  δ window ±{WINDOW_GHZ} GHz, coarse={COARSE_POINTS}, "
          f"Maxwell measure={measure}, velocity_step={vstep} m/s, cutoff={vcut} sigma\n")

    grid = run_grid(vstep, vcut, historical_replay=args.historical_replay,
                    matched_etas=matched_etas)
    Obj, Sid, Gs, Gc, Dlt, Edge = grid[:6]
    matched = grid[6] if matched_etas else {}
    gaps = int(np.isnan(Obj).sum())
    print(f"\n[objective] {objective_name(args.historical_replay)}; "
          f"valid points {Obj.size - gaps}/{Obj.size}, gaps {gaps}")

    print(f"\n[edge check] deepest-δ hit scan-window edge at "
          f"{int(Edge.sum())}/{Edge.size} points "
          f"(max |δ| = {np.nanmax(np.abs(Dlt)):.0f} MHz)")

    S_qe = report_eta("lossless, QE-limited", ETA_QE, Gs, Gc, Dlt)
    S_ref = report_eta("original 5.5% loss", ETA_REF, Gs, Gc, Dlt)
    # η=1 ideal-law diagnostic at the objective-selected δ.
    print(f"\n--- η = 1 (ideal-law gain diagnostic at the objective-selected δ) ---")
    if np.all(np.isnan(Sid)):
        print("  no valid point")
    else:
        flat = int(np.nanargmin(Sid))
        iD, iT = np.unravel_index(flat, Sid.shape)
        print(f"  minimum diagnostic = {Sid[iD,iT]:.3f} dB at "
              f"Δ = {DELTA_GHZ[iD]:+.2f} GHz, T = {TEMP_C[iT]:.0f} °C "
              f"(objective there {Obj[iD,iT]:.3f} dB), {_detuning_text(Dlt[iD, iT])}")
        print(f"    G_s = {Gs[iD,iT]:.3e} (cap-limited); "
              "the η=1 diagnostic follows 1/(2G-1) and is bounded by the gain ceiling.")

    matched_arrays = {}
    for label, eta in (("qe", ETA_QE), ("ref", ETA_REF), ("ideal", ETA_IDEAL)):
        if float(eta) in matched:
            grids = matched[float(eta)]
            report_eta_matched(label, eta, grids, historical_replay=args.historical_replay)
            matched_arrays[f"matched_{label}_lab_tpd_mhz"] = FREQUENCY.lab_tpd_mhz_from_delta_mhz(
                grids["delta_mhz"], BRANCH)
            for key, value in grids.items():
                matched_arrays[f"matched_{label}_{key}"] = value

    rows = cap_sweep(vstep, vcut, historical_replay=args.historical_replay)

    out = run.dir
    np.savez(out / "squeezing_theory_max.npz",
             delta_ghz=DELTA_GHZ, temp_c=TEMP_C, S_ideal_dB=Sid,
             objective_dB=Obj, objective=objective_name(args.historical_replay),
             G_s=Gs, G_c=Gc, delta_mhz=Dlt,
             lab_tpd_mhz=FREQUENCY.lab_tpd_mhz_from_delta_mhz(Dlt, BRANCH),
             S_qe_dB=S_qe, S_ref_dB=S_ref,
             eta_qe=ETA_QE, eta_ref=ETA_REF,
             cap_sweep=np.array(rows), **matched_arrays)
    _plot(Sid, S_qe, Gs, out)
    print(f"\nsaved: {out/'squeezing_theory_max.npz'} and squeezing_theory_max.png")
    run.finish()


def _plot(Sid, S_qe, Gs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    extent = [TEMP_C[0], TEMP_C[-1], DELTA_GHZ[0], DELTA_GHZ[-1]]

    # (1) Lossless, QE-limited gain diagnostic.
    im0 = axes[0].imshow(S_qe, origin="lower", aspect="auto", extent=extent,
                         cmap="viridis_r")
    fig.colorbar(im0, ax=axes[0], label="gain-derived diagnostic [dB]")
    axes[0].axhline(0.9, color="white", ls=":", lw=0.8)
    axes[0].set_title(f"Lossless (η=QE): floor {floor_dB(ETA_QE):.1f} dB")
    axes[0].set_xlabel("T [°C]"); axes[0].set_ylabel("Δ [GHz]")

    # (2) η=1 ideal-law gain diagnostic.
    Sid_clip = np.clip(Sid, -40, 0)
    im1 = axes[1].imshow(Sid_clip, origin="lower", aspect="auto", extent=extent,
                         cmap="magma_r")
    fig.colorbar(im1, ax=axes[1], label="η=1 gain diagnostic [dB] (clip −40)")
    axes[1].set_title("η=1 ideal law; gain-limited")
    axes[1].set_xlabel("T [°C]"); axes[1].set_ylabel("Δ [GHz]")

    # (3) log10 gain map
    im2 = axes[2].imshow(np.log10(np.clip(Gs, 1e-3, None)), origin="lower",
                         aspect="auto", extent=extent, cmap="cividis")
    fig.colorbar(im2, ax=axes[2], label="log10 G_s")
    axes[2].set_title("Balanced gain log10 G_s (cap-clamped at high T)")
    axes[2].set_xlabel("T [°C]"); axes[2].set_ylabel("Δ [GHz]")

    fig.tight_layout()
    fig.savefig(out / "squeezing_theory_max.png", dpi=130)


if __name__ == "__main__":
    main()
