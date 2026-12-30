"""
Maximise intensity-difference squeezing ξ over the (Δ, T) plane.

Δ  = one-photon detuning from the F=2 -> F'=3 pump transition [GHz]
T  = cell temperature [degC]
ξ  = best (most negative) twin-beam squeezing [dB] on the (-) Raman branch,
     obtained by scanning the two-photon detuning δ (probe-frequency scan)
     for each (Δ, T) and taking the minimum S_dB.

Everything except Δ and T is fixed at the Sim et al. reference operating point
(G. Sim, H. Kim, H. S. Moon, Sci. Rep. 15, 7727 (2025)) -- the same numbers the
regression test calls "sim_optimum":

    P_pump = 600 mW,  P_seed = 8 uW,  line_strength = 0.74 (residual),  loss = 5.5 %,
    QE = 0.9047,  L_cell = 12.5 mm,  w_pump = 530 um,  w_seed = 330 um.

Pump / seed power and the line-strength calibration do not change the qualitative
squeezing result (gain saturates against the pump-depletion bound); the detection
efficiency η = QE·(1-loss) does, because it sets the detection-loss asymptote

    S_floor(dB) = 10·log10(1 - η).

Every point is the engine spectrum (fwm.compute_spectrum): dynamic pump
depletion along the cell and the pump-index phase mismatch. The former
--historical-replay mode (frozen pump plus a post-hoc Manley-Rowe cap) was
retired on 2026-12-08; its sealed maps stay in GABES-archive.

    python -m gabes_lab.pipelines.squeezing.scan_squeezing_delta_T

Outputs (squeezing_map.npz, .png) go to a new run folder under
runs/squeezing/delta_T/ with its run.json record.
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
from gabes.schemes import fwm  # noqa: E402
from gabes.core import blas_single_thread  # noqa: E402

# Probe responses as exact pole–residue Maxwell sums on the same velocity nodes
# (analysis/pole_reuse); GABES_FWM_RESPONSE=maxwell_grid reruns the Floquet grid.
RESPONSE_METHOD = os.environ.get("GABES_FWM_RESPONSE", fwm.RESPONSE_POLE)

# ---- Fixed Sim et al. reference values (everything except Δ, T) -------------
P_PUMP = 0.6        # W   (600 mW)  -- adjustable, gain saturates anyway
P_SEED = 8e-6       # W   (8 uW)
LINE_STRENGTH = 0.74  # residual (Sim et al. anchored); physical p_F/[2(2I+1)] in-engine
LOSS_FRAC = 0.055   # 5.5 % loss after the cell
QE = fwm.QE_DETECTOR          # 0.9047
ETA = QE * (1.0 - LOSS_FRAC)
BRANCH = -1                   # single Raman branch (the (-) line)
WINDOW_GHZ = 0.55             # half-width of the focused δ (probe) scan window

# Detection-loss asymptote: S(η)=η·S_ideal+(1-η) >= 1-η.
S_FLOOR_DB = 10.0 * np.log10(1.0 - ETA)

# ---- Scan grid --------------------------------------------------------------
DELTA_GHZ = np.round(np.arange(-0.5, 3.0 + 1e-9, 0.1), 3)
TEMP_C = np.round(np.arange(60.0, 150.0 + 1e-9, 5.0), 3)       # temperature

# Map resolution (fast but converged for the *minimum* of a smooth curve).
COARSE_POINTS = 81
VELOCITY_STEP, VELOCITY_CUTOFF = CONVERGED_VELOCITY_GRID  # sampled grid (m/s, sigma)


def _delta_axis(coarse=COARSE_POINTS):
    """Common two-photon detuning axis for the focused branch window [rad/s]."""
    return 2.0 * np.pi * np.linspace(-WINDOW_GHZ, WINDOW_GHZ, coarse) * 1e9


def best_squeezing(D_GHz, T_K, coarse=COARSE_POINTS, vstep=VELOCITY_STEP,
                   vcut=VELOCITY_CUTOFF):
    """Min S_dB over the δ scan on the (-) branch, plus the gains there."""
    center = fwm.branch_center_GHz(D_GHz, BRANCH)
    with blas_single_thread():
        spec = fwm.compute_spectrum(
            D_GHz, T=T_K, P_pump=P_PUMP, P_probe=P_SEED,
            line_strength=LINE_STRENGTH, loss_frac=LOSS_FRAC, qe=QE,
            coarse_points=coarse, fine_points=0,
            scan_min=center - WINDOW_GHZ, scan_max=center + WINDOW_GHZ,
            velocity_step=vstep, velocity_cutoff=vcut,
            velocity_measure=velocity_measure(RESPONSE_METHOD, vstep, vcut), branch=BRANCH,
            response_method=RESPONSE_METHOD)
    S = spec["gain_referred_noise_dB"]
    i = int(np.nanargmin(S))
    delta_mhz = (spec["probe_axis_GHz"][i] - center) * 1e3
    return dict(
        S_dB=float(S[i]),
        delta_mhz=float(delta_mhz),
        G_s=float(spec["G_s"][i]),
        G_c=float(spec["G_c"][i]),
        G_s_smallsignal_peak=float(spec["G_s_smallsignal_peak"]),
        pump_depletion_cap=float(spec["pump_depletion_cap"]),
    )


def run_grid(vstep=None, vcut=None):
    """Return noise, gains, and best detuning on the scanner grid."""
    vstep = CONVERGED_VELOCITY_GRID[0] if vstep is None else vstep
    vcut = CONVERGED_VELOCITY_GRID[1] if vcut is None else vcut

    shape = DELTA_GHZ.size, TEMP_C.size
    xi, gs, gc, delta_mhz = (np.empty(shape) for _ in range(4))
    workers = min(os.cpu_count() or 1, 8)
    print(f"engine spectra: {delta_mhz.size} points on {workers} workers", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(best_squeezing, float(d), float(t) + 273.15,
                        coarse=COARSE_POINTS, vstep=vstep, vcut=vcut): (i, j)
            for i, d in enumerate(DELTA_GHZ) for j, t in enumerate(TEMP_C)
        }
        for future in as_completed(futures):
            i, j = futures[future]
            result = future.result()
            xi[i, j] = result["S_dB"]
            gs[i, j] = result["G_s"]
            gc[i, j] = result["G_c"]
            delta_mhz[i, j] = result["delta_mhz"]
    return xi, gs, gc, delta_mhz


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.parse_args()
    vstep, vcut = CONVERGED_VELOCITY_GRID
    sim_vstep, sim_vcut = vstep, vcut
    run = start_run("squeezing/delta_T", config=dict(
        delta_ghz=DELTA_GHZ, temp_c=TEMP_C, eta=ETA,
        coarse_points=COARSE_POINTS, velocity_step=vstep, velocity_cutoff=vcut,
        response_method=RESPONSE_METHOD,
        velocity_measure=velocity_measure(RESPONSE_METHOD, vstep, vcut),
        sim_velocity_step=sim_vstep, sim_velocity_cutoff=sim_vcut,
        map_floquet_order=fwm.SEEDED_FLOQUET_ORDER))
    print(f"eta = QE*(1-loss) = {QE:.4f}*(1-{LOSS_FRAC}) = {ETA:.5f}")
    print(f"detection-loss asymptote 10log10(1-eta) = {S_FLOOR_DB:.4f} dB")
    print(f"grid: {DELTA_GHZ.size} one-photon detunings Δ x {TEMP_C.size} T = "
          f"{DELTA_GHZ.size*TEMP_C.size} points\n")

    Xi, Gs, Gc, Dlt = run_grid(vstep, vcut)

    # Global maximum squeezing (most negative S_dB).
    flat = int(np.nanargmin(Xi))
    iD, iT = np.unravel_index(flat, Xi.shape)
    Dbest, Tbest = DELTA_GHZ[iD], TEMP_C[iT]
    Sbest = Xi[iD, iT]
    lab_tpd = FREQUENCY.lab_tpd_mhz_from_delta_mhz(Dlt, BRANCH)

    print("\n================  RESULT  ================")
    print("Red seed convention (internal δ, lab TPD = −δ)")
    print(f"Best squeezing  ξ_max = {Sbest:.4f} dB")
    print(f"  at  Δ = {Dbest:.2f} GHz,  T = {Tbest:.0f} °C")
    print(f"  G_s = {Gs[iD,iT]:.2f},  G_c = {Gc[iD,iT]:.2f},  "
          f"internal δ = {Dlt[iD,iT]:.1f} MHz, lab TPD = {lab_tpd[iD,iT]:+.1f} MHz")
    print(f"Theoretical floor      = {S_FLOOR_DB:.4f} dB")
    print(f"Gap to floor           = {Sbest - S_FLOOR_DB:+.4f} dB")
    below_floor = Xi[np.isfinite(Xi)] < S_FLOOR_DB - 1e-6
    print(f"points below the η-floor (should be 0): {int(below_floor.sum())}")

    # Sim reference point for context.
    sim = best_squeezing(0.9, 394.15, coarse=121, vstep=sim_vstep, vcut=sim_vcut)
    print(f"\nSim optimum (Δ=0.9 GHz, T=121 °C): "
          f"ξ = {sim['S_dB']:.4f} dB,  G_s = {sim['G_s']:.2f}, "
          f"lab TPD = {FREQUENCY.lab_tpd_mhz_from_delta_mhz(sim['delta_mhz'], BRANCH):+.1f} MHz")

    out = run.dir
    np.savez(out / "squeezing_map.npz",
             delta_ghz=DELTA_GHZ, temp_c=TEMP_C, xi_dB=Xi,
             G_s=Gs, G_c=Gc, delta_mhz=Dlt, lab_tpd_mhz=lab_tpd, eta=ETA, floor_dB=S_FLOOR_DB)

    _plot(Xi, Gs, Dbest, Tbest, Sbest, out)
    print(f"\nsaved: {out/'squeezing_map.npz'}  and  squeezing_map.png")
    run.finish()


def _plot(Xi, Gs, Dbest, Tbest, Sbest, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (axM, axT, axD) = plt.subplots(1, 3, figsize=(16, 4.6))

    extent = [TEMP_C[0], TEMP_C[-1], DELTA_GHZ[0], DELTA_GHZ[-1]]
    im = axM.imshow(Xi, origin="lower", aspect="auto", extent=extent,
                    cmap="viridis_r")
    fig.colorbar(im, ax=axM, label="best squeezing ξ  [dB]")
    axM.contour(TEMP_C, DELTA_GHZ, Xi,
                levels=[S_FLOOR_DB + 0.2, S_FLOOR_DB + 0.5, S_FLOOR_DB + 1.0],
                colors="white", linewidths=0.7, alpha=0.6)
    axM.scatter([Tbest], [Dbest], color="crimson", marker="*", s=160,
                edgecolor="k", zorder=5, label=f"ξ_max = {Sbest:.2f} dB")
    axM.scatter([121], [0.9], color="white", marker="o", s=40,
                edgecolor="k", zorder=5, label="Sim optimum")
    axM.set_xlabel("Temperature T  [°C]")
    axM.set_ylabel("One-photon detuning Δ  [GHz]")
    axM.set_title("ξ(Δ, T)  (min over lab TPD, red branch)")
    axM.legend(loc="upper left", fontsize=8)

    # Slice vs T at the best Δ -> approach to the η floor.
    iD = int(np.argmin(np.abs(DELTA_GHZ - Dbest)))
    axT.plot(TEMP_C, Xi[iD, :], "o-", color="#2ca02c", lw=1.6, ms=3)
    axT.axhline(S_FLOOR_DB, color="crimson", ls="--",
                label=f"floor {S_FLOOR_DB:.2f} dB")
    axT.set_xlabel("Temperature T  [°C]")
    axT.set_ylabel("ξ  [dB]")
    axT.set_title(f"ξ vs T  (Δ = {Dbest:.2f} GHz)")
    axT.grid(alpha=0.3)
    axT.legend(fontsize=8)

    # Slice vs Δ at the best T.
    iT = int(np.argmin(np.abs(TEMP_C - Tbest)))
    axD.plot(DELTA_GHZ, Xi[:, iT], "o-", color="#1f77b4", lw=1.6, ms=3)
    axD.axhline(S_FLOOR_DB, color="crimson", ls="--",
                label=f"floor {S_FLOOR_DB:.2f} dB")
    axD.set_xlabel("One-photon detuning Δ  [GHz]")
    axD.set_ylabel("ξ  [dB]")
    axD.set_title(f"ξ vs Δ  (T = {Tbest:.0f} °C)")
    axD.grid(alpha=0.3)
    axD.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out / "squeezing_map.png", dpi=130)


if __name__ == "__main__":
    main()
