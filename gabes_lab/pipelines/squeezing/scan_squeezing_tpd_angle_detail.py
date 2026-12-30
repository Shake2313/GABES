"""Shared runner for detailed two-photon-detuning and crossing-angle scans.

Each scan writes squeezing_tpd_angle_detail.npz and its figure into a new run
folder under runs/squeezing/tpd_angle_detail/<version>/ (or `out`).
The historical tpd_mhz axis and TPD_MHz summary column retain internal delta.
At each index lab_tpd_mhz = -delta and f_eom_mhz = pump minus probe.
The EOM frequency is inferred from the simulated red seed.
"""
from __future__ import annotations

import argparse
import os
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from gabes_lab.blocks.runner import start_run  # noqa: E402
from gabes_lab.pipelines.squeezing._velocity_measure import (
    CONVERGED_VELOCITY_GRID, velocity_measure,
)

from gabes_lab.pipelines.squeezing._selection import (  # noqa: E402
    GAP_MAX, GAP_MIN, select_detuning,
)
from gabes.core import blas_single_thread  # noqa: E402
from gabes.optical_frequency import RB85_D1_SEEDED_MAP  # noqa: E402
from gabes.schemes import fwm  # noqa: E402


P_PUMP = 0.6
P_SEED = 8e-6
LINE_STRENGTH = 0.74
BRANCH = -1
QE = 1.0
LOSS = 0.0
VELOCITY_STEP, VELOCITY_CUTOFF = CONVERGED_VELOCITY_GRID
HISTORICAL_VELOCITY_GRID = (4.0, 3.0)


@dataclass(frozen=True)
class ScanConfig:
    version: str
    delta_axis_ghz: np.ndarray
    temperature_axis_c: np.ndarray
    angle_axis_deg: np.ndarray
    two_photon_axis_mhz: np.ndarray
    reference_delta_ghz: float
    reference_temperature_c: float
    velocity_step: float = VELOCITY_STEP
    velocity_cutoff: float = VELOCITY_CUTOFF
    historical_replay: bool = False

    @property
    def lab_tpd_mhz(self):
        return RB85_D1_SEEDED_MAP.lab_tpd_mhz_from_delta_mhz(self.two_photon_axis_mhz, BRANCH)

    @property
    def f_eom_mhz(self):
        return RB85_D1_SEEDED_MAP.eom_mhz_from_delta_mhz(self.two_photon_axis_mhz, BRANCH)

    @property
    def response_method(self):
        return fwm.RESPONSE_GRID if self.historical_replay else fwm.RESPONSE_POLE


_TABLE_STATE = threading.local()


@contextmanager
def _reuse_atomic_tables():
    """Reuse angle-independent susceptibility tables within each worker."""
    original = fwm.chi_matrix_table

    def cached(*args, **kwargs):
        cache = getattr(_TABLE_STATE, "cache", None)
        if cache is None:
            return original(*args, **kwargs)
        order = int(kwargs.get("n_f", 1))
        if order not in cache:
            cache[order] = original(*args, **kwargs)
        return cache[order]

    fwm.chi_matrix_table = cached
    try:
        yield
    finally:
        fwm.chi_matrix_table = original


def _compute_one(config: ScanConfig, i_delta: int, i_temp: int, i_angle: int) -> dict:
    delta_ghz = float(config.delta_axis_ghz[i_delta])
    temperature_c = float(config.temperature_axis_c[i_temp])
    angle = float(config.angle_axis_deg[i_angle])
    center = fwm.branch_center_GHz(delta_ghz, BRANCH)
    scan_min = center + float(config.two_photon_axis_mhz[0]) * 1e-3
    scan_max = center + float(config.two_photon_axis_mhz[-1]) * 1e-3

    method = config.response_method
    spec = fwm.compute_spectrum(
        delta_ghz,
        T=temperature_c + 273.15,
        P_pump=P_PUMP,
        P_probe=P_SEED,
        line_strength=LINE_STRENGTH,
        loss_frac=LOSS,
        qe=QE,
        coarse_points=config.two_photon_axis_mhz.size,
        fine_points=0,
        scan_min=scan_min,
        scan_max=scan_max,
        velocity_step=config.velocity_step,
        velocity_cutoff=config.velocity_cutoff,
        velocity_measure=velocity_measure(method, config.velocity_step, config.velocity_cutoff),
        response_method=method,
        branch=BRANCH,
        pump_probe_angle_deg=angle,
    )

    two_photon = (spec["probe_axis_GHz"] - center) * 1e3
    if not np.allclose(two_photon, config.two_photon_axis_mhz,
                       atol=1e-9, rtol=0.0):
        raise RuntimeError("two-photon detuning axis mismatch")

    hardened = spec["hardened_noise"] or {}
    n_points = config.two_photon_axis_mhz.size
    return {
        "i_delta": i_delta,
        "i_temp": i_temp,
        "i_angle": i_angle,
        "xi": np.asarray(spec["gain_referred_noise_dB"], dtype=float),
        "Gs": np.asarray(spec["G_s"], dtype=float),
        "Gc": np.asarray(spec["G_c"], dtype=float),
        "delta_k_z": np.asarray(spec["delta_k_z"], dtype=float),
        "od_conj": np.asarray(
            hardened.get("od_conj_arr", np.full(n_points, np.nan)), dtype=float),
        "od_probe": np.asarray(
            hardened.get("od_probe_lin_arr", np.full(n_points, np.nan)), dtype=float),
        "segment_od": float(spec.get("segment_absorption_od", np.nan)),
        "pump_scatter": float(hardened.get("pump_scatter_noise", np.nan)),
        "od_pump": float(hardened.get("od_pump", np.nan)),
        "spatial_overlap_min": float(spec.get("ultra_spatial_overlap_min", np.nan)),
        "phase_max_change": float(spec.get("ultra_phase_max_change", np.nan)),
    }


def _compute_delta_temperature(config: ScanConfig, i_delta: int, i_temp: int):
    _TABLE_STATE.cache = {}
    try:
        return [
            _compute_one(config, i_delta, i_temp, i_angle)
            for i_angle in range(config.angle_axis_deg.size)
        ]
    finally:
        del _TABLE_STATE.cache


def _best(masked_xi: np.ndarray) -> tuple[int, ...] | None:
    """Index of the masked minimum, or None when the mask leaves no point."""
    if np.all(np.isnan(masked_xi)):
        return None
    flat = int(np.nanargmin(masked_xi))
    return np.unravel_index(flat, masked_xi.shape)


def _index_array(idx) -> np.ndarray:
    """A saved index; -1 in every axis marks a selection with no valid point."""
    return np.full(4, -1, dtype=int) if idx is None else np.array(idx, dtype=int)


def _nanmin(array: np.ndarray, axis=None) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmin(array, axis=axis)


_ROW_FIELDS = ("Delta_GHz", "T_C", "angle_deg", "TPD_MHz", "xi_dB", "G_s", "G_c", "gap",
               "od_conj", "od_probe", "delta_k_z", "lab_tpd_mhz", "f_eom_mhz")


def _row(config, label, idx, xi, Gs, Gc, od_conj, od_probe, delta_k_z):
    if idx is None:
        return {"label": label, "available": False, **{key: float("nan") for key in _ROW_FIELDS}}
    i_delta, i_temp, i_angle, i_two_photon = idx
    return {
        "label": label,
        "available": True,
        "Delta_GHz": float(config.delta_axis_ghz[i_delta]),
        "T_C": float(config.temperature_axis_c[i_temp]),
        "angle_deg": float(config.angle_axis_deg[i_angle]),
        "TPD_MHz": float(config.two_photon_axis_mhz[i_two_photon]),
        "lab_tpd_mhz": float(config.lab_tpd_mhz[i_two_photon]),
        "f_eom_mhz": float(config.f_eom_mhz[i_two_photon]),
        "xi_dB": float(xi[idx]),
        "G_s": float(Gs[idx]),
        "G_c": float(Gc[idx]),
        "gap": float(Gs[idx] - Gc[idx]),
        "od_conj": float(od_conj[idx]),
        "od_probe": float(od_probe[idx]),
        "delta_k_z": float(delta_k_z[idx]),
    }


def _print_row(row: dict) -> None:
    if not row["available"]:
        print(f"{row['label']}: no valid point under the selection gates")
        return
    print(
        f"{row['label']}: diagnostic={row['xi_dB']:.4f} dB, "
        f"Δ={row['Delta_GHz']:+.3f} GHz, T={row['T_C']:.1f} C, "
        f"lab TPD={row['lab_tpd_mhz']:+.3f} MHz, f_EOM={row['f_eom_mhz']:.6f} MHz, "
        f"angle={row['angle_deg']:.3f} deg, "
        f"Gs={row['G_s']:.2f}, gap={row['gap']:.3f}, "
        f"od_c={row['od_conj']:.4f}, od_p={row['od_probe']:.4f}, "
        f"dkz={row['delta_k_z']:.2e} 1/m")


def _plot(config: ScanConfig, xi, trusted, summary_rows, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    trusted_xi = np.where(trusted, xi, np.nan)
    angle_detuning = _nanmin(trusted_xi, axis=(0, 1))
    delta_temperature = _nanmin(trusted_xi, axis=(2, 3))
    best_vs_angle = _nanmin(angle_detuning, axis=1)
    # An angle with no trusted δ keeps no label instead of failing nanargmin.
    has_detuning = ~np.all(np.isnan(angle_detuning), axis=1)
    best_detuning_idx = np.argmin(np.where(np.isnan(angle_detuning), np.inf, angle_detuning), axis=1)
    best, default = summary_rows
    any_trusted = bool(np.any(np.isfinite(angle_detuning)))

    def mark(axis, row, x, y, **style):
        if row["available"]:
            axis.scatter([row[x]], [row[y]], **style)

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 4.8))
    cmap_angle = plt.get_cmap("magma_r").copy()
    cmap_angle.set_bad("#eeeeee")
    cmap_dt = plt.get_cmap("viridis_r").copy()
    cmap_dt.set_bad("#eeeeee")

    # Keep all saved indices in solver order. Only the figure uses ascending lab TPD.
    lab = config.lab_tpd_mhz
    order = np.argsort(lab)
    im0 = axes[0].imshow(
        angle_detuning.T[order], origin="lower", aspect="auto",
        extent=[config.angle_axis_deg[0], config.angle_axis_deg[-1],
                lab[order[0]], lab[order[-1]]],
        cmap=cmap_angle, vmin=np.nanmin(angle_detuning) if any_trusted else None,
        vmax=min(-13.0, np.nanmax(angle_detuning)) if any_trusted else None)
    fig.colorbar(im0, ax=axes[0], label="best gain-derived diagnostic [dB]")
    mark(axes[0], best, "angle_deg", "lab_tpd_mhz", s=70, c="cyan", edgecolor="k", zorder=5)
    mark(axes[0], default, "angle_deg", "lab_tpd_mhz", s=55, c="white", edgecolor="k", zorder=5)
    if not any_trusted:
        axes[0].text(0.5, 0.5, "no trusted point", transform=axes[0].transAxes,
                     ha="center", va="center")
    axes[0].axvline(fwm.SEEDED_PHASE_ANGLE_DEG, color="white", ls=":", lw=1.0)
    axes[0].set_xlabel("pump-probe angle [deg]")
    axes[0].set_ylabel("Lab TPD [MHz]")
    axes[0].set_title("minimum over one-photon detuning and T")

    axes[1].plot(config.angle_axis_deg, best_vs_angle, "o-",
                 color="#1f77b4", ms=3, lw=1.6)
    axes[1].axvline(fwm.SEEDED_PHASE_ANGLE_DEG, color="0.25", ls=":", lw=1.0,
                    label="default 0.32 deg")
    mark(axes[1], best, "angle_deg", "xi_dB", c="cyan", edgecolor="k", zorder=5, label="scan best")
    mark(axes[1], default, "angle_deg", "xi_dB", c="white", edgecolor="k", zorder=5,
         label="default-angle best")
    for angle, detuning, labelled in zip(
            config.angle_axis_deg, lab[best_detuning_idx], has_detuning):
        if labelled and int(round(angle * 100)) % 4 == 0:
            index = int(np.argmin(np.abs(config.angle_axis_deg - angle)))
            axes[1].annotate(f"{detuning:.0f}", (angle, best_vs_angle[index]),
                             textcoords="offset points", xytext=(0, 6),
                             ha="center", fontsize=6)
    axes[1].set_xlabel("pump-probe angle [deg]")
    axes[1].set_ylabel("best gain-derived diagnostic [dB]")
    axes[1].set_title("Labels show optimal lab TPD [MHz]")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=7)

    im2 = axes[2].imshow(
        delta_temperature, origin="lower", aspect="auto",
        extent=[config.temperature_axis_c[0], config.temperature_axis_c[-1],
                config.delta_axis_ghz[0], config.delta_axis_ghz[-1]],
        cmap=cmap_dt)
    fig.colorbar(im2, ax=axes[2], label="best gain-derived diagnostic [dB]")
    mark(axes[2], best, "T_C", "Delta_GHz", c="cyan", edgecolor="k", s=70, zorder=5)
    axes[2].scatter([config.reference_temperature_c], [config.reference_delta_ghz],
                    c="white", edgecolor="k", s=45, zorder=5,
                    label=f"coarse {config.version} diagnostic")
    axes[2].set_xlabel("T [C]")
    axes[2].set_ylabel("one-photon detuning Δ [GHz]")
    axes[2].set_title("minimum over lab TPD and angle")
    axes[2].legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"wrote {path}")


def run(config: ScanConfig, out: str | Path | None = None) -> Path:
    method = config.response_method
    record = start_run(f"squeezing/tpd_angle_detail/{config.version}", out=out,
                       config=dict(velocity_step=config.velocity_step,
                                   velocity_cutoff=config.velocity_cutoff,
                                   response_method=method,
                                   velocity_measure=velocity_measure(
                                       method, config.velocity_step, config.velocity_cutoff),
                                   historical_replay=config.historical_replay))
    shape4 = (config.delta_axis_ghz.size, config.temperature_axis_c.size,
              config.angle_axis_deg.size, config.two_photon_axis_mhz.size)
    shape3 = shape4[:3]
    xi = np.full(shape4, np.nan)
    Gs = np.full(shape4, np.nan)
    Gc = np.full(shape4, np.nan)
    delta_k_z = np.full(shape4, np.nan)
    od_conj = np.full(shape4, np.nan)
    od_probe = np.full(shape4, np.nan)
    segment_od = np.full(shape3, np.nan)
    pump_scatter = np.full(shape3, np.nan)
    od_pump = np.full(shape3, np.nan)
    spatial_overlap_min = np.full(shape3, np.nan)
    phase_max_change = np.full(shape3, np.nan)

    jobs = [(i_delta, i_temp)
            for i_delta in range(config.delta_axis_ghz.size)
            for i_temp in range(config.temperature_axis_c.size)]
    workers = min(os.cpu_count() or 1, 8)
    print(f"Detailed {config.version} gain-derived diagnostic scan")
    print(f"  grid: Δ {shape4[0]} x T {shape4[1]} x angle {shape4[2]} "
          f"x δ {shape4[3]} = {np.prod(shape4)} sampled points")
    print(f"  atomic solves: {len(jobs)} groups on {workers} workers; "
          f"{shape4[2]} angle propagations per group")

    started = time.time()
    table_cache = _reuse_atomic_tables() if config.historical_replay else nullcontext()
    with (table_cache, blas_single_thread(),
          ThreadPoolExecutor(max_workers=workers) as executor):
        futures = {executor.submit(_compute_delta_temperature, config, *job): job
                   for job in jobs}
        completed = 0
        for future in as_completed(futures):
            group_results = future.result()
            for result in group_results:
                i_delta = result["i_delta"]
                i_temp = result["i_temp"]
                i_angle = result["i_angle"]
                index = (i_delta, i_temp, i_angle)
                xi[index] = result["xi"]
                Gs[index] = result["Gs"]
                Gc[index] = result["Gc"]
                delta_k_z[index] = result["delta_k_z"]
                od_conj[index] = result["od_conj"]
                od_probe[index] = result["od_probe"]
                segment_od[index] = result["segment_od"]
                pump_scatter[index] = result["pump_scatter"]
                od_pump[index] = result["od_pump"]
                spatial_overlap_min[index] = result["spatial_overlap_min"]
                phase_max_change[index] = result["phase_max_change"]
            completed += len(group_results)
            if completed % 50 == 0 or completed == int(np.prod(shape3)):
                print(f"  {completed}/{np.prod(shape3)} angle propagations "
                      f"({time.time() - started:.1f}s)", flush=True)

    selection = select_detuning(xi, Gs, Gc, exclude_edges=1, allow_nan_gap=True)
    gap, gap_bad = selection.gap, selection.gap_bad
    detuning_edge, trusted = selection.edge, selection.valid
    trusted_xi = np.where(trusted, xi, np.nan)
    best_idx = _best(trusted_xi)
    default_i_angle = int(np.argmin(
        np.abs(config.angle_axis_deg - fwm.SEEDED_PHASE_ANGLE_DEG)))
    default_xi = np.full_like(trusted_xi, np.nan)
    default_xi[:, :, default_i_angle, :] = trusted_xi[:, :, default_i_angle, :]
    default_idx = _best(default_xi)
    raw_idx = _best(np.where(np.isfinite(xi) & ~detuning_edge, xi, np.nan))
    rows = [
        _row(config, "trusted 4D best", best_idx, xi, Gs, Gc,
             od_conj, od_probe, delta_k_z),
        _row(config, "trusted default-angle best", default_idx, xi, Gs, Gc,
             od_conj, od_probe, delta_k_z),
        _row(config, "raw no-gap-gate best", raw_idx, xi, Gs, Gc,
             od_conj, od_probe, delta_k_z),
    ]
    print(f"  trusted points: {int(np.count_nonzero(trusted & np.isfinite(xi)))}/{xi.size}; "
          "validity gates unchanged (gap range, δ edges)")
    for row in rows:
        _print_row(row)

    out_npz = record.dir / "squeezing_tpd_angle_detail.npz"
    np.savez(
        out_npz,
        delta_ghz=config.delta_axis_ghz,
        temp_c=config.temperature_axis_c,
        angle_deg=config.angle_axis_deg,
        tpd_mhz=config.two_photon_axis_mhz,
        lab_tpd_mhz=config.lab_tpd_mhz,
        f_eom_mhz=config.f_eom_mhz,
        xi_dB=xi,
        G_s=Gs,
        G_c=Gc,
        gap=gap,
        gap_bad=gap_bad,
        tpd_edge=detuning_edge,
        trusted=trusted,
        delta_k_z=delta_k_z,
        od_conj=od_conj,
        od_probe=od_probe,
        segment_od=segment_od,
        pump_scatter=pump_scatter,
        od_pump=od_pump,
        spatial_overlap_min=spatial_overlap_min,
        phase_max_change=phase_max_change,
        best_idx=_index_array(best_idx),
        default_angle_idx=_index_array(default_idx),
        raw_idx=_index_array(raw_idx),
        summary_available=np.array([row["available"] for row in rows]),
        summary_labels=np.array([row["label"] for row in rows]),
        summary_lab_tpd_mhz=np.array([row["lab_tpd_mhz"] for row in rows]),
        summary_f_eom_mhz=np.array([row["f_eom_mhz"] for row in rows]),
        summary_values=np.array([
            [row["Delta_GHz"], row["T_C"], row["angle_deg"], row["TPD_MHz"],
             row["xi_dB"], row["G_s"], row["G_c"], row["gap"], row["od_conj"],
             row["od_probe"], row["delta_k_z"]]
            for row in rows]),
        qe=QE,
        loss=LOSS,
        line_strength=LINE_STRENGTH,
        velocity_step=config.velocity_step,
        velocity_cutoff=config.velocity_cutoff,
        gap_min=GAP_MIN,
        gap_max=GAP_MAX,
    )
    print(f"saved {out_npz}")
    _plot(config, xi, trusted, rows[:2],
          record.dir / f"squeezing_frontier_ideal_{config.version}_tpd_angle_detail.png")
    record.finish()
    return record.dir


def main(config: ScanConfig) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--historical-replay", "--historical-velocity-grid", action="store_true",
                    help="replay the historical grid solver and sampled velocity grid")
    args = ap.parse_args()
    if args.historical_replay:
        vstep, vcut = HISTORICAL_VELOCITY_GRID
        config = replace(config, velocity_step=vstep, velocity_cutoff=vcut, historical_replay=True)
    run(config)
