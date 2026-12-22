"""
Capture a known-good FWM regression baseline from the CURRENT single-branch
FWM model (the only seeded model: dynamic pump depletion, Gaussian overlap,
vacuum plus pump-index phase mismatch). Run after intentional physics changes;
the resulting .npz is the frozen anchor that test_regression.py pins. The run
also rewrites baseline_focused_manifest.json: the new SHA-256, the current
anchors, and the previous anchors kept under a dated key.

    python tests/capture_baseline.py
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")          # no display needed
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gabes.schemes import fwm

# Two focused configs mirroring the app's "Fast" focused_spectrum settings.
WINDOW_GHZ = 0.55
CONFIGS = {
    "sim_optimum": dict(D_GHz=0.9, T=394.15, P_pump=0.6, P_probe=8e-6,
                        line_strength=1.0, loss_frac=0.055),
    "detuned": dict(D_GHz=1.5, T=383.15, P_pump=0.4, P_probe=10e-6,
                    line_strength=1.0, loss_frac=0.0),
}


def run(cfg):
    center = fwm.branch_center_GHz(cfg["D_GHz"], -1)
    return fwm.compute_spectrum(
        cfg["D_GHz"], T=cfg["T"], P_pump=cfg["P_pump"], P_probe=cfg["P_probe"],
        line_strength=cfg["line_strength"], loss_frac=cfg["loss_frac"],
        coarse_points=121, fine_points=0,
        scan_min=center - WINDOW_GHZ, scan_max=center + WINDOW_GHZ,
        velocity_step=5.0, velocity_cutoff=3.0, branch=-1,
    )


def main():
    saved = {}
    for name, cfg in CONFIGS.items():
        spec = run(cfg)
        saved[f"{name}__probe_axis_GHz"] = spec["probe_axis_GHz"]
        saved[f"{name}__G_s"] = spec["G_s"]
        saved[f"{name}__G_c"] = spec["G_c"]
        saved[f"{name}__gain_referred_noise_dB"] = spec[
            "gain_referred_noise_dB"]
        # Compatibility alias, intentionally pinned to the primary diagnostic.
        saved[f"{name}__S_dB"] = spec["S_dB"]
        print(f"[{name}]  max G_s = {spec['G_s'].max():.4f}"
              f"   min diagnostic dB = {spec['gain_referred_noise_dB'].min():.4f}"
              f"   n_points = {spec['probe_axis_GHz'].size}"
              f"   Floquet = N_F={spec['floquet_order']}/"
              f"{spec['floquet_convergence']['comparison_order']} "
              f"{spec['floquet_convergence']['status']}")

    out = Path(__file__).resolve().parent / "baseline_focused.npz"
    np.savez_compressed(out, **saved)
    print(f"\nSaved baseline: {out}")
    _update_manifest(out, saved, spec)


# The value change this capture records; edit together with the physics change.
CHANGE = dict(
    key="pre_steck_rev_234_anchors",
    classification="full-model snapshot updated to Steck D Line Data rev. 2.3.4 "
                   "(8 August 2025) atomic constants",
    reason=("2026-12-22 user decision: update Rb85, Rb87 and Cs133 line data "
            "and constants.I_SAT (4.484 -> 4.4876 mW/cm^2) to Steck rev. 2.3.4 "
            "and recapture GABES's own focused baseline."),
)


def _update_manifest(out, saved, spec):
    path = out.with_name("baseline_focused_manifest.json")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if CHANGE["key"] not in manifest:
        manifest[CHANGE["key"]] = manifest["current_anchors"]
        manifest["change_reason"] = manifest["change_reason"] + " " + CHANGE["reason"]
    manifest["classification"] = CHANGE["classification"]
    manifest["sha256"] = hashlib.sha256(out.read_bytes()).hexdigest()
    manifest["current_anchors"] = {
        "floquet_order": int(spec["floquet_order"]),
        "comparison_order": int(spec["floquet_convergence"]["comparison_order"]),
        **{f"{name}_max_{key}": float(np.max(saved[f"{name}__{key}"]))
           for name in CONFIGS for key in ("G_s", "G_c")},
    }
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Updated manifest: {path}")


if __name__ == "__main__":
    main()
