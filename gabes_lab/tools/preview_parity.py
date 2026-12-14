"""Preview versus precision parity in screen pixels (preview-default stage P0).

Measurement only: it adopts no threshold and changes no runtime path.

For each named case it runs the preview and the precision calculation of
the same inputs and maps both curves through one shared axis transform:
limits are autoscaled on the precision curve, then placed in a plot area
the size of the desktop or mobile layout. It reports:
- vertical displacement in device pixels at every vertex;
- the finite/invalid gap mask;
- extrema matched within 2 px;
- the same metrics inside zoom windows around each narrow precision peak;
- warm wall times for both tiers.

With --cold, every case runs in a fresh process, so first-use costs
(imports, Numba compilation) are included.

Limits of P0: this compares data through the shared transform, not the
rendered screen. Renderer-level checks (comparison component, line styles,
warnings, zoom UI) need the browser pass planned for P1.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime

import numpy as np

# ⟦AI⟧ Plot-area sizes in CSS px for the 1440 and 390 px layouts. These
# are approximations for P0 and are recorded in the summary with the results.
VIEWPORTS = {"desktop": (1100, 400), "mobile": (330, 220)}
MARGIN = 0.05            # autoscale margin, as Matplotlib uses by default
PROMINENCE_PX = 3.       # extrema tracked on screen
MATCH_PX = 2.            # horizontal match window for extrema
ZOOM_WIDTHS = 3.         # zoom window half-width in peak FWHMs

CASES = {
    "sas_default": ("sas", {}),
    "sas_od": ("sas", {"pump_power_mw": 0.}),
    "lambda_default": ("lambda", {}),
    "rydberg_default": ("rydberg_eit", {}),
    "magneto_default": ("magneto", {}),
    "psr_default": ("psr", {}),
    "fwm_lumped_default": ("fwm", {}),
    "fwm_z24_default": ("fwm", {"seeded_gain_model": "zeeman24_b0"}),
    "fwm_z24_hot": ("fwm", {"seeded_gain_model": "zeeman24_b0", "temp_c": 150.}),
    "fwm_z24_strong_pump": ("fwm", {"seeded_gain_model": "zeeman24_b0", "pump_mw": 1500.,
                                    "pump_waist_um": 200.}),
    "fwm_z24_weak_pump": ("fwm", {"seeded_gain_model": "zeeman24_b0", "pump_mw": 1.}),
    "fwm_z24_kim": ("fwm", {"seeded_gain_model": "zeeman24_b0", "opd": -0.8}),
}


def _precision_curves(scheme, p, preview):
    """The same curves from the ordinary calculation."""
    from gabes import preview as pv

    profile = scheme.preview_profile(p)
    if profile.adaptive:
        from gabes import fwm_zeeman_scan as zs

        delta = np.asarray(preview.curves[0].x)
        row = zs._row(zs._context(p), p, delta)
        return pv._gain_curves(delta, row, row["NF_dB"])
    inputs = {key: p[key] for key in (*scheme.solve_param_keys(p), *profile.extra_keys)}
    raw = scheme.materialize_raw((profile.solve or scheme.compute)(inputs), p)
    return tuple(profile.evaluate(scheme, p, raw))


def _limits(values):
    finite = values[np.isfinite(values)]
    if not finite.size:
        return None
    lo, hi = float(finite.min()), float(finite.max())
    span = hi - lo or max(abs(hi), 1.)
    return lo - MARGIN * span, hi + MARGIN * span


def _on_grid(x_ref, x, y):
    if x.shape == x_ref.shape and np.array_equal(x, x_ref):
        return y
    order = np.argsort(x)
    finite = np.isfinite(y[order])
    out = np.interp(x_ref, x[order][finite], y[order][finite], left=np.nan, right=np.nan)
    gaps = ~np.isfinite(np.interp(x_ref, x[order], np.where(finite, 0., np.nan)))
    out[gaps] = np.nan
    return out


def _extrema(px_y, px_x):
    """Extrema on screen. Peaks whose bases reach a gap are gap edges, not features."""
    from scipy.signal import find_peaks

    finite = np.isfinite(px_y)
    if not finite.any():
        return []
    found = []
    for sign in (1., -1.):
        filled = np.nan_to_num(sign * px_y, nan=np.nanmin(sign * px_y))
        peaks, props = find_peaks(filled, prominence=PROMINENCE_PX)
        for i, lo, hi in zip(peaks, props["left_bases"], props["right_bases"]):
            if finite[lo:hi + 1].all():
                found.append(float(px_x[i]))
    return sorted(found)


def _euclid(px_x, ref_px, test_px, reach=12):
    """Largest distance from a precision vertex to the preview polyline.

    Unlike the vertical shift, this does not inflate sub-pixel horizontal
    shifts on steep flanks.
    """
    worst = 0.
    n = px_x.size
    for i in np.flatnonzero(np.isfinite(ref_px)):
        # Isolated points between gaps belong to no segment: vertices count too.
        j = np.arange(max(0, i - reach), min(n, i + reach + 1))
        j = j[np.isfinite(test_px[j])]
        if not j.size:
            continue
        best = np.min(np.hypot(px_x[j] - px_x[i], test_px[j] - ref_px[i]))
        a = j[(j < n - 1)]
        a = a[np.isfinite(test_px[a + 1])]
        if a.size:
            x0, y0, dx, dy = px_x[a], test_px[a], px_x[a + 1] - px_x[a], test_px[a + 1] - test_px[a]
            t = np.clip(((px_x[i] - x0) * dx + (ref_px[i] - y0) * dy)
                        / np.maximum(dx * dx + dy * dy, 1e-300), 0, 1)
            best = min(best, np.min(np.hypot(x0 + t * dx - px_x[i], y0 + t * dy - ref_px[i])))
        worst = max(worst, float(best))
    return worst


def _compare(x, ref, test, width, height, limits=None):
    xl, yl = _limits(x), limits or _limits(ref)
    if xl is None or yl is None:
        return dict(empty=True)
    sx, sy = width / (xl[1] - xl[0]), height / (yl[1] - yl[0])
    px_x = (x - xl[0]) * sx
    ref_px, test_px = (ref - yl[0]) * sy, (test - yl[0]) * sy
    both = np.isfinite(ref_px) & np.isfinite(test_px)
    shift = np.abs(ref_px - test_px)[both]
    a, b = _extrema(ref_px, px_x), _extrema(test_px, px_x)
    missed = [v for v in a if not any(abs(v - w) <= MATCH_PX for w in b)]
    spurious = [w for w in b if not any(abs(v - w) <= MATCH_PX for v in a)]
    return dict(
        max_px=float(shift.max()) if shift.size else None,
        max_euclid_px=_euclid(px_x, ref_px, test_px),
        p99_px=float(np.percentile(shift, 99)) if shift.size else None,
        gap_mismatch=int(np.sum(np.isfinite(ref_px) != np.isfinite(test_px))),
        extrema=len(a), missed=len(missed), spurious=len(spurious),
        missed_at_px=missed[:5], spurious_at_px=spurious[:5])


def _zoom_windows(x, ref):
    from scipy.signal import find_peaks, peak_widths

    windows = []
    if not np.isfinite(ref).sum() > 3:
        return windows
    filled = np.nan_to_num(ref, nan=np.nanmedian(ref))
    span = np.ptp(filled) or 1.
    for sign in (1., -1.):
        peaks, _ = find_peaks(sign * filled, prominence=0.05 * span)
        if not peaks.size:
            continue
        # Interpolate the half-maximum crossings onto x: the grids are graded.
        _, _, left, right = peak_widths(sign * filled, peaks, rel_height=0.5)
        index = np.arange(x.size)
        for i, lo, hi in zip(peaks, np.interp(left, index, x), np.interp(right, index, x)):
            half = ZOOM_WIDTHS * max(hi - lo, 4 * abs(x[min(i + 1, x.size - 1)] - x[max(i - 1, 0)]) / 2)
            windows.append((float(x[i] - half), float(x[i] + half)))
    return windows[:8]


def _clear_caches():
    """Time each tier from the same state: no solve reused across tiers or repeats."""
    import sys as _sys

    module = _sys.modules.get("gabes.fwm_zeeman_gain")
    for name in ("_prepared", "_atomic_response"):
        getattr(getattr(module, name, None), "cache_clear", lambda: None)()


def measure(name, *, repeat=2):
    from gabes import preview as pv, schemes

    scheme_name, overrides = CASES[name]
    scheme = schemes.get(scheme_name)
    p = {**scheme.defaults(), **overrides}
    if scheme.preview_profile(p) is None:
        return dict(case=name, supported=False)
    times = dict(preview_s=[], precision_s=[])
    for _ in range(repeat):
        _clear_caches()
        t0 = time.perf_counter()
        preview = pv.compute_preview(scheme, p)
        times["preview_s"].append(time.perf_counter() - t0)
        _clear_caches()
        t0 = time.perf_counter()
        exact = _precision_curves(scheme, p, preview)
        times["precision_s"].append(time.perf_counter() - t0)
    curves = []
    for got, ref in zip(preview.curves, exact):
        x = np.asarray(ref.x, float)
        ref_y = np.asarray(ref.y, float)
        test_y = _on_grid(x, np.asarray(got.x, float), np.asarray(got.y, float))
        entry = dict(label=ref.y_label, points=int(x.size), viewports={}, zoom=[])
        for view, (w, h) in VIEWPORTS.items():
            entry["viewports"][view] = _compare(x, ref_y, test_y, w, h)
        for lo, hi in _zoom_windows(x, ref_y):
            inside = (x >= lo) & (x <= hi)
            if inside.sum() > 2:
                entry["zoom"].append(dict(window=[lo, hi], **_compare(
                    x[inside], ref_y[inside], test_y[inside], *VIEWPORTS["desktop"])))
        curves.append(entry)
    return dict(case=name, supported=True, method=preview.method, converged=preview.converged,
                provenance={k: v for k, v in preview.provenance.items()
                            if isinstance(v, (int, float, str, bool))},
                curves=curves, **times)


def _cold(name):
    out = subprocess.run([sys.executable, "-m", "gabes_lab.tools.preview_parity", "--case", name,
                          "--repeat", "1", "--json"], capture_output=True, text=True,
                         encoding="utf-8")
    if out.returncode:
        return dict(case=name, error=out.stderr[-2000:])
    return json.loads(out.stdout.strip().splitlines()[-1])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", action="append", choices=sorted(CASES))
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--cold", action="store_true", help="one fresh process per case")
    parser.add_argument("--json", action="store_true", help="print one JSON line, write nothing")
    parser.add_argument("--out", help="summary.json path (default runs/preview_parity/<stamp>/)")
    args = parser.parse_args(argv)
    names = args.case or list(CASES)
    results = []
    for name in names:
        try:
            results.append(_cold(name) if args.cold else measure(name, repeat=args.repeat))
        except Exception as error:  # record and continue: one failing case is a finding
            results.append(dict(case=name, error=f"{type(error).__name__}: {error}"))
    summary = dict(tool="preview_parity", stage="P0", cold=args.cold, viewports=VIEWPORTS,
                   prominence_px=PROMINENCE_PX, match_px=MATCH_PX, zoom_widths=ZOOM_WIDTHS,
                   note="Measurement only; no threshold adopted.", results=results)
    if args.json:
        print(json.dumps(results[0] if len(results) == 1 else summary, default=float))
        return summary
    from gabes_lab.blocks.io import write_json
    from gabes_lab.blocks.paths import find_repo_root

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S") + ("-cold" if args.cold else "")
    out = args.out or find_repo_root() / "runs" / "preview_parity" / stamp / "summary.json"
    print(write_json(out, summary))
    return summary


if __name__ == "__main__":
    main()
