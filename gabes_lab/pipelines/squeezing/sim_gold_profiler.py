"""Compare the Sim Gold appearance with the manual's upper slide-16 panel.

Run from the repository root with:
    python -m gabes_lab.pipelines.squeezing.sim_gold_profiler SOURCE_PNG

Input is the original exported slide media image, with the exact hash kept in
the product model. Outputs in runs/squeezing/sim_gold_profiler/ are comparisons
of the displayed appearance and do not calibrate the raw camera response.
"""

import argparse
from dataclasses import asdict
from pathlib import Path

from matplotlib.colors import LinearSegmentedColormap, rgb_to_hsv
import numpy as np
from PIL import Image
from scipy.optimize import least_squares

from gabes_lab.blocks.figures import pyplot, save_figure
from gabes_lab.blocks.io import write_json
from gabes_lab.blocks.provenance import file_record
from gabes_lab.blocks.runner import start_run
from sabes.sim_gold_profiler import (
    SOURCE_MEDIA, SOURCE_SHA256, SPOTS, Spot, appearance_signal, sim_gold_profiler,
)


CROP = (109, 170, 767, 445)  # x0, y0, x1, y1, native screen pixels
PIXELS_PER_MM = 134.0       # separation of the marked 1 mm ticks on both axes
TICK_PIXELS = {"x": [142, 276, 410, 544, 678], "y": [89, 223, 357, 491, 625]}
CORE_GUESSES = ((216, 306), (444, 308), (685, 307))
CORE_ROIS = ((136, 225, 300, 390), (365, 230, 518, 386), (610, 238, 756, 383))
DISPLAY_MAP = LinearSegmentedColormap.from_list(
    "profiler-display",
    [(0, "#000000"), (0.23, "#0000ff"), (0.42, "#00ffff"),
     (0.62, "#00ff00"), (0.81, "#ffff00"), (1, "#ff0000")],
)


def read_target(path):
    """Extract a hue/value display proxy and remove known UI overlays."""
    record = file_record(path)
    if record["sha256"] != SOURCE_SHA256:
        raise ValueError("source image does not match the original upper slide-16 panel hash")
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB").crop(CROP)) / 255.0
    hsv = rgb_to_hsv(rgb)
    hue, saturation, value = np.moveaxis(hsv, -1, 0)
    # The software's pseudocolor scale starts at black, becomes bright blue
    # and then moves through cyan, green and yellow to red. Give brightness
    # the first 23% and use descending hue for brighter, colored pixels.
    # Pixels just past red wrap near hue=1 and still represent the bright end.
    hue = np.where(hue >= 5 / 6, hue - 1, hue)
    signal = value * (0.23 + 0.77 * np.clip(1 - 1.5 * hue, 0, 1))
    signal = np.where(saturation >= 0.20, signal, 0.0)
    x0, y0, x1, y1 = CROP
    px, py = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
    # Remove the dotted ROI frame and its small blue center handles.
    edge_x = (np.abs(px - 355) <= 1) | (np.abs(px - 525) <= 1)
    edge_y = (np.abs(py - 150) <= 1) | (np.abs(py - 450) <= 1)
    handles = ((np.abs(py - 310) <= 1)
               & ((np.abs(px - 355) <= 4) | (np.abs(px - 525) <= 4)))
    valid = ~((edge_x & (py >= 150) & (py <= 450)) | (edge_y & (px >= 355) & (px <= 525)) | handles)
    signal = np.maximum(signal - np.median(signal[valid]), 0.0)
    return record, rgb, signal / signal[valid].max(), px, py, valid


def roi_mask(px, py, bounds):
    x0, y0, x1, y1 = bounds
    return (px >= x0) & (px < x1) & (py >= y0) & (py < y1)


def fit_spots(source, px, py, valid):
    """Fit two elliptical Gaussian spots and an elliptical pump core/annulus."""
    absolute_spots = []
    for spot, (guess_x, guess_y), bounds in zip(SPOTS, CORE_GUESSES, CORE_ROIS):
        roi = valid & roi_mask(px, py, bounds)
        x = (px[roi] - guess_x) / PIXELS_PER_MM
        y = (guess_y - py[roi]) / PIXELS_PER_MM
        target = source[roi]
        guess = [0, 0, *spot.width_mm, spot.amplitude]
        lower = [-0.12, -0.12, 0.07, 0.07, 0.02]
        upper = [0.12, 0.12, 0.70, 0.70, 1.30]
        if spot.name == "pump":
            guess += [spot.ring_radius_mm, spot.ring_width_mm, spot.ring_amplitude, spot.ring_y_over_x]
            lower += [0.20, 0.06, 0.02, 0.75]
            upper += [0.47, 0.30, 0.50, 1.30]

        def make_spot(parameters):
            dx, dy, wx, wy, amplitude, *ring = parameters
            return Spot(spot.name, (dx, dy), (wx, wy), amplitude, *ring)

        result = least_squares(
            lambda p: appearance_signal(x, y, (make_spot(p),)) - target,
            guess, bounds=(lower, upper), loss="soft_l1", f_scale=0.035,
        )
        if not result.success:
            raise RuntimeError(f"profile fit did not converge for {spot.name}: {result.message}")
        fit = make_spot(result.x)
        dx, dy = fit.center_mm
        absolute_spots.append((fit, guess_x + dx * PIXELS_PER_MM, guess_y - dy * PIXELS_PER_MM))
    _, origin_x, origin_y = absolute_spots[1]
    fitted = []
    for spot, cx, cy in absolute_spots:
        values = asdict(spot)
        values["center_mm"] = ((cx - origin_x) / PIXELS_PER_MM, (origin_y - cy) / PIXELS_PER_MM)
        fitted.append(Spot(**values))
    return (origin_x, origin_y), fitted


def half_max_width(axis, signal, center):
    """Width around the specified core peak with interpolated half-height edges."""
    near = np.abs(axis - center) <= 0.08
    peak_index = np.flatnonzero(near)[np.argmax(signal[near])]
    level = signal[peak_index] / 2
    before = np.flatnonzero(signal[:peak_index] < level)[-1]
    after = np.flatnonzero(signal[peak_index + 1:] < level)[0] + peak_index + 1
    left = np.interp(level, signal[before:before + 2], axis[before:before + 2])
    right = np.interp(level, signal[after - 1:after + 1][::-1], axis[after - 1:after + 1][::-1])
    return float(right - left)


def comparison_metrics(signal, model, x_axis, y_axis, valid, spot_rois):
    """Return independent cut, core width, and annulus observables."""
    x_grid, y_grid = np.meshgrid(x_axis, y_axis)
    y_center = np.argmin(np.abs(y_axis))
    x_center = np.argmin(np.abs(x_axis))
    metrics = {}
    for tag, field in [("reference", signal), ("reproduction", model)]:
        # A 3-pixel mean stabilizes the display proxy against pixel noise.
        horizontal = field[y_center - 1:y_center + 2].mean(axis=0)
        vertical = field[:, x_center - 1:x_center + 2].mean(axis=1)
        sample_radii = np.arange(0.005, .55, .01)
        r = np.hypot(x_grid, y_grid)
        radial = np.array([field[valid & (np.abs(r - v) <= .005)].mean() for v in sample_radii])
        annulus = (sample_radii >= .22) & (sample_radii <= .46)
        ring_index = np.flatnonzero(annulus)[np.argmax(radial[annulus])]
        valley = radial[(sample_radii >= .14) & (sample_radii < sample_radii[ring_index])]
        widths, centroids = {}, {}
        for spot, roi in zip(SPOTS, spot_rois):
            cx, cy = spot.center_mm
            spot_row = np.argmin(np.abs(y_axis - cy))
            spot_col = np.argmin(np.abs(x_axis - cx))
            along_x = field[spot_row - 1:spot_row + 2].mean(axis=0)
            along_y = field[:, spot_col - 1:spot_col + 2].mean(axis=1)
            widths[spot.name] = [half_max_width(x_axis, along_x, cx),
                                 half_max_width(y_axis[::-1], along_y[::-1], cy)]
            weights = field[roi]
            centroids[spot.name] = [np.average(axis[roi], weights=weights) for axis in (x_grid, y_grid)]
        metrics[tag] = dict(fwhm_mm=widths, centroid_mm=centroids, ring_radius_mm=sample_radii[ring_index],
                            ring_over_peak=radial[ring_index] / radial[0],
                            ring_over_valley=radial[ring_index] / valley.min(),
                            horizontal=horizontal, vertical=vertical, radial=radial)
    cuts = (metrics["reference"], metrics["reproduction"])
    horizontal_valid = valid[y_center - 1:y_center + 2].all(axis=0)
    vertical_valid = valid[:, x_center - 1:x_center + 2].all(axis=1)
    summary = dict(
        image_rmse=float(np.sqrt(np.mean((signal[valid] - model[valid]) ** 2))),
        horizontal_rmse=float(np.sqrt(np.mean((cuts[0]["horizontal"][horizontal_valid]
                                               - cuts[1]["horizontal"][horizontal_valid]) ** 2))),
        vertical_rmse=float(np.sqrt(np.mean((cuts[0]["vertical"][vertical_valid]
                                             - cuts[1]["vertical"][vertical_valid]) ** 2))),
    )
    metrics["reference"]["horizontal"] = np.where(horizontal_valid, cuts[0]["horizontal"], np.nan)
    metrics["reference"]["vertical"] = np.where(vertical_valid, cuts[0]["vertical"], np.nan)
    return metrics, summary, sample_radii


def render_comparison(rgb, model, x_axis, y_axis, metrics, output):
    plt = pyplot()
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.9), layout="constrained")
    fig.suptitle("Sim Gold / Slide 16: relative profiler appearance", weight="bold", fontsize=15)
    extent = (x_axis[0] - .5 / PIXELS_PER_MM, x_axis[-1] + .5 / PIXELS_PER_MM,
              y_axis[-1] - .5 / PIXELS_PER_MM, y_axis[0] + .5 / PIXELS_PER_MM)
    axes[0, 0].imshow(rgb, extent=extent)
    axes[0, 1].imshow(model, extent=extent, cmap=DISPLAY_MAP, vmin=0, vmax=1)
    for ax, title in zip(axes[0], ("Recorded profiler display", "Empirical reproduction")):
        ax.set(xlabel="x (mm on displayed ruler)", ylabel="y (mm on displayed ruler)", title=title)
        for spot in SPOTS:
            ax.text(spot.center_mm[0], -.82, spot.name, color="#eaf1ff", ha="center", fontsize=9)
    for ax, cut, axis in zip(axes[1], ("horizontal", "vertical"), (x_axis, y_axis)):
        ax.plot(axis, metrics["reference"][cut], color="#315b8f", label="Raster display proxy")
        ax.plot(axis, metrics["reproduction"][cut], color="#c04c30", lw=1.5, ls="--",
                label="Empirical reproduction")
        ax.set(xlabel=f"{'x' if cut == 'horizontal' else 'y'} (mm on displayed ruler)",
               ylabel="Relative display signal", title=f"{cut.capitalize()} cut through pump core")
        ax.legend(frameon=False, loc="upper right", fontsize=8)
        ax.grid(alpha=.2)
    save_figure(fig, output, ("png",), dpi=180)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    record, rgb, source, px, py, valid = read_target(args.image)
    profile = sim_gold_profiler()
    with start_run("squeezing/sim_gold_profiler", out=args.out, argv=[],
                   config={"source": record, "model_id": profile.model_id}) as run:
        (cx, cy), fitted = fit_spots(source, px, py, valid)
        x_axis = (px[0] - cx) / PIXELS_PER_MM
        y_axis = (cy - py[:, 0]) / PIXELS_PER_MM
        model = appearance_signal(x_axis[None, :], y_axis[:, None])
        model /= model.max()
        spot_rois = [valid & roi_mask(px, py, bounds) for bounds in CORE_ROIS]
        metrics, summary, r = comparison_metrics(source, model, x_axis, y_axis, valid, spot_rois)
        cut_keys = ("horizontal", "vertical", "radial")
        np.savez(run.path("profiles.npz"), x_mm=x_axis, y_mm=y_axis, r_mm=r,
                 **{f"{tag}_{k}": m[k] for tag, m in metrics.items() for k in cut_keys})
        write_json(run.path("summary.json"), dict(
            source={**record, "location": profile.source, "media_entry": SOURCE_MEDIA},
            normalization=profile.normalization, model_id=profile.model_id,
            camera_reference={"distance_m": profile.distance_m, "face": profile.reference_face,
                              "provenance": profile.distance_provenance},
            roi_px=CROP, spot_rois_px=CORE_ROIS, pixels_per_displayed_mm=PIXELS_PER_MM,
            ticks_px=TICK_PIXELS, pump_origin_px=(cx, cy),
            color_treatment="HSV display proxy with hue clipping, ROI overlay mask, median background subtraction",
            fitted_spots=[asdict(s) for s in fitted], product_spots=[asdict(s) for s in SPOTS],
            target_and_reproduction={tag: {k: v for k, v in m.items() if k not in cut_keys}
                                     for tag, m in metrics.items()},
            residuals=summary,
        ), default=lambda value: value.item())
        render_comparison(rgb, model, x_axis, y_axis, metrics, run.path("comparison"))
    print(run.dir)


if __name__ == "__main__":
    main()
