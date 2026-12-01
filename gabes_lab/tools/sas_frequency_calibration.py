"""SAS-only frequency-axis calibration for a single continuous test sweep."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.polynomial import Polynomial
from scipy.signal import savgol_filter

from gabes._csv_numeric import decode_csv_text
from gabes.optical_frequency import reference_offset_hz
from gabes_lab.blocks import io, provenance
from gabes_lab.blocks.figures import save_figure
from gabes_lab.blocks.runner import start_run


NOV24 = {
    "line": "D1",
    "time_column": "x-axis",
    "time_unit": "s",
    "sas_column": "1",
    "signal_column": "3",
    "direction": "increasing",
    "branch_ms": [-47, -0.5],
    "export_ms": [-44, -0.5],
    "anchors": [
        {"isotope": "Rb85", "ground_f": 3, "excited_f": 3, "window_ms": [-47, -45]},
        {"isotope": "Rb85", "ground_f": 2, "excited_f": 2, "window_ms": [-7.6, -6.2]},
        {"isotope": "Rb85", "ground_f": 2, "excited_f": [2, 3], "window_ms": [-5.2, -4]},
        {"isotope": "Rb85", "ground_f": 2, "excited_f": 3, "window_ms": [-2.9, -1.6]},
    ],
}


@dataclass(frozen=True)
class Anchor:
    label: str
    time_ms: float
    detuning_mhz: float
    role: str = "fit"


def transition_marker(line, isotope, ground_f, excited_f):
    """Return an allowed transition or same-ground-F crossover in the Rb85 frame."""
    excited = excited_f if isinstance(excited_f, list) else [excited_f]
    if len(excited) not in (1, 2) or len(set(excited)) != len(excited):
        raise ValueError("excited_f needs one level or two distinct crossover levels.")
    offsets = [
        reference_offset_hz(isotope, line, reference="hyperfine_transition",
                            ground_f=ground_f, excited_f=target)
        for target in excited
    ]
    label = f"{isotope} F{ground_f}->F'" + "/".join(map(str, excited))
    return label, float(np.mean(offsets) / 1e6)


def _interval(value, field):
    lo, hi = map(float, value)
    if not np.isfinite([lo, hi]).all() or lo >= hi:
        raise ValueError(f"{field} needs two finite endpoints in increasing order.")
    return lo, hi


def read_capture(path, config):
    source, encoding = decode_csv_text(path.read_bytes())
    columns = [str(config[key]) for key in ("time_column", "sas_column", "signal_column")]
    if len(set(columns)) != len(columns):
        raise ValueError("Time, SAS and detector columns must be distinct.")
    scale = {"s": 1000.0, "ms": 1.0}[config["time_unit"]]
    reader = csv.reader(source.splitlines())
    for header in reader:
        header = [value.strip() for value in header]
        if all(column in header for column in columns):
            if any(header.count(column) != 1 for column in columns):
                raise ValueError("Column names must be unique in the capture header.")
            indices = [header.index(column) for column in columns]
            break
    else:
        raise ValueError(f"Capture header must contain {columns}.")

    branch = _interval(config["branch_ms"], "branch_ms")
    rows = []
    previous_time = -np.inf
    for row in reader:
        try:
            time_ms = scale * float(row[indices[0]])
        except (ValueError, IndexError):
            continue
        if not np.isfinite(time_ms) or not branch[0] <= time_ms <= branch[1]:
            continue
        if time_ms <= previous_time:
            raise ValueError("Capture times within branch_ms must increase strictly.")
        previous_time = time_ms
        signals = []
        for index in indices[1:]:
            try:
                value = float(row[index])
            except (ValueError, IndexError):
                value = np.nan
            signals.append(value if np.isfinite(value) else np.nan)
        rows.append([time_ms, *signals])
    if len(rows) < 5:
        raise ValueError("At least five samples are needed inside branch_ms.")
    return np.asarray(rows).T, encoding


def _peak_trace(time_ms, sas):
    spacing = np.diff(time_ms)
    cadence = np.median(spacing)
    if not np.isfinite(sas).all() or np.max(abs(spacing / cadence - 1)) > 0.05:
        raise ValueError("Peak search needs finite SAS samples and regular time spacing. "
                         "Enter measured time_ms anchors for irregular or incomplete SAS.")
    # Preserve the 0.25 ms and 2.25 ms windows of the 50-us Nov24 analysis.
    largest = len(sas) if len(sas) % 2 else len(sas) - 1
    narrow = max(5, round(0.25 / cadence) | 1)
    broad = min(largest, max(narrow + 2, round(2.25 / cadence) | 1))
    if broad <= narrow:
        raise ValueError("Branch is too short for the SAS peak filter. Enter measured time_ms anchors.")
    return savgol_filter(sas, narrow, 2) - savgol_filter(sas, broad, 2)


def locate_anchors(time_ms, sas, config):
    anchors = []
    contrast = None
    for spec in config["anchors"]:
        label, detuning = transition_marker(
            config["line"], spec["isotope"], spec["ground_f"], spec["excited_f"])
        role = spec.get("role", "holdout" if isinstance(spec["excited_f"], list) else "fit")
        if role not in ("fit", "holdout"):
            raise ValueError(f"{label}: role must be fit or holdout.")
        if ("time_ms" in spec) == ("window_ms" in spec):
            raise ValueError(f"{label}: supply either time_ms or window_ms.")
        if "time_ms" in spec:
            center = float(spec["time_ms"])
        else:
            lo, hi = _interval(spec["window_ms"], "window_ms")
            if contrast is None:
                contrast = _peak_trace(time_ms, sas)
            polarity = {"positive": 1, "negative": -1}[spec.get("polarity", "positive")]
            feature = polarity * contrast
            window = np.flatnonzero((time_ms >= lo) & (time_ms <= hi))
            if window.size < 3:
                raise ValueError(f"{label}: window needs at least three samples.")
            peak = int(window[np.argmax(feature[window])])
            if feature[peak] <= 0:
                raise ValueError(f"{label}: no peak with the specified polarity in window_ms.")
            if not (window[0] < peak < window[-1] and 2 <= peak < len(time_ms) - 2):
                raise ValueError(f"{label}: peak reached a window or branch edge. Review window_ms.")
            local = slice(peak - 2, peak + 3)
            vertex = Polynomial.fit(time_ms[local] - time_ms[peak], feature[local], 2).convert()
            delta = -vertex.coef[1] / (2 * vertex.coef[2]) if vertex.coef[2] < 0 else np.nan
            center = time_ms[peak] + delta
            if not (max(lo, time_ms[peak - 1]) <= center <= min(hi, time_ms[peak + 1])):
                raise ValueError(f"{label}: peak is unresolved. Review the window or supply time_ms.")
        if not time_ms[0] <= center <= time_ms[-1]:
            raise ValueError(f"{label}: anchor lies outside captured branch samples.")
        anchors.append(Anchor(label, float(center), detuning, role))
    return sorted(anchors, key=lambda anchor: anchor.time_ms)


def _slope_bounds(model, lower, upper):
    slope = model.deriv()
    extrema = model.deriv(2).roots()
    points = [lower, upper]
    points.extend(root.real for root in extrema if np.isreal(root) and lower < root.real < upper)
    slopes = slope(points)
    return float(np.min(slopes)), float(np.max(slopes))


def _rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def _loo_rms(time, detuning, degree):
    errors = []
    for index in range(len(time)):
        other = np.arange(len(time)) != index
        model = Polynomial.fit(time[other], detuning[other], degree)
        errors.append(model(time[index]) - detuning[index])
    return _rms(errors)


def fit_axis(anchors, degree, direction):
    """Fit only designated references and require a monotone interpolation."""
    minimum = {1: 2, 2: 3, 3: 5}[degree]
    sign = {"increasing": 1, "decreasing": -1}[direction]
    if any(b.time_ms <= a.time_ms or sign * (b.detuning_mhz - a.detuning_mhz) <= 0
           for a, b in zip(anchors, anchors[1:])):
        raise ValueError("Anchor times and frequencies disagree with the selected scan direction.")
    fitted = [anchor for anchor in anchors if anchor.role == "fit"]
    if len(fitted) < minimum:
        raise ValueError(f"Degree {degree} requires at least {minimum} fit anchors.")
    time, detuning = np.array([(a.time_ms, a.detuning_mhz) for a in fitted]).T
    model = Polynomial.fit(time, detuning, degree)
    lower, upper = float(time[0]), float(time[-1])
    slope_min, slope_max = _slope_bounds(model, lower, upper)
    if sign * (slope_min if sign > 0 else slope_max) <= 0:
        raise ValueError("Fitted frequency reverses or flattens within the anchor span. "
                         "Review anchor identities or try a lower degree.")
    checks = []
    for anchor in anchors:
        inside = lower <= anchor.time_ms <= upper
        checks.append({
            "label": anchor.label,
            "role": anchor.role,
            "time_ms": anchor.time_ms,
            "detuning_mhz": anchor.detuning_mhz,
            "residual_mhz": float(model(anchor.time_ms) - anchor.detuning_mhz),
            "inside_fit_span": inside,
        })
    diagnostics = {
        "degree": degree,
        "direction": direction,
        "fit_span_ms": [lower, upper],
        "max_fit_anchor_gap_ms": float(np.max(np.diff(time))),
        "slope_range_mhz_per_ms": [slope_min, slope_max],
        "fit_residual_dof": len(fitted) - degree - 1,
        "fit_rms_mhz": _rms(model(time) - detuning),
        "loo_rms_mhz": {
            str(order): _loo_rms(time, detuning, order)
            for order in range(1, degree + 1) if len(time) >= order + 2
        },
        "polynomial_scaled_basis": {
            "coefficients": model.coef.tolist(),
            "domain_ms": model.domain.tolist(),
            "window": model.window.tolist(),
        },
        "anchors": checks,
    }
    return model, diagnostics


def _plot(path, time, sas, model, diagnostics, export, source_name):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, (signal_ax, curve_ax) = plt.subplots(2, 1, sharex=True, figsize=(9, 5.5),
                                              layout="constrained")
    start, stop = diagnostics["fit_span_ms"]
    signal_ax.plot(time, sas, color="#233950", lw=1, label="SAS signal")
    curve_ax.plot(time[export], model(time[export]) / 1000, color="#007d83", lw=2.3,
                  label="Exported calibration")
    in_span = (time >= start) & (time <= stop)
    curve_ax.plot(time[in_span], model(time[in_span]) / 1000, color="#007d83", lw=0.7)
    fit = [a for a in diagnostics["anchors"] if a["role"] == "fit"]
    curve_ax.plot([a["time_ms"] for a in fit], [a["detuning_mhz"] / 1000 for a in fit],
                  color="#5c6872", lw=1, linestyle="--", label="Piecewise linear")
    for role, color, marker in (("fit", "#285ca3", "o"), ("holdout", "#ae5415", "D")):
        points = [a for a in diagnostics["anchors"] if a["role"] == role]
        if not points:
            continue
        t = [a["time_ms"] for a in points]
        f = [a["detuning_mhz"] / 1000 for a in points]
        signal_ax.scatter(t, np.interp(t, time, sas), color=color, marker=marker, label=role)
        curve_ax.scatter(t, f, color=color, marker=marker, zorder=4)
    signal_ax.set(title=source_name, ylabel="SAS signal")
    signal_ax.legend(loc="best", frameon=False, ncol=3)
    curve_ax.set(xlabel="Scope time (ms)", ylabel="Detuning (GHz)")
    curve_ax.legend(loc="best", frameon=False)
    for axis in (signal_ax, curve_ax):
        axis.grid(alpha=0.2)
    save_figure(fig, path, dpi=145)


def calibrate(path, config, degree, output, plot=True):
    (time, sas, signal), encoding = read_capture(path, config)
    anchors = locate_anchors(time, sas, config)
    model, report = fit_axis(anchors, degree, config["direction"])
    requested = _interval(config.get("export_ms", config["branch_ms"]), "export_ms")
    lower, upper = report["fit_span_ms"]
    export = ((time >= max(lower, requested[0])) & (time <= min(upper, requested[1]))
              & np.isfinite(signal))
    if np.count_nonzero(export) < 5:
        raise ValueError("At least five finite detector samples must fall inside the export and fit spans.")
    detuning = model(time[export]) / 1000
    fit = [anchor for anchor in anchors if anchor.role == "fit"]
    linear = np.interp(time[export], [a.time_ms for a in fit], [a.detuning_mhz for a in fit])
    report.update(
        source=provenance.file_record(path), source_encoding=encoding,
        detuning_origin=f"Rb85 {config['line']} centroid",
        branch_ms=list(config["branch_ms"]), export_requested_ms=list(requested),
        export_ms=[float(time[export][0]), float(time[export][-1])],
        exported_rows=int(np.count_nonzero(export)),
        max_delta_from_piecewise_linear_mhz=float(np.max(abs(detuning * 1000 - linear))),
    )
    output.mkdir(parents=True, exist_ok=True)
    np.savetxt(output / "axis.csv", np.column_stack((time[export], detuning, sas[export], signal[export])),
               delimiter=",", header="time_ms,detuning_GHz,sas_signal,detector_signal", comments="")
    np.savetxt(output / "od_input.csv", np.column_stack((detuning, signal[export])),
               delimiter=",", header="detuning_GHz,detector_signal", comments="")
    io.write_json(output / "calibration.json", report)
    if plot:
        _plot(output / "calibration", time, sas, model, report, export, path.name)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="+", type=Path, help="CSV files or flat CSV directories")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--preset", choices=["nov24"])
    choice.add_argument("--config", type=Path, help="JSON configuration for a new scan")
    parser.add_argument("--degree", type=int, choices=[1, 2, 3], default=2)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args(argv)
    config = NOV24 if args.preset else io.read_json(args.config)
    paths = []
    for entry in args.input:
        if entry.is_dir():
            paths.extend(sorted(path for path in entry.glob("*.csv") if path.is_file()))
        elif entry.is_file():
            paths.append(entry)
        else:
            parser.error(f"Input does not exist: {entry}")
    paths = list(dict.fromkeys(path.resolve() for path in paths))
    if not paths:
        parser.error("No CSV files found.")
    failures = {}
    with start_run("sas_frequency", config={"calibration": config, "degree": args.degree},
                   argv=argv) as run:
        for index, path in enumerate(paths, 1):
            try:
                report = calibrate(path, config, args.degree, run.dir / f"{index:03d}-{path.stem}",
                                   plot=not args.no_plot)
            except (ValueError, KeyError, TypeError, OSError) as exc:
                failures[str(path)] = str(exc)
                print(f"{path.name}: {exc}")
                continue
            print(f"{path.name}: {report['exported_rows']} rows, "
                  f"{report['fit_residual_dof']} fit residual degrees of freedom")
        io.write_json(run.dir / "failures.json", failures)
        print(run.dir)
        if failures:
            raise SystemExit(f"Calibration failed for {len(failures)} of {len(paths)} input(s).")


if __name__ == "__main__":
    main()
