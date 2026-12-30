"""Measure the two quantization axes on isolated, single-threaded OD trials.

    python -B -m gabes_lab.tools.od_axis_validation local
    python -B -m gabes_lab.tools.od_axis_validation readout --m3 runs/m3

The local matrix samples the strongest thermal transition in the atom frame.
It is not a propagated finite-power spectrum or a quadrature recommendation.
The zero-power curves bypass both axes. The finite-power study reassembles a
separate, saved pair of complete scans and refines only the disputed rows.
Trials patch internal routines temporarily. Use a fresh process.
"""
import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from gabes import beam, core, field_ballistic as fb, field_spectrum as fs, od_model, species
from gabes.lineshape import level_crossing
from gabes_lab.blocks import io, provenance
from gabes_lab.blocks.runner import start_run
from gabes_lab.tools import _field_axis, od_axis_diagnostic as audit


POWERS_UW = (0., .1, 100., 2000.)
GRIDS = (96, 192, 384)
AXES = ("k", "E")


def _conditions():
    for iso, line, temp, bx in product((species.RB85, species.RB87), ("D1", "D2"),
                                      (20., 200.), (0., 5., -5., 100., -100.)):
        yield od_model.ODConditions(iso.label, line, temp, 12.5, od_model.FIELD_HISTORY_REFERENCE,
                                    probe_waist_mm=1., od_field_x_ut=bx)


def _inputs(c):
    (part, _, _), = fs._rb_components(c)
    atom = species.build_manifold(part.isotope, part.line)
    center = atom.omega[np.argmax(atom.S_abs * atom.p_ground[atom.g_idx])]
    peaks = tuple(beam.peak_intensity(p * 1e-6, part.waist) for p in POWERS_UW)
    return (part.isotope, part.line, part.temperature, part.width, part.waist,
            tuple(c.field_ut), tuple(c.probe_jones), center, peaks)


def _row(args, mode, grid):
    # The older M3 experiment also canonicalizes rotated linear polarization.
    # Apply this study's narrower scope to the unrotated inputs first.
    if mode == "E" and (any(args[5][1:]) or args[6] != (1., 0.)):
        raise ValueError("Expected an x-polarized probe in a parallel field")
    observer = audit.Audit(mode, retain=True)
    conditions = []
    lapack = fb.linalg.get_lapack_funcs

    def watch(name, *pos, **kw):
        solver = lapack(name, *pos, **kw)
        if name != "gecon":
            return solver

        def measure(*a):
            rcond, info = solver(*a)
            conditions.append([float(rcond) if np.isfinite(rcond) else None, int(info)])
            return rcond, info

        return measure

    record = dict(attempts=observer.attempts, rcond_info=conditions)
    start = perf_counter()
    with observer.observe(), patch.object(fb.linalg, "get_lapack_funcs", watch):
        try:
            y, accepted = fs._rest_row.__wrapped__(*args, grid)
            record.update(accepted=accepted.nx, values_m2=y.tolist())
        except ArithmeticError as exc:
            record.update(error=str(exc))
    record["elapsed_s"] = perf_counter()-start
    return record, observer.stages


def _stage_errors(k, e):
    # Compare the corresponding stage in the original k basis. A retry
    # mismatch, or a ray-at-a-time fallback, can change the stage ordering.
    if not k or len(k) != len(e) or any(a[1].shape != b[1].shape for a, b in zip(k, e)):
        return None
    result = {}
    for i, name in ((1, "population"), (2, "trace")):
        errors = [np.max(np.abs(left[i] - right[i])) for left, right in zip(k, e)]
        result[name] = [float(max(errors[j::2], default=0.)) for j in (0, 1)]
    return result


def _compare_grids(rows):
    # Per-component comparisons avoid concealing a discrepancy in a weak beam.
    values = {m: np.array([row[m]["values_m2"] for row in rows]) for m in AXES}
    k, e = (values[m] for m in AXES)
    relative = np.abs(k-e)/np.abs(k)
    changes = {m: np.abs(np.diff(y, axis=0))/np.abs(y[:-1]) for m, y in values.items()}
    refined = np.minimum(*(change[-1] for change in changes.values()))
    ordered = all(np.all((x <= 1e-12) | (x < prev)) for prev, x in zip(relative, relative[1:]))
    return dict(relative=relative.tolist(), refinements={m: a.tolist() for m, a in changes.items()},
                decreasing_outside_roundoff=ordered, same_grid_parity=bool(np.all(relative <= 1e-12)),
                smaller_than_refinement=bool(np.all((relative[-1] <= 1e-12) | (relative[-1] < refined))),
                converged=[all(np.all(a[i] <= 1e-4) for a in changes.values()) for i in (0, 1)])


def _local_case(c, *, nb=2, nv=1):
    args = _inputs(c)
    probe = fs._atom(*args[:4], *args[5:7])
    dims = [len(f(probe, args[7]).initial) for f in (fb.FieldBallisticProbe._operators, audit.e_axis)]
    if dims[0] <= dims[1]:
        raise RuntimeError("Original k reference unavailable")
    rows = []
    case = dict(isotope=args[0].name, line=c.line, temp_c=c.temp_c, bx_ut=c.od_field_x_ut,
                frequency_mhz=args[7]/species.MHZ, dimensions=dims, nb=nb, nv=nv, rows=rows)
    for nx in GRIDS:
        grid = fb.TrajectoryGrid(nx, nb, nv, 4, 4, 7)
        row, stages = dict(nx=nx), {}
        rows.append(row)
        for mode in AXES:
            row[mode], stages[mode] = _row(args, mode, grid)
        if all(row[m].get("accepted") == nx and len(row[m]["attempts"]) == 1 for m in AXES):
            row["max_stage_errors"] = _stage_errors(*stages.values())
    # Never label mismatched accepted meshes or missing stage histories as
    # equal-grid evidence. Preserve the individual attempts for diagnosis.
    if all(r.get("max_stage_errors") and min(r[m]["values_m2"]) > 0 for r in rows for m in AXES):
        case["comparison"] = _compare_grids(rows)
    return case


def local(run):
    for i, c in enumerate(_conditions()):
        case = _local_case(c)
        io.write_json(run.path(f"row-{i:02}.json"), case)
        check = case.get("comparison", {})
        print(i, case["isotope"], case["line"], c.temp_c, c.od_field_x_ut,
              "parity", check.get("same_grid_parity"), "grid", check.get("converged"),
              "relative", np.max(check.get("relative", [np.nan])), flush=True)


def crossings(hz, transmission, level):
    """All threshold exits, with equality included in the high band."""
    high = transmission >= level
    edges = []
    for i in np.flatnonzero(np.diff(high)):
        start, step = (i, 1) if high[i] else (i+1, -1)
        x, _ = level_crossing(hz, transmission, start, step, level, strict_exit=True)
        edges.append((int(i), -step, float(x)))
    return edges


def _readout_difference(hz, actual, reference):
    report = audit._spectrum_difference(actual, reference)
    a, b = actual["transmission"], reference["transmission"]
    floor = (a <= .001) | (b <= .001)
    report["floor_error"] = float(np.abs(a-b)[floor].max(initial=0.))
    passed = report["floor_error"] <= 1e-6 and report["transmission"]["absolute"] <= 1e-4
    for key in ("optical_depth", "od0"):
        x, y = actual[key], reference[key]
        delta = np.abs(x-y)
        passed &= bool(np.all(delta <= np.where(y <= 10., 1e-3, 1e-4*y)))
    for level in (.5, .001):
        old, new = (crossings(hz, y, level) for y in (b, a))
        same = [p[:2] for p in old] == [p[:2] for p in new]
        shift = max((abs(x[2]-y[2]) for x, y in zip(old, new)), default=0.) if same else None
        report[f"level_{level}"] = dict(reference=old, actual=new, max_shift_hz=shift)
        passed &= same and report[f"T>={level}"] == 0 and shift <= 1e4
    report["within_readout_limits"] = passed
    return report


def _saved(folder, name):
    manifest = io.read_json(folder / "run.json")
    files = {f["path"]: f["sha256"] for f in manifest["outputs"]}
    source = folder / name
    if manifest["status"] != "complete" or provenance.sha256_file(source) != files.get(name):
        raise ValueError(f"Unverified input {source}")
    if name.endswith(".json"):
        return io.read_json(source)
    with np.load(source, allow_pickle=False) as z:
        return dict(z)


def _checked_replay(c, saved, rejected, levels):
    """Replay saved attempts through the actual selector, retries and readout.

    Neither the rejected controls nor the accepted rows enter the live LRU.
    A request for a mesh absent from the source scans invalidates the replay.
    """
    original = saved["k"]
    calls = {m: [] for m in AXES}
    table = np.empty_like(original["cross_sections"])

    def lookup(self, frequencies, intensities, waist, *, grid, accelerated, checkpoint, trial_e=False):
        _, i, _ = fs._current_row.get()
        mode = "E" if trial_e else "k"
        if not accelerated or frequencies != [original["nodes"][i]]:
            raise ValueError("Unexpected replay row")
        np.testing.assert_array_equal(intensities, levels)
        calls[mode].append((i, grid.nx))
        if (i, grid.nx) in rejected[mode]:
            raise ArithmeticError(rejected[mode][i, grid.nx])
        if grid.nx != saved[mode]["nx"][i]:
            raise ValueError("Unverified time mesh")
        return saved[mode]["cross_sections"][:, i, None]

    solve = _field_axis.checked_e_axis(c)

    def observe(*args, **kwargs):
        _, i, _ = fs._current_row.get()
        values, mesh = solve(*args, **kwargs)
        if mesh.nx != original["nx"][i]:
            raise ValueError("The trial changed a k retry")
        table[:, i] = values
        return values, mesh

    with (patch.object(fs, "_rest_row", observe),
          patch.object(fb.FieldBallisticProbe, "_cross_sections", lookup)):
        value = fs.evaluate_field_ballistic_spectrum(c, original["scan"])
    accepted = list(enumerate(original["nx"]))
    if calls["E"] != accepted or calls["k"] != sorted(accepted + list(rejected["k"])):
        raise ValueError("Unexpected sequence of axis attempts")
    current = {key: getattr(value, key) for key in ("transmission", "optical_depth", "od0")}
    diff = _readout_difference(original["offsets_hz"], current, original)
    diff["total_m2"] = audit.difference(table, original["cross_sections"])
    diff["attempts"] = {m: len(seq) for m, seq in calls.items()}
    diff["retained_k_rows"] = np.flatnonzero(np.all(table == original["cross_sections"], axis=0)).tolist()
    return diff


def _finite(folder):
    # Neither replayed values nor E results belong in the k-only disk cache.
    # This covers the original and refined reassemblies as well as the trial.
    with patch.object(fs._field_table, "entry", return_value=None):
        return _compare_saved(folder)


def _compare_saved(folder):
    c = od_model.ODConditions.from_params(audit.scan_case()[1])
    (part, _, _), = fs._rb_components(c)
    nodes, weights = fs._field_panels(part, c.field_ut, c.probe_jones, fs._REFERENCE)
    mesh = fs._path_grid(fs._REFERENCE)
    peak = beam.peak_intensity(c.probe_power_uw * 1e-6, part.waist)
    levels = fs._intensity_nodes(peak, fs._REFERENCE)
    config = io.read_json(folder / "grids/run.json")["config"]
    if ((config["temperature"], config["waist"], config["hwhm"], config["grid"])
            != (part.temperature, part.waist, part.width, vars(mesh))):
        raise ValueError("Mismatched flight inputs")
    np.testing.assert_array_equal(levels, config["powers"])
    saved, report, curves, tables = {}, {}, {}, {}
    for mode in AXES:
        src = folder / mode
        source = _saved(src, "summary.json")
        if source["mode"] != mode or source["conditions"] != c.recorded_conditions():
            raise ValueError("Mismatched conditions")
        events = _saved(src, "attempts.json")
        data = saved[mode] = _saved(src, "spectrum.npz")
        if (data["cross_sections"].shape != (len(levels), len(nodes)) or len(data["scan"]) != 2001
                or [(e["row"], e["nx"]) for e in events if "failure" not in e]
                != list(enumerate(data["nx"]))):
            raise ValueError("Incomplete row or acceptance mask")
        np.testing.assert_array_equal(nodes, data["nodes"])
        np.testing.assert_array_equal(weights, data["weights"])
        for key in ("scan", "offsets_hz", "sigma", "weak"):
            np.testing.assert_array_equal(data[key], saved["k"][key])
        curves[mode] = audit._reassemble(c, data, {})
        tables[mode] = data["cross_sections"]
        for key, y in curves[mode].items():
            if not audit.difference(y, data[key])["identical"]:
                raise ValueError(f"Original {mode} {key} no longer reproduces")
        report[mode] = dict(rejected=[e["row"] for e in events if "failure" in e],
                            fallback=[e["row"] for e in events if e["fallback"]],
                            stage_failures=[e for e in events if "failure" in e],
                            costs_s=source["timings"])
    rejected = {m: {(e["row"], e["nx"]): e["failure"] for e in report[m]["stage_failures"]}
                for m in AXES}
    report["checked_vs_k"] = _checked_replay(c, saved, rejected, levels)
    grids = _saved(folder / "grids", "grids.npz")
    disputed = np.flatnonzero(saved["k"]["nx"] != saved["E"]["nx"])
    np.testing.assert_array_equal(disputed, grids["indices"])
    np.testing.assert_array_equal(saved["k"]["nx"][disputed], mesh.nx)
    np.testing.assert_array_equal(saved["E"]["nx"][disputed], 192)
    np.testing.assert_array_equal(grids["E192"], tables["E"][:, disputed])
    report["disputed"] = disputed.tolist()
    labels = [("E", "k")]
    for nx in (192, 384):
        for mode in AXES:
            label = mode + str(nx)
            rows = grids[label]
            if rows.shape != (len(levels), len(disputed)) or not np.all(rows > 0):
                raise ValueError(f"Incomplete refinement for {label}")
            trials = {i: (y, replace(mesh, nx=nx)) for i, y in zip(disputed, rows.T)}
            curves[label] = audit._reassemble(c, saved[mode], trials)
            tables[label] = tables[mode].copy()
            tables[label][:, disputed] = rows
        labels.append((f"E{nx}", f"k{nx}"))
    for a, b in labels + [("k192", "k"), ("k384", "k192"), ("E384", "E192")]:
        diff = _readout_difference(saved["k"]["offsets_hz"], curves[a], curves[b])
        diff["total_m2"] = audit.difference(tables[a], tables[b])
        report[a + "_vs_" + b] = diff
    return report


def _weak(c):
    # No finite-power rows should be touched, even in a parallel magnetic field.
    axis = od_model.rate_model_axis(c, points=2001)
    with patch.object(fs, "_rest_row", side_effect=AssertionError("Unexpected flight")):
        value = od_model.evaluate_od_display(c, axis)
    np.testing.assert_array_equal(value.optical_depth, value.od0)
    np.testing.assert_array_equal(value.transmission, np.exp(-value.od0))
    if not np.all(np.isfinite(value.od0) & (value.od0 > 0)):
        raise ValueError("Invalid weak OD")
    return dict(conditions=c.recorded_conditions(), points=len(axis),
                range_od=[float(value.od0.min()), float(value.od0.max())],
                crossings={str(level): crossings(value.offsets_hz, value.transmission, level)
                           for level in (.5, .001)})


def readout(folder, run):
    io.write_json(run.path("finite.json"), _finite(folder))
    io.write_json(run.path("weak.json"), [_weak(c) for c in _conditions()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("local", "readout"))
    parser.add_argument("--m3", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.study == "readout" and not args.m3:
        parser.error("readout needs a complete --m3 directory")
    config = dict(tool=provenance.sha256_file(__file__), diagnostic=provenance.sha256_file(audit.__file__),
                  axis=provenance.sha256_file(_field_axis.__file__),
                  powers_uw=POWERS_UW, grids=GRIDS, m3=args.m3)
    with start_run("od_axis/" + args.study, out=args.out, config=config) as run, core.blas_single_thread():
        if args.study == "local":
            local(run)
        else:
            readout(args.m3, run)


if __name__ == "__main__":
    main()
