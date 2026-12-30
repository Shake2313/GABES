"""Lab-only joint refinement of intensity and impact in Gaussian OD histories.

Only prescribed Gaussian propagation, complete straight chords, no aperture
or radial readout. See docs/od_adaptive_grid.md for the withheld tests.
"""
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from gabes import beam, core, field_spectrum as fs
from gabes.ballistic_pumping import _quadrature
from gabes.ballistic_spectrum import _REFERENCE, _deplete
from gabes_lab.blocks import io
from gabes_lab.blocks.runner import start_run
from gabes_lab.tools.od_history_convergence import holdout

_SCALE = 0.1  # W/m². A numerical coordinate, not a saturation intensity.
_POWERS = (7.3, 31.7, 100.)


def central_inputs(nx=192, nv=12, intervals=128):
    """Fix the whole incident-power interval before any fit or readout."""
    c = replace(holdout(), probe_power_uw=max(_POWERS))
    (part, _, _), = fs._rb_components(c)
    nodes, weights = fs._field_panels(part, c.field_ut, c.probe_jones, _REFERENCE)
    grid = replace(fs._path_grid(_REFERENCE), nx=nx, nv=nv)
    peak = beam.peak_intensity(c.probe_power_uw*1e-6, part.waist)
    z = np.linspace(0., np.log1p(peak/_SCALE), intervals+1)
    powers = _SCALE*np.expm1(z)
    powers[-1] = peak
    return c, part, nodes, weights, grid, powers


def _single_ray(grid):
    # A one-node Gauss integral on [0, 1] has b/w=1/2, weight 1.
    # Compensate both the envelope in the drive and the intensity
    # normalization in the measured work. Keep the product solver intact.
    ray = replace(grid, nb=1, bcut=1.)
    b, weight = _quadrature(ray.nb, ray.bcut)
    return ray, float(np.exp(-2*b[0]**2)), float(weight[0])


def _central_row(task):
    c, part, freq, grid, intensities = task
    ray, scale, weight = _single_ray(grid)
    args = (part.isotope, part.line, part.temperature, part.width, part.waist,
            c.field_ut, c.probe_jones, freq, tuple(intensities/scale), ray)
    with core.blas_single_thread():
        values, accepted = fs._rest_row(*args)
    return values/(scale*weight), accepted.nx


def _live_task(task):
    return live_row(*task)


def capture(nx, nv, intervals, workers, *, live=False):
    """Sample k histories on demand or on the independent dense control grid."""
    from concurrent.futures import ProcessPoolExecutor
    from contextlib import nullcontext

    c, part, nodes, weights, grid, powers = central_inputs(nx, nv, intervals)
    tasks = [(c, part, f, grid, powers) for f in nodes]
    function = _live_task if live else _central_row
    with (ProcessPoolExecutor(workers) if workers > 1 else nullcontext()) as pool:
        results = []
        for result in (pool.map if pool else map)(function, tasks):
            results.append(result)
            if len(results) % 16 == 0:
                print(len(results), len(nodes), flush=True)
    if live:
        sampled = np.zeros((len(powers), len(nodes)), dtype=bool)
        for i, row in enumerate(results):
            sampled[list(row.sampled), i] = True
        return dict(nodes=nodes, weights=weights, powers=powers,
                    nx=np.array([r.nx for r in results]),
                    center=np.array([r.values for r in results]).T, sampled=sampled,
                    batches=np.array([len(r.batches) for r in results]),
                    requested=np.array([sum(count for count, _ in r.batches) for r in results]),
                    unresolved=np.array([len(r.unresolved) for r in results]))
    center, steps = zip(*results)
    return dict(nodes=nodes, weights=weights, nx=np.array(steps), powers=powers,
                center=np.asarray(center).T)


def _key(c, part, nodes, weights, grid, powers):
    from gabes._field_table import _identity

    ray, _, _ = _single_ray(grid)
    fingerprint = _identity(part, c.field_ut, c.probe_jones, ray, nodes, weights, powers)
    return "gaussian-chord-v1/" + fingerprint.hex()


def _capture_run(out, nx, nv, intervals, workers, *, live=False):
    inputs = central_inputs(nx, nv, intervals)
    config = dict(conditions=inputs[0].recorded_conditions(), identity=_key(*inputs),
                  nx=nx, nv=nv, intervals=intervals, scale=_SCALE, workers=workers)
    pipeline = "od_adaptive_live" if live else "od_adaptive_control"
    with start_run(pipeline, out=out, config=config) as run:
        arrays = capture(nx, nv, intervals, workers, live=live)
        np.savez(run.path("center.npz"), **arrays)
        if live and arrays["unresolved"].any():
            raise ArithmeticError("Unresolved intensity intervals on the requested mesh")


@dataclass(frozen=True)
class Row:
    values: np.ndarray
    nx: int
    sampled: tuple
    unresolved: tuple
    batches: tuple


def adapt(powers, sample, nx, *, tolerance=1.e-5):
    """Refine a single chord from batched, actual midpoint measurements.

    sample(indices, nx) returns values and the accepted time order. A new
    time grid invalidates the whole row, including previously quiet regions.
    An exhausted interval is reported even though its last midpoint is kept.
    """
    powers = np.asarray(powers, dtype=float)
    n = powers.size-1
    if (powers.ndim != 1 or n < 16 or n & (n-1) or powers[0] != 0
            or not np.isfinite(powers).all() or not np.all(np.diff(powers) > 0)
            or not 0 < tolerance < 1 or nx < 1):
        raise ValueError("Expected positive tolerance and nested finite zero-based powers")
    z = np.log1p(powers/_SCALE)
    history = []
    cap = 16*nx
    while True:
        cache = np.full(n+1, np.nan)
        ends = np.arange(0, n+1, n//8)
        left, right = ends[:-1], ends[1:]
        mid = (left+right)//2
        batch = np.sort(np.r_[ends, mid])
        exhausted = []
        while True:
            data, actual = sample(batch, nx)
            data = np.asarray(data, dtype=float)
            history.append((len(batch), actual))
            if actual not in [nx*2**k for k in range(5)] or actual > cap:
                raise ArithmeticError("Unexpected time mesh or exhausted retry budget")
            if actual != nx:
                nx = actual
                break
            if data.shape != batch.shape or not np.all(np.isfinite(data) & (data > 0)):
                raise ArithmeticError("Invalid central response")
            cache[batch] = data
            support = np.isfinite(cache)
            support[mid] = False
            predicted = CubicSpline(z[support], cache[support])(z[mid])
            failed = np.abs(cache[mid]-predicted) > tolerance*cache[mid]
            last = failed & (right-left == 2)
            exhausted.extend(zip(left[last], right[last]))
            split = failed & (right-left >= 4)
            if not split.any():
                mask = np.isfinite(cache)
                interpolated = CubicSpline(z[mask], cache[mask])(z)
                interpolated[mask] = cache[mask]
                if not np.all(np.isfinite(interpolated) & (interpolated > 0)):
                    raise ArithmeticError("Invalid interpolated central response")
                return Row(interpolated, nx, tuple(np.flatnonzero(mask)), tuple(exhausted),
                           tuple(history))
            left, right = (np.r_[left[split], mid[split]], np.r_[mid[split], right[split]])
            mid = (left+right)//2
            batch = np.sort(mid)


def live_row(c, part, frequency, grid, powers, *, tolerance=1.e-5):
    def sample(indices, nx):
        return _central_row((c, part, frequency, replace(grid, nx=nx), powers[indices]))
    return adapt(powers, sample, grid.nx, tolerance=tolerance)


def discrete_weak(c, part, nodes, grid, steps):
    """Subtract on the accepted mesh, before any Maxwell averaging."""
    result = np.empty(len(nodes))
    for nx in np.unique(steps):
        which = steps == nx
        ray, scale, weight = _single_ray(replace(grid, nx=int(nx)))
        values = fs.weak_cross_sections(part.isotope, part.line, part.width, c.field_ut,
                                        c.probe_jones, nodes[which], grid=ray,
                                        temperature_k=part.temperature, waist_m=part.waist)
        result[which] = values/(weight*scale)
    return result


def chord_operator(powers, targets, nb, bcut):
    """Map central samples into whole-beam cross sections without extrapolation.

    The matrix is a quadrature of the cubic cardinal functions. Their linearity
    allows the expensive Maxwell average to precede this operation.
    """
    targets = np.asarray(targets)
    powers = np.asarray(powers)
    if (powers.ndim != 1 or powers.size < 2 or powers[0] != 0
            or not np.isfinite(powers).all() or not np.all(np.diff(powers) > 0)
            or not np.isfinite(bcut) or targets.ndim != 1 or not len(targets) or not np.isfinite(targets).all()
            or targets.min() < 0 or targets.max() > powers[-1] or nb < 1 or bcut <= 0):
        raise ValueError("Requested intensity or integration domain out of range")
    b, weight = _quadrature(nb, bcut)
    factor = np.exp(-2*b*b)
    z = np.log1p(powers/_SCALE)
    spline = CubicSpline(z, np.eye(len(z)), extrapolate=False)
    # Limit the temporary cardinal basis to 32 targets at a time.
    result = np.empty((len(targets), len(z)))
    for start in range(0, len(targets), 32):
        sl = slice(start, start+32)
        arguments = np.log1p(targets[sl, None]*factor/_SCALE)
        result[sl] = np.einsum("j,ijk->ik", weight*factor, spline(arguments))
    if not np.isfinite(result).all():
        raise ArithmeticError("Nonfinite chord integral")
    return result


def _response(c, part, scan, nodes, weights, center_excess):
    weak = fs.weak_cross_sections(part.isotope, part.line, part.width, c.field_ut, c.probe_jones,
                                  scan, temperature_k=part.temperature, waist_m=part.waist,
                                  thermal=True)
    excess = fs._maxwell_excess(scan, np.zeros_like(weak), nodes, weights, center_excess,
                                part.sigma, scale_weights_first=True)
    return weak, excess


def propagate(part, powers, response, power_uw, column, *, nb=64, bcut=4., axial=512):
    """Reuse the original weak tail and exact piecewise column integral."""
    weak, excess = response
    peak = beam.peak_intensity(power_uw*1.e-6, part.waist)
    if (not 0 <= peak <= powers[-1] or not np.isfinite(column) or column < 0
            or axial < 2 or not np.all(np.isfinite(weak) & (weak > 0))):
        raise ValueError("Invalid absorber, power, response or axial grid")
    od0 = weak*column
    if peak == 0. or column == 0.:
        depth = od0.copy()
    else:
        # Last sample is an actual launch intensity. No extrapolated guard.
        axis = np.geomspace(min(1.e-5, peak/2), peak, axial+1)
        table = weak + chord_operator(powers, axis, nb, bcut) @ excess
        if not np.all(np.isfinite(table) & (table > 0)):
            raise ArithmeticError("Nonpositive thermal absorption")
        depth = _deplete(weak, axis, table, peak, column)
    if not np.all(np.isfinite(depth) & (depth >= 0)):
        raise ArithmeticError("Invalid axial integration")
    return dict(transmission=np.exp(-depth), optical_depth=depth, od0=od0)


def _load(directory, *, live=False):
    from gabes_lab.tools.od_axis_validation import _saved
    metadata = io.read_json(directory / "run.json")
    if metadata["pipeline"] != ("od_adaptive_live" if live else "od_adaptive_control"):
        raise ValueError("Expected a completed central-response control")
    cfg = metadata["config"]
    c, part, nodes, weights, grid, powers = central_inputs(cfg["nx"], cfg["nv"], cfg["intervals"])
    data = _saved(directory, "center.npz")
    if (cfg.get("identity") != _key(c, part, nodes, weights, grid, powers)
            or cfg["conditions"] != c.recorded_conditions() or cfg["scale"] != _SCALE
            or not np.array_equal(nodes, data["nodes"]) or not np.array_equal(weights, data["weights"])
            or not np.array_equal(powers, data["powers"])):
        raise ValueError("Different grid or physical inputs")
    center, steps = data["center"], data["nx"]
    if (center.shape != (len(powers), len(nodes)) or not np.all(np.isfinite(center) & (center > 0))
            or steps.shape != nodes.shape or not np.issubdtype(steps.dtype, np.integer)
            or not np.isin(steps, grid.nx*2**np.arange(5)).all()):
        raise ValueError("Invalid central cross sections or accepted steps")
    if live:
        mask = data["sampled"]
        if (mask.shape != center.shape or mask.dtype != bool or not mask[[0, -1]].all()
                or not np.all(mask.sum(axis=0) >= 17) or data["unresolved"].any()):
            raise ValueError("Invalid or unresolved adaptive samples")
    return (c, part, nodes, weights, grid, powers, center, steps), data


def _replay(powers, center, steps, tolerance):
    # The sampler has access only to named queries. The withheld values
    # are inspected after the row is complete, never to choose a split.
    values = np.empty_like(center)
    counts, unresolved = [], []
    for i, nx in enumerate(steps):
        def sample(indices, requested_nx):
            return center[indices, i], requested_nx

        row = adapt(powers, sample, nx, tolerance=tolerance)
        counts.append(len(row.sampled))
        values[:, i] = row.values
        if row.unresolved:
            unresolved.append(i)
    error = np.abs(values/center-1.)
    summary = dict(samples=int(sum(counts)), available=int(center.size),
                   counts=np.bincount(counts).nonzero()[0].tolist(),
                   sample_quantiles=np.percentile(counts, (0, 25, 50, 75, 100)).tolist(),
                   unresolved=unresolved, max_relative=float(error.max()),
                   missed=int(np.sum(error > 1.e-4)))
    return values, summary


def _refine(levels, solve, compare):
    """Keep all differences, including failures, and stop after two passes."""
    history = {}
    previous = None
    streak = 0
    for order in levels:
        current = solve(order)
        if previous is not None:
            difference = compare(current, previous)
            history[f"{last}_to_{order}"] = difference
            streak = streak + 1 if difference["within_readout_limits"] else 0
            if streak == 2:
                return order, current, history, True
        last, previous = order, current
    if previous is None:
        raise ValueError("Need at least one trial order")
    return last, previous, history, False


def _screen(hz, part, powers, grid, p, column, dense, adaptive):
    from gabes_lab.tools.od_axis_validation import _readout_difference

    def difference(actual, original):
        return _readout_difference(hz, actual, original)

    def curve(response, nb, axial):
        return propagate(part, powers, response, p, column, nb=nb, bcut=grid.bcut, axial=axial)

    # Hold the other order fixed within each comparison. Audit impact
    # quadrature once more at the selected axial resolution.
    nb, _, b, ok_b = _refine((32, 64, 128, 256), lambda n: curve(adaptive, n, 512), difference)
    axial, candidate, z, ok_z = _refine(
        (256, 512, 1024, 2048), lambda n: curve(adaptive, nb, n), difference)
    held = curve(dense, nb, axial)
    checks = {**{f"b{k}": v for k, v in b.items()}, **{f"z{k}": v for k, v in z.items()},
              "final_b": difference(candidate, curve(adaptive, nb//2, axial)),
              "adaptive": difference(candidate, held)}
    passed = (ok_b and ok_z and checks["final_b"]["within_readout_limits"]
              and checks["adaptive"]["within_readout_limits"])
    return dict(nb=nb, axial=axial, passed=bool(passed)), checks, candidate, held


def _checked_weak(c, part, nodes, grid, center, steps):
    weak = discrete_weak(c, part, nodes, grid, steps)
    weak_err = float(np.max(np.abs(center[0]/weak-1.)))
    if not weak_err <= 1.e-9:
        raise ArithmeticError("Weak central derivative mismatch")
    return weak, weak_err


def _observables(scan, inputs, targets):
    c, part, nodes, weights, grid, powers, center, steps = inputs
    weak, weak_err = _checked_weak(c, part, nodes, grid, center, steps)
    response = _response(c, part, scan, nodes, weights, center-weak)
    matrix = chord_operator(powers, targets, 128, grid.bcut)
    thermal = response[0] + matrix @ response[1]
    rest = fs.weak_cross_sections(part.isotope, part.line, part.width, c.field_ut,
                                  c.probe_jones, nodes, temperature_k=part.temperature,
                                  waist_m=part.waist) + matrix @ (center-weak)
    for table in (rest, thermal):
        if not np.all(np.isfinite(table) & (table > 0)):
            raise ArithmeticError("Invalid whole-beam cross section")
    column = c.cell_mm*1.e-3*c.line_strength*part.density
    curves = {p: propagate(part, powers, response, p, column, nb=128, bcut=grid.bcut, axial=2048)
              for p in _POWERS}
    return rest, thermal, curves, weak_err


def _compare(scan, trial, control):
    """Compare the physical cross sections and readouts at fixed outer orders."""
    from gabes.od_model import display_reference_offset_hz
    from gabes_lab.tools.od_axis_validation import _readout_difference

    hz = scan/(2*np.pi) + display_reference_offset_hz(control[0])
    targets = central_inputs()[-1]
    a, b, curves, w = _observables(scan, trial, targets)
    x, y, references, v = _observables(scan, control, targets)
    rest = float(np.max(np.abs(a/x-1.)))
    thermal = float(np.max(np.abs(b/y-1.)))
    checks = {str(p): _readout_difference(hz, curves[p], references[p]) for p in _POWERS}
    passed = (max(rest, thermal) <= 1.e-4
              and all(item["within_readout_limits"] for item in checks.values()))
    return dict(rest_max=rest, thermal_max=thermal, weak_relative=[w, v],
                time_orders=[np.unique(t[-1], return_counts=True) for t in (trial, control)],
                curves=checks, within_pair_limits=bool(passed))


def _live_check(data, reference):
    """Reject unequal accepted meshes and disagreements on common direct knots."""
    _, _, _, _, _, powers, center, steps = reference
    count = min(len(data["powers"]), len(powers))
    candidate = slice(None, None, (len(data["powers"])-1)//(count-1))
    control = slice(None, None, (len(powers)-1)//(count-1))
    if (not np.array_equal(data["powers"][candidate], powers[control])
            or not np.array_equal(data["nx"], steps)):
        raise ArithmeticError("Compare direct samples on matching accepted grids")
    common = data["sampled"][candidate]
    delta = np.abs(data["center"][candidate]/center[control]-1.)
    direct = float(delta[common].max())
    if direct > 1.e-12:
        raise ArithmeticError("Inconsistent direct samples on identical grids")
    return dict(samples=int(data["sampled"].sum()), direct_count=int(common.sum()),
                direct_relative=direct, missed=int(np.sum(delta > 1.e-4)),
                max_relative=float(delta.max()), batches=int(data["batches"].sum()),
                requested=int(data["requested"].sum()))


def _arrays_for(scan, source, tolerance, run):
    from gabes.od_model import display_reference_offset_hz

    (c, part, nodes, weights, grid, powers, center, steps), _ = _load(source)
    hz = scan/(2*np.pi) + display_reference_offset_hz(c)
    weak, weak_err = _checked_weak(c, part, nodes, grid, center, steps)
    chosen, report = _replay(powers, center, steps, tolerance)
    report.update(weak_relative=weak_err, time_orders=np.unique(steps, return_counts=True),
                  tolerance=tolerance, screens={}, selected={})
    column = c.cell_mm*1.e-3*c.line_strength*part.density
    dense = _response(c, part, scan, nodes, weights, center-weak)
    adaptive = _response(c, part, scan, nodes, weights, chosen-weak)
    output = dict(scan=scan, offsets_hz=hz)
    passed = not report["unresolved"] and not report["missed"]
    for p in _POWERS:
        selected, checks, prediction, held = _screen(
            hz, part, powers, grid, p, column, dense, adaptive)
        report["screens"][str(p)] = checks
        report["selected"][str(p)] = selected
        passed &= selected["passed"]
        for key, data in (("adaptive", prediction), ("dense", held)):
            for name, arr in data.items():
                output[f"{p}_{key}_{name}"] = arr
    report["within_replay_limits"] = bool(passed)
    np.savez(run.path("curves.npz"), **output)
    return report


def _axis():
    from gabes_lab.tools.od_history_convergence import _baseline_case

    # The zero-power solve fixes the same axis without a finite-flight table.
    scheme, params = _baseline_case()
    return scheme.compute(dict(params, probe_power_uw=0.))["scan"]


def _encode(value):
    return value.tolist() if isinstance(value, np.ndarray) else value.item()


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    control = commands.add_parser("capture")
    control.add_argument("--live", action="store_true", help="Sample only requested rays")
    control.add_argument("--nx", type=int, default=192)
    control.add_argument("--nv", type=int, default=12)
    control.add_argument("--intervals", type=int, default=128)
    control.add_argument("--workers", type=int, default=1)
    replay = commands.add_parser("replay")
    replay.add_argument("--source", type=Path, required=True)
    replay.add_argument("--tolerance", type=float, default=1.e-5)
    compare = commands.add_parser("compare")
    compare.add_argument("--source", type=Path, required=True)
    compare.add_argument("--live", action="store_true", help="Use a live capture as the trial")
    compare.add_argument("--reference", type=Path, required=True)
    for command in (control, replay, compare):
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if (args.out / "run.json").exists():
        parser.error("Use a new output directory for each comparison or capture")
    if args.action == "capture":
        if (args.nx < 1 or args.nv < 1 or args.workers < 1 or args.intervals < 16
                or args.intervals & (args.intervals-1)):
            parser.error("Need a positive worker count and 2**n intervals, n >= 4")
        _capture_run(args.out, args.nx, args.nv, args.intervals, args.workers, live=args.live)
    elif args.action == "compare":
        config = dict(source=str(args.source), live=args.live, reference=str(args.reference))
        with start_run("od_adaptive_comparison", out=args.out, config=config) as run:
            trial, data = _load(args.source, live=args.live)
            reference, _ = _load(args.reference)
            with core.blas_single_thread():
                report = _compare(_axis(), trial, reference)
            if args.live and trial[4] == reference[4]:
                report["live"] = _live_check(data, reference)
                report["within_pair_limits"] &= not report["live"]["missed"]
            io.write_json(run.path("checks.json"), report, default=_encode)
            print("Within pair limits:", report["within_pair_limits"])
    else:
        config = dict(source=str(args.source), tolerance=args.tolerance)
        with start_run("od_adaptive_replay", out=args.out, config=config) as run, core.blas_single_thread():
            report = _arrays_for(_axis(), args.source, args.tolerance, run)
            io.write_json(run.path("checks.json"), report, default=_encode)
            print("Within replay limits:", report["within_replay_limits"])


if __name__ == "__main__":
    main()
