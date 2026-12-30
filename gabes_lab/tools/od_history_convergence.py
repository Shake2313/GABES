"""Independent diagnostics for field-history OD.

Run python -B -m gabes_lab.tools.od_history_convergence weak, grids, panels, joint, baseline, scan or power100.
Weak scans cover complete spectra. Grid tests sample one rest frequency and
panel tests one interval. Local success cannot certify a finite-power scan.
"""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.special import voigt_profile

from gabes import beam, constants, core, field_spectrum as fs, field_weak, species
from gabes.ballistic_spectrum import _REFERENCE, _intensity_nodes, _refine_intensity, _at_peak
from gabes.od_model import ODConditions, evaluate_od_display
from gabes.od_models import FIELD_HISTORY_REFERENCE
from gabes_lab.blocks import io
from gabes_lab.blocks.runner import start_run
from gabes_lab.tools.od_axis_diagnostic import difference


def holdout():
    return ODConditions(species.RB87.label, "D1", 83.25, 18.25, FIELD_HISTORY_REFERENCE,
                        probe_waist_mm=.73, probe_power_uw=7.3)


def weak_integral(part, field, jones, axis, *, order=64, cutoff=10.):
    """Integrate over transverse speed q directly instead of q²/2."""
    centers, amplitudes = field_weak._transitions(part.isotope, part.line, field, jones)
    offsets = axis[:, None] - centers
    vth = constants.thermal_speed(part.temperature, part.isotope.mass)
    x, w = np.polynomial.legendre.leggauss(order)
    values = np.zeros_like(axis)
    for speed, weight in zip((x+1)*cutoff/2, w*cutoff/2):
        sigma = np.hypot(part.sigma, speed*vth/part.waist)
        profile = np.pi * voigt_profile(offsets, sigma, part.width)
        values += (weight*speed*np.exp(-.5*speed**2)) * (profile @ amplitudes)
    return values


def weak():
    axis = np.linspace(-7e9, 7e9, 2001)*2*np.pi
    cases = {}
    for line in ("D1", "D2"):
        for medium in (species.RB85.label, species.RB87.label, "Rb (natural)"):
            for temp, radius in ((20., .025), (103.25, .735), (200., 5.)):
                c = replace(holdout(), species=medium, line=line, temp_c=temp, rb_composition="Custom",
                            rb85_fraction=.375, probe_power_uw=0., probe_waist_mm=radius)
                result = evaluate_od_display(c, axis)
                np.testing.assert_array_equal(result.od0, result.optical_depth)
                comparisons = {}
                for order, cutoff in ((32, 8.), (64, 8.), (64, 10.)):
                    depth = np.zeros_like(axis)
                    for part, _, offset in fs._rb_components(c):
                        cross = weak_integral(part, c.field_ut, c.probe_jones, axis-offset,
                                              order=order, cutoff=cutoff)
                        depth += c.cell_mm*1e-3 * part.density * cross
                    comparisons[f"q{order}_cut{cutoff:g}"] = difference(depth, result.od0)["relative"]
                transparent = evaluate_od_display(replace(c, cell_mm=0., probe_power_uw=1.), axis)
                np.testing.assert_array_equal(transparent.transmission, np.ones_like(axis))
                cases[f"{medium} {line} {temp} C"] = comparisons
    return cases


def _inputs():
    c = holdout()
    (part, _, _), = fs._rb_components(c)
    centers, weights = field_weak._transitions(part.isotope, part.line, c.field_ut, c.probe_jones)
    center = centers[np.argmax(weights)]
    sample = fs._field_panels(part, c.field_ut, c.probe_jones, _REFERENCE)[0]
    frequency = sample[np.argmin(abs(sample-center))]
    atom = fs._atom(part.isotope, part.line, part.temperature, part.width, c.field_ut, c.probe_jones)
    peak = beam.peak_intensity(c.probe_power_uw*1e-6, part.waist)
    return part, atom, center, frequency, peak


def grids():
    part, atom, _, frequency, peak = _inputs()
    powers = np.array([0., .1*peak, peak])
    seed = fs._path_grid(_REFERENCE)
    summary = dict(frequency_mhz=frequency/species.MHZ, powers_w_m2=powers, paths={})
    for name, sizes in dict(nx=(96, 192, 384), nb=(10, 14, 18), nv=(12, 16, 20),
                            xcut=(4., 4.5, 5.), bcut=(4., 4.5, 5.), vcut=(7., 8., 9.)).items():
        previous = None
        series = summary["paths"][name] = []
        for size in sizes:
            grid = replace(seed, nx=384)
            if name == "bcut":
                # Keep the central part of the Gaussian resolved as the
                # interval grows. Ten nodes conflate cutoff and sampling.
                grid = replace(grid, nb=32)
            if name == "vcut":
                grid = replace(grid, nv=24)
            if name == "xcut":
                # Preserve the time step when extending the flight interval.
                grid = replace(grid, nx=int(grid.nx*size/grid.xcut))
            grid = replace(grid, **{name: size})
            record = dict(value=size, nx=grid.nx, nb=grid.nb, nv=grid.nv)
            series.append(record)
            try:
                sigma = atom.cross_sections([frequency], powers, part.waist, grid=grid)[:, 0]
                derivative = atom.weak_cross_sections([frequency], part.waist, grid=grid)[0]
                record.update(sigma=sigma, derivative_relative=abs(sigma[0]/derivative-1.))
                if previous is not None:
                    record["change"] = difference(sigma, previous)
                previous = sigma
            except ArithmeticError as error:
                record["rejected"] = str(error)
                previous = None
        print(name, [r.get("change", {}).get("relative") for r in series], flush=True)
    grid = replace(seed, nx=192, nb=2, nv=2)
    direct = atom.cross_sections([frequency], powers, part.waist, grid=grid, accelerated=False)
    fast = atom.cross_sections([frequency], powers, part.waist, grid=grid)
    summary["sparse_192x2x2"] = difference(fast, direct)
    return summary


def joint():
    """Vary the three integration orders and the intensity spacing together."""
    part, atom, _, frequency, peak = _inputs()
    results = {}
    previous = None
    for level, (nx, nb, nv, scale) in enumerate(((96, 10, 12, 1), (192, 14, 16, 2),
                                                 (384, 18, 20, 4))):
        grid = replace(fs._path_grid(_REFERENCE), nx=nx, nb=nb, nv=nv)
        mesh = replace(_REFERENCE, log_intensity_step=_REFERENCE.log_intensity_step/scale)
        nodes = _intensity_nodes(peak, mesh)
        c = holdout()
        values, accepted = fs._rest_row(part.isotope, part.line, part.temperature, part.width,
                                        part.waist, c.field_ut, c.probe_jones, frequency, tuple(nodes), grid)
        interpolated = _at_peak(peak, *_refine_intensity(nodes, values[:, None]))
        direct = atom.cross_sections([frequency], [peak], part.waist, grid=accepted)[:, 0]
        result = dict(nx=nx, accepted=accepted.nx, nb=nb, nv=nv, rows=len(nodes),
                      direct=direct, interpolated=interpolated,
                      error=difference(interpolated, direct))
        if previous is not None:
            result.update(direct_change=difference(direct, previous["direct"]),
                          interpolated_change=difference(interpolated, previous["interpolated"]))
        results[str(level)] = previous = result
    return results


def panels():
    part, atom, center, frequency, peak = _inputs()
    grid = replace(fs._path_grid(_REFERENCE), nx=192)
    # Integrate only [center, center + HWHM], with actual Maxwell weights.
    out = {}
    previous = None
    for order in (4, 6, 8):
        nodes, weights = np.polynomial.legendre.leggauss(order)
        delta = center + (1.+nodes)*part.width*.5
        sigma = atom.cross_sections(delta, [peak], part.waist, grid=grid)[0]
        linear = atom.weak_cross_sections(delta, part.waist, grid=grid)
        offsets = (center + np.array([-1., 0., 1.])*part.sigma)[:, None]
        density = np.exp(-.5*((offsets-delta)/part.sigma)**2)/(np.sqrt(2*np.pi)*part.sigma)
        contribution = (.5*part.width*density*weights) @ (sigma-linear)
        out[f"panel_{order}"] = dict(cross_section_m2=contribution)
        if previous is not None:
            out[f"panel_{order}"]["change"] = difference(contribution, previous)
        previous = contribution
    # Compare off-node interpolation to the direct peak on a fixed grid.
    exact = atom.cross_sections([frequency], [peak], part.waist, grid=grid)[:, 0]
    for factor in (1, 2, 4):
        finer = replace(_REFERENCE, log_intensity_step=_REFERENCE.log_intensity_step/factor)
        nodes = _intensity_nodes(peak, finer)
        table = atom.cross_sections([frequency], nodes, part.waist, grid=grid)
        fine, refined = _refine_intensity(nodes, table)
        estimate = _at_peak(peak, fine, refined)
        out[f"intensity_{factor}"] = dict(rows=len(nodes), change=difference(estimate, exact))
    return out


def _baseline_case():
    from gabes_lab.tools.od_axis_diagnostic import scan_case
    scheme, params = scan_case()
    c = holdout()
    params.update(species=c.species, line=c.line, temp_c=c.temp_c, cell_mm=c.cell_mm,
                  probe_power_uw=c.probe_power_uw, probe_waist_mm=c.probe_waist_mm)
    return scheme, params


def _panel_row(args):
    with core.blas_single_thread():
        values, mesh = fs._rest_row(*args)
    return values, mesh.nx


def _integrate_scan(c, resolution, scan, workers):
    """Reintegrate every row of the finite holdout. Parallel mode is for accuracy only."""
    from concurrent.futures import ProcessPoolExecutor
    from contextlib import nullcontext
    from unittest.mock import patch

    (part, _, _), = fs._rb_components(c)
    field, jones = c.field_ut, c.probe_jones
    nodes, weights = fs._field_panels(part, field, jones, resolution)
    peak = beam.peak_intensity(c.probe_power_uw*1e-6, part.waist)
    powers = tuple(_intensity_nodes(peak, resolution))
    grid = fs._path_grid(resolution)
    tasks = [(part.isotope, part.line, part.temperature, part.width, part.waist,
              field, jones, x, powers, grid) for x in nodes]
    with (ProcessPoolExecutor(workers) if workers > 1 else nullcontext()) as pool:
        results = []
        for result in (pool.map if pool else map)(_panel_row, tasks):
            results.append(result)
            if len(results) % 8 == 0:
                print(len(results), len(nodes), flush=True)

    def replay(*args):
        _, index, _ = fs._current_row.get()
        if args != tasks[index]:
            raise ValueError("Mismatched rest-frame inputs")
        values, nx = results[index]
        return values, replace(grid, nx=nx)

    with patch.object(fs, "_rest_row", replay):
        value = fs.evaluate_field_ballistic_spectrum(c, scan, _resolution=resolution)
    rows, steps = zip(*results)
    return dict(scan=scan, nodes=nodes, weights=weights, intensities=powers,
                nx=steps, cross_sections=np.array(rows).T, transmission=value.transmission,
                optical_depth=value.optical_depth, od0=value.od0)


def refined_scan(scan, workers=1, *, power_uw=7.3):
    c = replace(holdout(), probe_power_uw=power_uw)
    resolution = replace(_REFERENCE, path_nodes=(96, 14, 12),
                         log_intensity_step=_REFERENCE.log_intensity_step/2)
    return _integrate_scan(c, resolution, scan, workers)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    options = dict(weak=weak, grids=grids, panels=panels, joint=joint)
    parser.add_argument("mode", choices=(*options, "baseline", "scan", "power100"))
    parser.add_argument("--reference", type=Path, help="Verified holdout run for scan comparison")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    case = _baseline_case()
    c = ODConditions.from_params(case[1])
    config = dict(mode=args.mode, holdout=c.recorded_conditions())
    paired = args.mode in {"scan", "power100"}
    if paired:
        if not args.reference or args.workers < 1:
            parser.error("scan needs --reference and a positive worker count")
        from gabes_lab.tools.od_axis_validation import _saved, _readout_difference
        source = _saved(args.reference, "summary.json")
        reference = _saved(args.reference, "spectrum.npz")
        if (source["conditions"] != c.recorded_conditions() or source["mode"] != "k"
                or fs._rb_components(c) != fs._rb_components(holdout())):
            raise ValueError("Expected the 87Rb D1 k-axis holdout")
        power = 100. if args.mode == "power100" else c.probe_power_uw
        config.update(reference=str(args.reference), workers=args.workers, probe_power_uw=power)
    with start_run("od_history_convergence", out=args.out, config=config) as run, core.blas_single_thread():
        if args.mode == "baseline":
            from gabes_lab.tools.od_axis_diagnostic import full_scan
            full_scan("k", run, case=case)
            return
        if paired:
            # Keep the entire original display axis for both powers.
            comparison = reference
            if args.mode == "power100":
                case = replace(holdout(), probe_power_uw=power)
                comparison = _integrate_scan(case, _REFERENCE, reference["scan"], args.workers)
                np.savez(run.path("base.npz"), **comparison)
            data = refined_scan(reference["scan"], args.workers, power_uw=power)
            np.savez(run.path("refined.npz"), **data)
            result = _readout_difference(reference["offsets_hz"], data, comparison)
        else:
            result = options[args.mode]()
        io.write_json(run.path("checks.json"), result,
                      default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item())


if __name__ == "__main__":
    main()
