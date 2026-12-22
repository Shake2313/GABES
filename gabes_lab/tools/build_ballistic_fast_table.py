"""Rebuild ballistic Fast rest-frame absorption tables from trajectories.

Pure 85Rb D1 (default):
    python -m gabes_lab.tools.build_ballistic_fast_table

Rb mixture per-(isotope, line) common6 table:
    python -m gabes_lab.tools.build_ballistic_fast_table --mixture --isotope Rb85 --line D2

No measured spectra, frequency-axis samples or fitted parameters enter this calculation.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from gabes import _rb_mixture_fast_table as mix, ballistic_spectrum as history, beam, species
from gabes._ballistic_reference_table import source_signature
from gabes.od_model import ODConditions
from gabes.schemes.sas import BALLISTIC_FAST
from gabes_lab.blocks.paths import REPO_ROOT


def _solve_temperature(temperature_c):
    conditions = ODConditions(species.RB85.label, 'D1', temperature_c, 12.5, BALLISTIC_FAST,
                              probe_waist_mm=0.53)
    optics = history._optics(conditions)
    peak = beam.peak_intensity(160e-6, optics.waist)
    intensities = history._intensity_nodes(peak, history._REFERENCE)
    rows = [history._rest_excess(optics.temperature, optics.width, optics.waist, float(intensity),
                                 history._REFERENCE) for intensity in intensities]
    rest = np.stack([row[0] for row in rows])
    refinements = np.array([(count, max_steps) for _, count, max_steps in rows], dtype=np.int32)
    nodes, weights = history._panels(optics.width, history._REFERENCE.panel_order, history._REFERENCE.wing_widths)
    return optics.width, nodes, weights, intensities, rest, refinements


def _solve_mixture_row(task):
    isotope_name, line, g_val, tau_r, nodes, phi_grid, natural_hwhm = task
    iso = species.RB85 if isotope_name == 'Rb85' else species.RB87
    width = float(g_val) * float(natural_hwhm)
    waist = mix._W_REF_M * float(tau_r)
    atom = history._atom(mix._T_REF_K, width, iso, line)
    grid = history._path_grid(history._REFERENCE)
    weak = atom.weak_cross_sections(nodes)
    rest_row = np.empty((len(phi_grid), len(nodes)), dtype=np.float32)
    ref_row = np.empty((len(phi_grid), 2), dtype=np.int32)

    for j, phi in enumerate(phi_grid):
        peak = np.array([float(phi) / float(tau_r)])
        local = np.empty(len(nodes), dtype=np.float64)
        refined = 0
        max_steps = grid.nx

        def solve(first, last, mesh):
            nonlocal refined, max_steps
            try:
                values = atom.cross_sections(nodes[first:last], peak, waist,
                                             grid=mesh, accelerated=True)[0]
            except ArithmeticError as error:
                if not str(error).startswith("Unresolved ballistic populations"):
                    raise
                if last - first > 1:
                    middle = (first + last) // 2
                    solve(first, middle, mesh)
                    solve(middle, last, mesh)
                    return
                if mesh.nx >= 16 * grid.nx:
                    raise
                solve(first, last, replace(mesh, nx=mesh.nx * 2))
                return
            local[first:last] = values - mesh.weak_factor() * weak[first:last]
            if mesh.nx > grid.nx:
                refined += last - first
                max_steps = max(max_steps, mesh.nx)

        for first in range(0, len(nodes), 16):
            solve(first, min(first + 16, len(nodes)), grid)
        rest_row[j] = local.astype(np.float32)
        ref_row[j] = (refined, max_steps)
    return rest_row, ref_row


def build_mixture_table(isotope_name, line, output, *, workers=1):
    iso = species.RB85 if isotope_name == 'Rb85' else species.RB87
    manifold = species.build_manifold(iso, line)
    natural_hwhm = float(0.5 * manifold.gamma)
    g_knots = np.asarray(mix._G_KNOTS, dtype=np.float64)
    tau_knots = np.asarray(mix._TAU_RATIO_KNOTS, dtype=np.float64)
    phi_grid = mix._mixture_phi_grid().astype(np.float64)
    nodes, weights = history._panels(natural_hwhm, mix._COMMON_PANEL_ORDER,
                                     mix._COMMON_WING_WIDTHS, iso, line)
    tasks = [
        (isotope_name, line, float(g), float(tau_r), nodes, phi_grid, natural_hwhm)
        for g in g_knots
        for tau_r in tau_knots
    ]
    if workers == 1:
        rows = list(map(_solve_mixture_row, tasks))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_solve_mixture_row, tasks))
    n_g, n_t = len(g_knots), len(tau_knots)
    rest = np.stack([r[0] for r in rows]).reshape(n_g, n_t, len(phi_grid), len(nodes))
    refinements = np.stack([r[1] for r in rows]).reshape(n_g, n_t, len(phi_grid), 2)
    sig = mix.source_signature(isotope_name, line)
    output = Path(output)
    with NamedTemporaryFile(dir=output.parent, suffix='.npz', delete=False) as handle:
        temp = Path(handle.name)
    try:
        np.savez_compressed(
            temp,
            isotope=isotope_name,
            line=line,
            natural_hwhm_rad_s=np.float64(natural_hwhm),
            g_knots=g_knots,
            tau_ratio_knots=tau_knots,
            fluence_intensities=phi_grid,
            nodes=nodes,
            weights=weights,
            rest_excess=rest,
            refinements=refinements,
            source_signature=sig,
        )
        digest = sha256(temp.read_bytes()).hexdigest()
        size = temp.stat().st_size
        temp.replace(output)
        print(f'{digest}  {size}  {output.name}  sig={sig}')
        return digest, size, sig
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mixture', action='store_true',
                        help='Build a per-(isotope, line) Rb mixture common6 Fast table.')
    parser.add_argument('--isotope', choices=('Rb85', 'Rb87'), default='Rb85')
    parser.add_argument('--line', choices=('D1', 'D2'), default='D2')
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    if args.mixture:
        default_name = f'rb_mixture_fast_{args.isotope.lower()}_{args.line.lower()}_v2.npz'
        output = args.output or (REPO_ROOT / 'gabes/data' / default_name)
        build_mixture_table(args.isotope, args.line, output, workers=args.workers)
        return
    output = args.output or (REPO_ROOT / 'gabes/data/rb85_d1_ballistic_fast_v2.npz')
    temperatures = np.arange(95., 107.01, 0.5)
    if args.workers == 1:
        rows = list(map(_solve_temperature, temperatures))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(_solve_temperature, temperatures))
    widths, nodes, weights, intensities, rest, refinements = map(np.stack, zip(*rows))
    if not np.all(intensities == intensities[0]):
        raise ValueError('Shared physical incident-intensity knots required.')
    with NamedTemporaryFile(dir=output.parent, suffix='.npz', delete=False) as handle:
        temp = Path(handle.name)
    try:
        np.savez_compressed(temp, temperatures=temperatures, widths=widths, nodes=nodes,
                            weights=weights, intensities=intensities[0], rest_excess=rest,
                            refinements=refinements, source_signature=source_signature())
        digest = sha256(temp.read_bytes()).hexdigest()
        temp.replace(output)
        print(f'{digest}  {output.name}')
    finally:
        temp.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
