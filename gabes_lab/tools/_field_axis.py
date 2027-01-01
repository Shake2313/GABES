"""Lab-only comparison of fixed-step quantizations for field-history rows.

With zero field and x-linear light the E basis has no coherence between
different m. Within each hyperfine manifold the k populations are convex
combinations of E populations, with squared rotation elements as weights.
A negative minimum along E need not imply rejection along k. The numerical
bases can also have different conditioning. Only k decides the time mesh.
"""
from dataclasses import replace

import numpy as np

from gabes import beam, field_spectrum as fs, species


def _eligible(atom, frequency, intensities, waist, grid):
    # Inspect the original normalized Jones vector before _orientation()
    # can rotate a different polarization or discard a tiny transverse field.
    if (atom.isotope != species.RB85 or atom.line != "D1" or any(atom.field_ut)
            or atom.jones != (1., 0.) or not 293.15 <= atom.temperature_k <= 473.15
            or not .53e-3 <= waist <= 1e-3):
        return False
    base = fs._path_grid(fs._REFERENCE)
    if grid not in (base, replace(base, nx=2*base.nx)):
        return False
    # The knot batch includes guard intensities above the incident power.
    knots = fs._intensity_nodes(beam.peak_intensity(100e-6, waist), fs._REFERENCE)
    if len(intensities) < 3 or not np.array_equal(intensities, knots[:len(intensities)]):
        return False
    nodes, _ = fs._panels(atom.width, fs._REFERENCE.panel_order, fs._REFERENCE.wing_widths,
                          atom.isotope, atom.line)
    return frequency in nodes


def checked_e_axis(conditions):
    """Return an uncached row solver for one isolated spectrum experiment."""
    solve_k = fs._rest_row.__wrapped__
    # Adjacent incident powers can share all knots. Check the nominal power
    # and mixture before the spectrum is split into single-isotope rows.
    if not 0 < conditions.probe_power_uw <= 100 or len(fs._rb_components(conditions)) != 1:
        return solve_k

    def row(isotope, line, temperature, width, waist, field, jones, frequency, intensities, grid):
        from gabes_lab.tools.od_axis_diagnostic import k_axis_only

        with k_axis_only():
            reference, mesh = solve_k(isotope, line, temperature, width, waist, field, jones,
                                      frequency, intensities, grid)
        atom = fs._atom(isotope, line, temperature, width, field, jones)
        if not _eligible(atom, frequency, intensities, waist, mesh):
            return reference, mesh
        try:
            candidate = atom._cross_sections([frequency], intensities, waist, grid=mesh,
                                             accelerated=True, checkpoint=fs._checkpoint, trial_e=True)
        except (ArithmeticError, np.linalg.LinAlgError):
            return reference, mesh
        if (candidate is None or candidate.shape != reference[:, None].shape
                or not np.all(np.abs(candidate[:, 0]-reference) <= 1e-12*np.abs(reference))):
            return reference, mesh
        return candidate[:, 0], mesh

    return row
