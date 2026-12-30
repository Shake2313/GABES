"""Opt-in comparison of fixed-step quantizations for field-history rows.

With zero field and x-linear light the E basis has no coherence between
different m. Within each hyperfine manifold the k populations are convex
combinations of E populations, with squared rotation elements as weights.
A negative minimum along E need not imply rejection along k. The numerical
bases can also have different conditioning. Only k decides the time mesh.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace

import numpy as np

from . import beam, species
from .ballistic_spectrum import _REFERENCE, _intensity_nodes, _panels, _path_grid


_policy = ContextVar("field_axis_policy", default="k")


def axis_policy():
    """The caller includes the selected policy in its row cache key."""
    return _policy.get()


@contextmanager
def checked_e_axis():
    """Compare both axes on eligible rows. The normal solver only uses k."""
    token = _policy.set("checked-E")
    try:
        yield
    finally:
        _policy.reset(token)


def _eligible(atom, frequency, intensities, waist, grid):
    # Inspect the original normalized Jones vector before _orientation()
    # can rotate a different polarization or discard a tiny transverse field.
    if (atom.isotope != species.RB85 or atom.line != "D1" or any(atom.field_ut)
            or atom.jones != (1., 0.) or not 293.15 <= atom.temperature_k <= 473.15
            or not .53e-3 <= waist <= 1e-3):
        return False
    base = _path_grid(_REFERENCE)
    if grid not in (base, replace(base, nx=2*base.nx)):
        return False
    # The spectrum selects the incident power. Its knot batch also includes
    # guard intensities above that power, and must be a reference-grid prefix.
    knots = _intensity_nodes(beam.peak_intensity(100e-6, waist), _REFERENCE)
    if len(intensities) < 3 or not np.array_equal(intensities, knots[:len(intensities)]):
        return False
    nodes, _ = _panels(atom.width, _REFERENCE.panel_order, _REFERENCE.wing_widths,
                       atom.isotope, atom.line)
    return frequency in nodes


def cross_sections(atom, frequency, intensities, waist, *, grid, checkpoint, policy="k"):
    """Run the original attempt first. Only its failures may refine the mesh."""
    reference = atom.cross_sections([frequency], intensities, waist, grid=grid, checkpoint=checkpoint)
    if policy != "checked-E" or not _eligible(atom, frequency, intensities, waist, grid):
        return reference
    try:
        candidate = atom._cross_sections([frequency], intensities, waist, grid=grid,
                                         accelerated=True, checkpoint=checkpoint, trial_e=True)
    except (ArithmeticError, np.linalg.LinAlgError):
        return reference
    if (candidate is None or candidate.shape != reference.shape
            or not np.all(np.abs(candidate-reference) <= 1e-12*np.abs(reference))):
        return reference
    return candidate
