"""Local quantization checks, threshold semantics and excluded paths."""
from concurrent.futures import CancelledError
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from gabes import beam, core, field_ballistic as fb, field_history, field_spectrum as fs, od_model, species
from gabes_lab.tools import _field_axis as axis, od_axis_diagnostic as audit, od_axis_validation as trial


def test_crossing_plateau_and_missed_classification():
    hz = 1e6 * np.arange(5)
    y = np.array([.2, .5, .5, .4, .6])
    assert trial.crossings(hz, y, .5) == [(0, 1, 1e6), (2, -1, 2e6), (3, 1, 3.5e6)]
    assert not trial.crossings(hz, y, .001)
    original = dict(transmission=y, optical_depth=-np.log(y), od0=-np.log(y))
    candidate = dict(original, transmission=y.copy())
    candidate["transmission"][1] -= 1e-14
    diff = trial._readout_difference(hz, candidate, original)
    assert diff["T>=0.5"] == 1 and not diff["within_readout_limits"]


def test_same_grid_error_and_refinement_are_distinct():
    def row(a, b):
        return {"k": {"values_m2": [a, 1.]}, "E": {"values_m2": [a, b]}}

    study = trial._compare_grids([row(2., 1.), row(2.0001, 1.), row(2.00012, 1.+3e-12)])
    assert all(study["converged"]) and not study["same_grid_parity"]
    assert not study["decreasing_outside_roundoff"] and not study["smaller_than_refinement"]


def test_parallel_light_stages_and_photon_accounting():
    c = next(c for c in trial._conditions() if c.species == species.RB87.label and c.od_field_x_ut == -5.)
    args = trial._inputs(c)
    grid = fb.TrajectoryGrid(96, 2, 1, 4, 4, 7)
    with core.blas_single_thread():
        k, ks = trial._row(args, "k", grid)
        e, es = trial._row(args, "E", grid)
        probe = fs._atom(*args[:4], *args[5:7])
        emitted = audit._photon_sum(probe, args[7], args[8][2], args[4], grid)
    assert k["accepted"] == e["accepted"] == 96
    assert len(ks) == len(es) == 2 * grid.nx
    for result in (k, e):
        assert result["values_m2"][2] == pytest.approx(emitted, rel=1e-9, abs=0.)
        assert min(v for v, _ in result["rcond_info"]) >= 1e-9
    errors = trial._stage_errors(ks, es)
    assert max(errors["population"] + errors["trace"]) < 1e-10


@pytest.mark.parametrize("field,jones", [
    ((0., 5., 0.), (0., 1.)), ((3., 4., 0.), (.6, .8)),
    ((0., 0., 0.), (-1., 0.)), ((5., 0., 0.), (1j, 0.)),
    ((0., 0., 0.), (1., 1j)), ((0., 0., 0.), (1., 1e-16j)),
    ((5., 1e-16, 0.), (1., 0.)), ((5., 0., 1e-16), (1., 0.)),
    ((0., 0., 5.), (1., 0.)), ((5., 0., 1.), (1., 0.)),
])
def test_excluded_input_retains_original_operator(field, jones):
    original = _production_row(od_model.ODConditions.from_params(audit.scan_case()[1]))
    probe = fb.FieldBallisticProbe(*original[:4], field_ut=field, jones=jones)
    with patch.object(field_history, "operators", wraps=field_history.operators) as op:
        probe._operators(0.)
    assert op.call_args.kwargs.get("quantization", "k") == "k"
    assert not axis._eligible(probe, original[7], original[8], original[4], original[-1])
    args = trial._inputs(next(trial._conditions()))
    with pytest.raises(ValueError, match="x-polarized"):
        trial._row((*args[:5], field, jones, *args[7:]), "E", fb.TrajectoryGrid())


def test_variable_steps_and_direct_solver_retain_k():
    probe = fb.FieldBallisticProbe("Rb87", "D1", 320.)
    grid = fb.TrajectoryGrid(32, 1, 1, 3., 2., 3.)
    with patch.object(field_history, "operators", wraps=field_history.operators) as op:
        probe.cross_sections([0.], [.1], .001, grid=grid, accelerated=False)
        probe.radial_rates([0.], [0., 1., 2.], [.1, .05, .01], [0., 1.1, 2.], .001, grid=grid)
    assert op.call_count == 2
    assert all(call.kwargs.get("quantization", "k") == "k" for call in op.call_args_list)


def test_weak_and_empty_cell_do_not_solve_flights():
    c = next(trial._conditions())
    assert trial._weak(c)["points"] == 2001
    with patch.object(fs, "_rest_row", side_effect=AssertionError("Unexpected flight")):
        y = fs.evaluate_field_ballistic_spectrum(replace(c, cell_mm=0., probe_power_uw=100.), [0.])
    np.testing.assert_array_equal(y.transmission, [1.])
    np.testing.assert_array_equal(y.optical_depth, [0.])
    np.testing.assert_array_equal(y.od0, [0.])


def _production_row(c):
    (part, _, _), = fs._rb_components(c)
    intensities = fs._intensity_nodes(beam.peak_intensity(c.probe_power_uw * 1e-6, part.waist), fs._REFERENCE)
    nodes, _ = fs._field_panels(part, c.field_ut, c.probe_jones, fs._REFERENCE)
    return (part.isotope, part.line, part.temperature, part.width, part.waist, tuple(c.field_ut),
            tuple(c.probe_jones), nodes[0], tuple(intensities), fs._path_grid(fs._REFERENCE))


def test_retries_are_decided_by_k_and_trial_bypasses_row_cache(monkeypatch):
    c = od_model.ODConditions.from_params(audit.scan_case()[1])
    args = _production_row(c)
    calls = []

    def attempt(self, frequencies, intensities, waist, *, grid, accelerated, checkpoint, trial_e=False):
        calls.append((trial_e, grid.nx))
        if grid.nx == 96:
            raise ArithmeticError("Unresolved field-history populations")
        return np.ones((len(intensities), 1)) * (1. + trial_e * 5e-13)

    monkeypatch.setattr(fb.FieldBallisticProbe, "_cross_sections", attempt)
    fs._rest_row.cache_clear()
    try:
        initial, grid = fs._rest_row(*args)
        assert calls == [(False, 96), (False, 192)]
        before = fs._rest_row.cache_info()
        observed, accepted = axis.checked_e_axis(c)(*args)
        assert accepted == grid and np.all(observed > initial)
        assert calls[2:] == [(False, 96), (False, 192), (True, 192)]
        assert fs._rest_row.cache_info() == before
        assert fs._rest_row(*args)[0] is initial and len(calls) == 5
    finally:
        fs._rest_row.cache_clear()


def test_lost_condition_returns_k_without_trying_sparse_e(monkeypatch):
    c = od_model.ODConditions.from_params(audit.scan_case()[1])
    dimensions = []

    def fixed(ops, first, second, dx, scales, flux, roots, checkpoint):
        dimensions.append(len(ops.initial))
        return None if len(dimensions) == 2 else np.ones(len(roots))

    monkeypatch.setattr(fb, "_fixed_steps", fixed)
    with patch.object(fb, "_direct", side_effect=AssertionError("Unexpected sparse solve")):
        values, _ = axis.checked_e_axis(c)(*_production_row(c))
    assert dimensions == [288, 88] and np.all(values > 0.)


def test_whole_row_fallback_and_cancellation(monkeypatch):
    c = od_model.ODConditions.from_params(audit.scan_case()[1])
    args = _production_row(c)
    original = np.ones((len(args[-2]), 1))
    original[0] = 1e-30

    def attempt(*args, trial_e=False, **kw):
        if not trial_e:
            return original
        if isinstance(candidate, Exception):
            raise candidate
        return candidate

    monkeypatch.setattr(fb.FieldBallisticProbe, "_cross_sections", attempt)
    inaccurate = original.copy()
    inaccurate[0] *= 1. + 2e-12
    solve = axis.checked_e_axis(c)
    for candidate in (inaccurate, original[:-1], original * np.nan, ArithmeticError("E stage")):
        values, grid = solve(*args)
        np.testing.assert_array_equal(values, original[:, 0])
        assert grid == args[-1]
    candidate = CancelledError()
    with pytest.raises(CancelledError):
        solve(*args)


def test_unverified_flights_and_incident_power(monkeypatch):
    c = od_model.ODConditions.from_params(audit.scan_case()[1])

    def eligible(case):
        args = _production_row(case)
        atom = fs._atom(*args[:4], *args[5:7])
        return axis._eligible(atom, args[7], args[8], args[4], args[9])

    assert eligible(c)
    args = _production_row(c)
    atom = fs._atom(*args[:4], *args[5:7])
    freq, levels, grid = args[-3:]
    assert not axis._eligible(atom, np.nextafter(freq, np.inf), levels, args[4], grid)
    assert not axis._eligible(atom, freq, levels[::-1], args[4], grid)
    assert not axis._eligible(atom, freq, levels, args[4], replace(grid, nx=384))
    for change in (dict(species=species.RB87.label, temp_c=83.25, probe_power_uw=7.3,
                        probe_waist_mm=.73), dict(line="D2"), dict(od_field_x_ut=1e-16),
                   dict(probe_power_uw=2000.), dict(probe_waist_mm=.52), dict(temp_c=201.)):
        assert not eligible(replace(c, **change))
    # Adjacent powers can have the *same* upper guard knots. Check the
    # selection at the spectrum entrance before the row key loses that input.
    adjacent = replace(c, probe_power_uw=np.nextafter(100., np.inf))
    assert _production_row(c)[-2] == _production_row(adjacent)[-2]
    mixture = replace(c, species="Rb (natural)", rb_composition="Custom", rb85_fraction=.375)
    calls = []

    def record(*args, trial_e=False, **kwargs):
        calls.append(trial_e)
        return np.ones((len(levels), 1))

    monkeypatch.setattr(fb.FieldBallisticProbe, "_cross_sections", record)
    # Reuse identical Rb85 rows to isolate the gate on the original conditions.
    for case in (c, adjacent, replace(c, probe_power_uw=2000.), mixture):
        axis.checked_e_axis(case)(*args)
    assert calls == [False, True, False, False, False]


def test_saved_replays_cannot_read_or_write_production_tables(monkeypatch):
    def compare(folder):
        assert fs._field_table.entry(None, (), (), None, (), (), ()) is None
        raise CancelledError()

    monkeypatch.setattr(trial, "_compare_saved", compare)
    with patch.object(fs._field_table, "entry", side_effect=AssertionError("Disk table accessed")) as entry:
        with pytest.raises(CancelledError):
            trial._finite(None)
        assert fs._field_table.entry is entry
