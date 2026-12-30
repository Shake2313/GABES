"""Local quantization checks, threshold semantics and excluded paths."""
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from gabes import core, field_ballistic as fb, field_history, field_spectrum as fs, species
from gabes_lab.tools import od_axis_diagnostic as audit, od_axis_validation as trial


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
    probe = fb.FieldBallisticProbe("Rb87", "D1", 320., field_ut=field, jones=jones)
    with patch.object(field_history, "operators", wraps=field_history.operators) as op:
        probe._operators(0.)
    assert op.call_args.kwargs.get("quantization", "k") == "k"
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
