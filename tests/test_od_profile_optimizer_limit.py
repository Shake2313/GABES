"""Budget-limited profile fits stay previews (DAG R06a)."""
from dataclasses import replace
import io

import numpy as np
import pytest

from gabes import od_profile_fit
from gabes.experimental_alignment import AxisAlignment
from gabes.od_measurement import load_measurement, prepare_measurement_upload
from gabes.od_model import ODConditions, evaluate_od_display, rate_model_axis
from gabes.od_profile_fit import (
    OPTIMIZER_LIMIT_WARNING, PROFILE_CONVERGED, PROFILE_OPTIMIZER_LIMIT, fit_od_profile)
from gabes.od_spectrum_fit import ODFitCancelled, RATE_MODEL

GHZ = 2 * np.pi * 1e9


def medium(**overrides):
    return replace(ODConditions("Rb (natural)", "D2", 50., 12.5, "od_weak_exact_voigt_transit_v1"), **overrides)


def measurement(x, y):
    buffer = io.StringIO()
    np.savetxt(buffer, np.column_stack((x, y)), delimiter=",", header="native,detector", comments="")
    return load_measurement(prepare_measurement_upload(buffer.getvalue().encode("utf-8")),
                            mode="fraction", x_unit="arbitrary", denoise=False)


def weak_case(temp_c=55.):
    x = np.linspace(-4.7, 5.3, 401)
    grid = np.linspace(-6., 6., 2001)
    y = np.interp(x, grid, evaluate_od_display(medium(temp_c=temp_c), grid * GHZ).transmission)
    return measurement(x, y), (x[0], x[-1])


def test_solver_returns_the_budget_stop_instead_of_raising():
    # The reproduced residual: status 0 after 60 calls used to raise ValueError.
    def residual(point, sample=None):
        return np.tile([1000 * (point[1] - point[0] ** 2), point[0] - .84], 20)

    solution = od_profile_fit._solve(residual, np.array([.5, .5]), 40)
    assert solution.status == 0 and not solution.success
    assert solution.nfev == od_profile_fit.PROFILE_MAX_NFEV


def test_budget_stop_is_reported_but_never_identifiable_or_applicable(monkeypatch):
    monkeypatch.setattr(od_profile_fit, "PROFILE_MAX_NFEV", 2)
    trace, roi = weak_case()
    fit = fit_od_profile(trace, medium(temp_c=52.).to_params(), AxisAlignment(), roi,
                         {"temp_c": (40., 60.)}, theory_range_ghz=(-6., 6.))
    assert fit.status == PROFILE_OPTIMIZER_LIMIT
    assert not fit.identifiable and not fit.applicable
    assert fit.warnings[0] == OPTIMIZER_LIMIT_WARNING


def test_converged_fit_is_applicable():
    trace, roi = weak_case()
    fit = fit_od_profile(trace, medium(temp_c=52.).to_params(), AxisAlignment(), roi,
                         {"temp_c": (40., 60.)}, theory_range_ghz=(-6., 6.))
    assert fit.status == PROFILE_CONVERGED and fit.identifiable and fit.applicable
    assert OPTIMIZER_LIMIT_WARNING not in fit.warnings


def test_converged_branch_wins_over_a_budget_limited_branch(monkeypatch):
    # The zero-power branch runs first; give it a one-evaluation budget.
    true = medium(model_id=RATE_MODEL, probe_power_uw=10.)
    axis = rate_model_axis(true)
    x = axis[100:-100:5] / GHZ
    trace = measurement(x, evaluate_od_display(true, axis).transmission[100:-100:5])
    original = od_profile_fit._solve
    stops = []

    def first_branch_hits_the_budget(residual, start, count):
        monkeypatch.setattr(od_profile_fit, "PROFILE_MAX_NFEV", 1 if not stops else 60)
        solution = original(residual, start, count)
        stops.append(solution.status)
        return solution

    monkeypatch.setattr(od_profile_fit, "_solve", first_branch_hits_the_budget)
    fit = fit_od_profile(trace, replace(true, probe_power_uw=12.).to_params(), AxisAlignment(),
                         (x[0], x[-1]), {"probe_power_uw": (0, 25)},
                         theory_range_ghz=(axis[0] / GHZ, axis[-1] / GHZ))
    assert stops[0] == 0 and stops[1] != 0          # first branch stopped by the budget
    assert fit.status == PROFILE_CONVERGED and fit.applicable == fit.identifiable
    assert fit.condition_values["probe_power_uw"] == pytest.approx(10., rel=1e-6)
    assert OPTIMIZER_LIMIT_WARNING not in fit.warnings


def test_cancellation_is_not_reported_as_a_budget_stop():
    trace, roi = weak_case()
    with pytest.raises(ODFitCancelled):
        fit_od_profile(trace, medium(temp_c=52.).to_params(), AxisAlignment(), roi,
                       {"temp_c": (40., 60.)}, theory_range_ghz=(-6., 6.),
                       progress=lambda state: state.evaluations < 5)
