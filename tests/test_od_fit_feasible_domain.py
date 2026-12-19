"""Fit searches start inside the admissible cold-spot domain (DAG R05)."""
from dataclasses import replace
import io

import numpy as np
import pytest

from gabes.experimental_alignment import AxisAlignment
from gabes.od_measurement import load_measurement, prepare_measurement_upload
from gabes.od_model import ODConditions, evaluate_od_display
from gabes.od_profile_fit import fit_od_profile
from gabes.od_spectrum_fit import (
    ODCellCalibration, ODFitInput, feasible_search_bounds, fit_od_spectrum, od_transmission)
from gabes.schemes.sas import SASScheme
from gabes.vapor_cell import CellTemperatureState

GHZ = 2 * np.pi * 1e9


def untied(path_c, **overrides):
    # The reproduced case: natural Rb D1, d20_ntotal, 12.5 mm, cold spot 50 °C.
    return dict(SASScheme().defaults(), species="Rb (natural)", line="D1", od_model="d20_ntotal",
                pump_power_mw=0.0, probe_power_uw=0.0, cell_mm=12.5, temp_c=50.0,
                constrain_doppler_temp=False, doppler_temp_c=path_c, **overrides)


def synthetic(params):
    x = np.linspace(-3500.0, 3500.0, 51)
    return ODFitInput(x, od_transmission(x, params), np.full_like(x, 0.001), 0, x.size, "known σ")


@pytest.mark.parametrize("path_c", [75.0, 120.0])
def test_fixed_path_default_search_stops_at_the_path(path_c):
    params = untied(path_c)
    fit = fit_od_spectrum(synthetic(params), params, free=("temp_c",))
    (row,) = fit["parameters"]
    assert row["value"] == pytest.approx(50.0, abs=1e-7)
    assert row["requested_bounds"] == [20.0, 200.0]
    assert row["bounds"] == [20.0, path_c]
    assert "beam-path temperature" in row["bounds_limited_by"]
    assert fit["status"] == "converged"


def test_bounds_already_inside_the_domain_are_unchanged():
    params = untied(75.0)
    data = synthetic(params)
    explicit = fit_od_spectrum(data, params, free=("temp_c",), bounds={"temp_c": (20.0, 75.0)})
    default = fit_od_spectrum(data, params, free=("temp_c",))
    (row,) = explicit["parameters"]
    assert row["requested_bounds"] == row["bounds"] == [20.0, 75.0]
    assert row["bounds_limited_by"] is None
    # Same search box, so the same samples and the same estimate, bit for bit.
    assert row["value"] == default["parameters"][0]["value"]
    assert explicit["global_evaluations"] == default["global_evaluations"]


def test_explicit_bounds_reaching_past_the_path_are_intersected():
    params = untied(75.0)
    fit = fit_od_spectrum(synthetic(params), params, free=("temp_c",), bounds={"temp_c": (20.0, 90.0)})
    (row,) = fit["parameters"]
    assert row["bounds"] == [20.0, 75.0] and row["requested_bounds"] == [20.0, 90.0]
    assert row["value"] == pytest.approx(50.0, abs=1e-7)


def test_empty_intersection_is_rejected_before_any_evaluation():
    params = untied(75.0)
    calls = []
    with pytest.raises(ValueError, match="No cold-spot temperature"):
        fit_od_spectrum(synthetic(params), params, free=("temp_c",),
                        bounds={"temp_c": (80.0, 120.0)}, progress=calls.append)
    assert calls == []


def test_tied_path_adds_no_limit():
    tied = dict(untied(75.0), constrain_doppler_temp=True)
    bounds, limited_by = feasible_search_bounds(tied, {"temp_c": (20.0, 200.0)})
    assert bounds == {"temp_c": (20.0, 200.0)} and limited_by == {}


def test_fixed_cell_temperatures_are_not_searched():
    params = untied(75.0)
    state = CellTemperatureState(75.0, (75.0,), (0.0,), (75.0,), 75.0, 50.0, "test", "test")
    fit = fit_od_spectrum(synthetic(params), params, free=("offset_mhz",),
                          cell=ODCellCalibration(temperature=state))
    assert [row["key"] for row in fit["parameters"]] == ["offset_mhz"]


def _profile_case(path_c, temp_c=50.0):
    conditions = replace(ODConditions("Rb (natural)", "D2", temp_c, 12.5, "od_weak_exact_voigt_transit_v1"),
                         doppler_temp_c=path_c)
    x = np.linspace(-4.7, 5.3, 401)
    grid = np.linspace(-6.0, 6.0, 2001)
    y = np.interp(x, grid, evaluate_od_display(conditions, grid * GHZ).transmission)
    buffer = io.StringIO()
    np.savetxt(buffer, np.column_stack((x, y)), delimiter=",", header="native,detector", comments="")
    trace = load_measurement(prepare_measurement_upload(buffer.getvalue().encode("utf-8")),
                             mode="fraction", x_unit="arbitrary", denoise=False)
    return trace, conditions.to_params(), (x[0], x[-1])


def test_profile_fit_intersects_and_reports_the_search_box():
    trace, params, roi = _profile_case(75.0)
    fit = fit_od_profile(trace, params, AxisAlignment(), roi, {"temp_c": (40.0, 90.0)},
                         theory_range_ghz=(-6.0, 6.0))
    assert fit.search_bounds == {"temp_c": (40.0, 75.0)}
    assert any("beam-path temperature 75" in warning for warning in fit.warnings)
    assert fit.condition_values["temp_c"] == pytest.approx(50.0, abs=1e-6)


def test_profile_fit_inside_the_domain_keeps_its_box():
    trace, params, roi = _profile_case(75.0)
    fit = fit_od_profile(trace, params, AxisAlignment(), roi, {"temp_c": (40.0, 74.0)},
                         theory_range_ghz=(-6.0, 6.0))
    assert fit.search_bounds == {"temp_c": (40.0, 74.0)}
    assert not any("beam-path" in warning for warning in fit.warnings)


def test_profile_fit_empty_intersection_is_rejected():
    trace, params, roi = _profile_case(75.0, temp_c=75.0)
    with pytest.raises(ValueError, match="No cold-spot temperature"):
        fit_od_profile(trace, params, AxisAlignment(), roi, {"temp_c": (75.0, 90.0)},
                       theory_range_ghz=(-6.0, 6.0))
