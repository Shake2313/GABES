"""Budker NMOR: finite-difference slope trust beside the analytic slope (DAG R09)."""
import numpy as np
import pytest

from gabes.schemes import magneto_budker as budker


def _raw(step_ut, points=3):
    return budker.compute(dict(budker_detuning_max_mhz=1200.0, budker_detuning_points=points,
                               budker_local_step_ut=step_ut))


def test_review_centre_slopes_at_two_steps():
    # Track-B R09: default Rb85 D1 F=3, ±1200 MHz, three detunings, B = 0.
    fine = budker.derivative_trust(_raw(1e-5))
    centre = fine["points"][0]
    assert centre["point"] == "centre" and centre["detuning_mhz"] == 0.0
    assert centre["analytic_slope_rad_per_t"] == pytest.approx(-7.979295e6, rel=1e-6)
    assert centre["fine_slope_rad_per_t"] == pytest.approx(-8.101754e6, rel=1e-6)
    assert centre["fine_vs_analytic"] == pytest.approx(-0.01535, abs=1e-4)   # +1.535 % in magnitude
    assert centre["nested_relative_change"] == pytest.approx(0.0405, abs=1e-4)
    assert centre["nested_passed"] and "agrees with the analytic slope" in centre["status"]
    coarse = budker.derivative_trust(_raw(1e-4))["points"][0]
    assert coarse["fine_slope_rad_per_t"] == pytest.approx(-1.207775e7, rel=1e-6)
    assert coarse["fine_vs_analytic"] == pytest.approx(-0.5136, abs=1e-4)
    assert not coarse["nested_passed"] and "refine the derivative step" in coarse["status"]
    assert np.sign(coarse["fine_slope_rad_per_t"]) == np.sign(coarse["analytic_slope_rad_per_t"])


def test_wings_are_reported_and_step_is_not_changed():
    raw = _raw(1e-5)
    trust = budker.derivative_trust(raw)
    labels = [item["point"] for item in trust["points"]]
    assert labels == ["centre", "lower wing", "upper wing"]
    assert [item["detuning_mhz"] for item in trust["points"][1:]] == [-1200.0, 1200.0]
    assert trust["step_ut"] == raw["local_step_ut"] == 1e-5
    assert "never refined automatically" in trust["step_source"]
    # Existing trust mask and slopes are untouched.
    np.testing.assert_array_equal(trust["samples_nested_passed"], int(np.sum(raw["slope_valid"])))


def test_observables_show_the_comparison():
    raw = _raw(1e-4)
    view = budker.observables(raw, {}, include_figures=False)
    readout = view["magneto_readout"]["derivative_trust"]
    assert readout["points"][0]["nested_passed"] is False
    markdown = view["tables"][0]["markdown"]
    assert "| Derivative step source |" in markdown
    assert "| Finite difference vs analytic slope |" in markdown
    assert "Slope at centre (+0 MHz)" in markdown and "refine the derivative step" in markdown
    assert view["magneto_readout"]["slope_rad_per_t"][1] is None    # still masked as before
