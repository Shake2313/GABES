"""Propagated PSR: convergence criterion, actual cost and cap are shown (DAG R08)."""
import numpy as np
import pytest

from gabes import schemes
from gabes.schemes import psr_propagated, psr_rf


def _params(accuracy):
    scheme = schemes.get("psr")
    return scheme, dict(scheme.defaults(), calculation=psr_rf.PROPAGATED_RF_MODEL,
                        prop_velocity_model="single", obe_intensity_mw_cm2=12.5, obe_detuning_mhz=400.,
                        obe_azimuth_deg=18., obe_ellipticity_deg=10., temp_c=40., cell_mm=25.,
                        relaxation_hz=1e5, rf_frequency_mhz=.4, isotope="Rb85", line="D2",
                        obe_velocity_m_s=500., excess_noise_per_od=11., propagation_accuracy=accuracy)


@pytest.mark.parametrize("accuracy", ["Balanced", "Fine"])
def test_converged_run_reports_criterion_cost_and_reached_difference(accuracy, monkeypatch):
    monkeypatch.setattr(psr_rf, "_RF_RATIOS", np.array([.1, 1., 10.]))
    scheme, params = _params(accuracy)
    raw = scheme.compute(params)
    view = scheme.headless_observables(raw, params)
    cost = view["psr_readout"]["propagation_cost"]
    settings = psr_propagated._LENGTH_SETTINGS[accuracy]
    assert cost["preset"] == accuracy and cost["rtol"] == settings["rtol"]
    assert cost["max_atomic_evaluations"] == settings["max_atomic_evaluations"]
    assert cost["converged"] and not cost["cap_reached"]
    assert cost["atomic_evaluations"] == raw["propagation_performance"]["atomic_evaluations"]
    assert 0 < cost["atomic_evaluations"] < cost["max_atomic_evaluations"]
    if cost["reached_scaled_difference"] is not None:
        assert cost["reached_scaled_difference"] <= 1.0
    assert "Fine allows fewer atomic evaluations" in cost["cap_note"]
    detail = "".join(table.get("markdown", "") for table in view.get("tables", []))
    for label, value in psr_propagated.propagation_cost_rows(cost):
        assert f"| {label} | {value} |" in detail


def test_budget_stop_is_shown_as_cap_reached(monkeypatch):
    monkeypatch.setattr(psr_rf, "_RF_RATIOS", np.array([.1, 1., 10.]))
    monkeypatch.setitem(psr_propagated._LENGTH_SETTINGS, "Quick",
                        dict(segments=1, max_segments=8, rtol=.02, max_atomic_evaluations=3))
    psr_propagated._propagated.cache_clear()
    scheme, params = _params("Quick")
    raw = scheme.compute(params)
    cost = scheme.headless_observables(raw, params)["psr_readout"]["propagation_cost"]
    psr_propagated._propagated.cache_clear()
    assert not cost["converged"] and cost["cap_reached"]
    assert cost["atomic_evaluations"] >= cost["max_atomic_evaluations"]
    assert "cap reached" in dict(psr_propagated.propagation_cost_rows(cost))["Length cost"]


def test_cap_ordering_is_stated_not_ranked():
    caps = {k: v["max_atomic_evaluations"] for k, v in psr_propagated._LENGTH_SETTINGS.items()}
    assert caps["Fine"] < caps["Balanced"]                 # the review's cap inversion
    unrun = psr_propagated.propagation_cost_readout({}, "Fine")
    assert unrun["atomic_evaluations"] is None and unrun["reached_scaled_difference"] is None
    assert dict(psr_propagated.propagation_cost_rows(unrun))["Length cost"].startswith("not run")
    with pytest.raises(ValueError):
        psr_propagated.propagation_cost_readout({}, "Ultra")
