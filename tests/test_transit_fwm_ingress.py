"""FWM transit ingress uses Gaussian transit and preserves explicit replay.

The seeded main path computed 2π·(x·1e3); the full spectrum and the Zeeman gain
context computed (2π·x)·1e3. The two orders differ in the last bit for some
inputs (100 kHz among them), so each site keeps its own order.
"""
import math

import numpy as np
import pytest

from gabes import constants, fwm_experiment_gain, fwm_zeeman_gain, transit
from gabes.schemes import fwm as fwm_pkg
from gabes_ui.defaults_store import create_default, parse_default

VALUES = (100.0, 37.3, 123.456789, 0.1, 1999.97, 1e-3, 7.0, 0.333, 2.0 / 3.0, 1234.5678)


def _seeded(x):
    return 2.0 * np.pi * (x * 1e3)


def _khz_first(x):
    return 2.0 * np.pi * x * 1e3


def test_the_two_historical_orders_really_differ():
    assert any(_seeded(x) != _khz_first(x) for x in VALUES)


@pytest.mark.parametrize("x", VALUES)
def test_helpers_repeat_each_order_bit_for_bit(x):
    assert transit.rate_from_khz_over_2pi(x) == _khz_first(x)
    if hasattr(transit, "rate_from_hz_over_2pi"):
        assert transit.rate_from_hz_over_2pi(x * 1e3) == _seeded(x)


@pytest.mark.parametrize("x", VALUES)
def test_each_fwm_site_keeps_its_order(x, monkeypatch):
    scheme = fwm_pkg.FWMScheme()
    params = {**scheme.defaults(), "transit_rate_khz": x}
    assert scheme._seeded_compute_inputs(params)["transit_rate"] == _seeded(x)

    recorded = {}
    monkeypatch.setattr(fwm_pkg, "full_spectrum", lambda *a, **k: recorded.update(k) or {})
    view = next(v for v in scheme.extra_views() if "Full probe scan" in v.key)
    view.compute(params)
    assert recorded["transit_rate"] == _khz_first(x)

    context = fwm_zeeman_gain.context_from_params(params)
    assert context["transit_reset_rate_rad_s"] == _khz_first(x)
    assert math.isfinite(context["transit_reset_rate_rad_s"])


@pytest.mark.parametrize("overrides", [
    {},
    {"transit_rate_khz": None},
    {"pump_waist_um": 700.0},
    {"probe_waist_um": 440.0},
    {"temp_c": 90.0},
])
def test_fwm_transit_uses_pump_geometry_at_every_ingress(overrides, monkeypatch):
    scheme = fwm_pkg.FWMScheme()
    defaults = scheme.defaults()
    params = {**defaults, **overrides}
    expected = transit.gaussian_transit_rate_s(
        params["pump_waist_um"] * 1e-6, params["temp_c"] + 273.15,
        constants.MASS_85RB,
    )

    assert defaults.get("transit_rate_khz") is None
    assert all(spec.name != "transit_rate_khz" or spec.hidden
               for spec in scheme.param_schema())
    payload = scheme._seeded_compute_inputs(params)
    assert payload["transit_rate"] == expected
    assert payload["transit_model"] == "Gaussian pump-waist transit"

    recorded = {}
    monkeypatch.setattr(fwm_pkg, "full_spectrum", lambda *a, **k: recorded.update(k) or {})
    view = next(v for v in scheme.extra_views() if "Full probe scan" in v.key)
    view.compute(params)
    assert recorded["transit_rate"] == expected
    assert recorded["transit_model"] == payload["transit_model"]

    context = fwm_zeeman_gain.context_from_params(params)
    assert context["transit_reset_rate_rad_s"] == expected
    assert context["transit_model"] == payload["transit_model"]


def test_experimental_calibration_reports_transit_change_and_stays_applied():
    nominal = fwm_experiment_gain.profile()["nominal_context"]
    params = {
        "opd": nominal["D_GHz"],
        "temp_c": nominal["T"] - 273.15,
        "pump_mw": nominal["P_pump"] * 1e3,
        "probe_uw": nominal["P_probe"] * 1e6,
        "pump_waist_um": nominal["w_pump"] * 1e6,
        "probe_waist_um": nominal["w_probe"] * 1e6,
        "cell_mm": nominal["L"] * 1e3,
        "seeded_angle_deg": nominal["pump_probe_angle_deg"],
        "branch": nominal["branch"],
        "line_strength": nominal["line_strength_residual"],
    }
    raw = fwm_zeeman_gain.context_from_params(params)
    center = raw["raman_center_minus_GHz"]
    raw.update(probe_axis_GHz=np.array([center - 0.1, center + 0.1]),
               G_s=np.full(2, 2.0), G_c=np.full(2, 0.5))

    historical = dict(raw, transit_reset_rate_rad_s=nominal["transit_reset_rate_rad_s"])
    assert not fwm_experiment_gain.evaluate(historical, [0.0])["context_changed"]
    current = fwm_experiment_gain.evaluate(raw, [0.0])
    assert current["applied"]
    assert current["changed_context_inputs"] == ["transit_reset_rate_rad_s"]


def test_old_fwm_defaults_import_with_automatic_transit():
    scheme = fwm_pkg.FWMScheme()
    record = create_default(scheme, "Previous", {"temp_c": 105.0, "pump_waist_um": 660.0})
    record["params"]["transit_rate_khz"] = 125.0

    imported = parse_default(scheme, record)["params"]
    assert "transit_rate_khz" not in imported
    assert imported["temp_c"] == 105.0
    assert imported["pump_waist_um"] == 660.0
    assert scheme._seeded_compute_inputs(imported)["transit_model"] == "Gaussian pump-waist transit"


def test_seeded_diagnostics_show_the_applied_transit_rate_and_model():
    scheme = fwm_pkg.FWMScheme()
    params = scheme.defaults()
    inputs = scheme._seeded_compute_inputs(params)
    center = fwm_pkg.branch_center_GHz(params["opd"], -1) + params["tpd"] * 1e-3
    inputs.update(coarse_points=3, scan_min=center - 1e-3, scan_max=center + 1e-3)

    raw = fwm_pkg.compute_spectrum(**inputs)
    assert raw["transit_reset_rate_rad_s"] == inputs["transit_rate"]
    provenance = raw["parameter_provenance"]["gamma_transit"]
    assert provenance["source"] == "Gaussian pump-waist transit"
    assert provenance["value_rad_s"] == raw["transit_reset_rate_rad_s"]

    view = scheme.observables(raw, params, include_figures=False)
    diagnostics = next(table["markdown"] for table in view["tables"]
                       if table["title"] == "Model diagnostics")
    rate_khz = provenance["value_hz"] * 1e-3
    assert f"{rate_khz:.4g} kHz · Gaussian pump-waist transit" in diagnostics
