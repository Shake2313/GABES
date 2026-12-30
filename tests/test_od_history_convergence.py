"""Weak limit checked with a different integration variable and quadrature."""
from dataclasses import replace

import numpy as np
import pytest

from gabes import field_spectrum as fs
from gabes.od_model import evaluate_od_display
from gabes_lab.tools.od_history_convergence import holdout, weak_integral


@pytest.mark.parametrize("line", ["D1", "D2"])
def test_weak_flight_integral_on_a_reversed_mixed_axis(line):
    c = replace(holdout(), line=line, species="Rb (natural)", rb_composition="Custom",
                rb85_fraction=.375, probe_power_uw=0., od_field_z_ut=19.)
    axis = np.linspace(6.e9, -6.e9, 103)*2*np.pi
    expected = np.zeros_like(axis)
    for part, _, origin in fs._rb_components(c):
        expected += part.density*weak_integral(part, c.field_ut, c.probe_jones, axis-origin)
    result = evaluate_od_display(c, axis)
    np.testing.assert_allclose(result.od0, expected*c.cell_mm*1.e-3, rtol=1.e-9, atol=0.)
    np.testing.assert_array_equal(result.od0, result.optical_depth)
    assert result.diagnostics["rest_nodes"] == 0


@pytest.mark.parametrize("power, rows", [(7.3, 23), (100., 30)])
def test_refined_spectrum_preserves_axis_and_actual_time_retries(monkeypatch, power, rows):
    from gabes.od_model import ODConditions
    from gabes_lab.tools import od_history_convergence as check

    c = holdout()
    _, params = check._baseline_case()
    assert fs._rb_components(c) == fs._rb_components(ODConditions.from_params(params))
    assert params["scan_points"] == 2001 and params["pump_power_mw"] == 0.
    assert params["species"] == c.species
    old = fs._field_panels

    def small(*args):
        nodes, weights = old(*args)
        return nodes[:2], weights[:2]

    monkeypatch.setattr(fs, "_field_panels", small)
    calls = []

    def row(args):
        powers, mesh = args[-2:]
        assert (mesh.nx, mesh.nb, mesh.nv) == (96, 14, 12)
        calls.append(args[-3])
        return np.full(len(powers), 1.e-17), len(calls)*96

    monkeypatch.setattr(check, "_panel_row", row)
    axis = np.array([2., 0., -2., 2.])*1.e9
    result = check.refined_scan(axis, power_uw=power)
    np.testing.assert_array_equal(result["nodes"], calls)
    np.testing.assert_array_equal(result["scan"], axis)
    assert result["nx"] == (96, 192)
    assert result["cross_sections"].shape == (rows, 2)
    assert result["transmission"][0] == result["transmission"][-1]
