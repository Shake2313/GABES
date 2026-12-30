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
