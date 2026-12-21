"""B7 R18c: the optional live incident propagation, checked plane by plane.

Each beam is compared with an independent ray-matrix solution at >= 10 planes
(both sides of each lens, cell entrance and centre included): complex q and z,
radius and power relative errors <= 0.1 %, and a zero-power absolute check.
Display rows and the export point at the same planes.
"""
import json
import math

import numpy as np
import pytest

from gabes_ui.sabes import sim_gold as ui
from sabes import sim_gold_gaussian as G
from sabes.beamline import SetupSettings, build_source_chain, incident_collimator_beam

RTOL = 1e-3


def _matrix_q(trace, focals, z):
    """Independent ABCD from the launch to distance z, lenses at their plane z."""
    lenses = [(trace.planes[1].z_m, focals[0]), (trace.planes[3].z_m, focals[1])]
    m = np.eye(2)
    position = 0.0
    for z_lens, f in lenses:
        if z_lens >= z:
            break
        m = np.array(((1.0, z_lens-position), (0.0, 1.0))) @ m
        m = np.array(((1.0, 0.0), (-1.0/f, 1.0))) @ m
        position = z_lens
    m = np.array(((1.0, z-position), (0.0, 1.0))) @ m
    (a, b), (c, d) = m
    q = trace.launch.mode.q
    return (a*q+b)/(c*q+d)


def _radius(q, wavelength_eff):
    return math.sqrt(-wavelength_eff/(math.pi*(1.0/q).imag))


def _integrated_power(power, radius):
    """Numerical integral of the sampled 2D Gaussian intensity (resolution radius/20)."""
    step = radius/20.0
    x = np.arange(-5*radius, 5*radius+step/2, step)
    xx, yy = np.meshgrid(x, x)
    intensity = 2*power/(math.pi*radius**2)*np.exp(-2*(xx**2+yy**2)/radius**2)
    return float(intensity.sum()*step**2)


def _cases():
    nominal = SetupSettings()
    return [("nominal", nominal), ("first lens 200 mm",
                                   SetupSettings(pump_telescope_f1_mm=200.0,
                                                 seed_telescope_f1_mm=200.0))]


@pytest.mark.parametrize("label,settings", _cases())
@pytest.mark.parametrize("arm", ["pump", "seed"])
def test_live_planes_match_independent_ray_matrices(label, settings, arm):
    chain = build_source_chain(settings)
    trace = G.live_sim_gold_gaussian(arm, chain, settings)
    focals = ((settings.pump_telescope_f1_mm if arm == "pump" else settings.seed_telescope_f1_mm)*1e-3,
              (settings.pump_telescope_f2_mm if arm == "pump" else settings.seed_telescope_f2_mm)*1e-3)
    edges = {p.z_m for p in trace.planes}
    # Interior samples of each segment (segment ends coincide with the named planes).
    samples = list(trace.planes) + [s for s in trace.samples(4) if s.z_m not in edges]
    assert len(samples) >= 10
    names = [s.plane.reference_plane for s in trace.planes]
    assert "cell_entrance" in names and "cell_interior" in names
    power = incident_collimator_beam(chain, arm).total_power_w
    wl = trace.launch.mode.wavelength_eff_m
    for sample in samples:
        # Both sides of a lens share z; the independent solution takes the side by ordering.
        expected_q = _matrix_q(trace, focals, sample.z_m)
        after_lens = (sample.plane is not None and sample.plane.side == "after_element"
                      and sample.plane.element_id in (f"{arm}_l1", f"{arm}_l2"))
        if after_lens:
            f = focals[0] if sample.plane.element_id.endswith("l1") else focals[1]
            expected_q = 1.0/(1.0/expected_q - 1.0/f)
        assert sample.mode.q == pytest.approx(expected_q, rel=1e-9)
        assert sample.radius_m == pytest.approx(_radius(expected_q, wl), rel=RTOL)
        assert _integrated_power(power, sample.radius_m) == pytest.approx(power, rel=RTOL)


def test_zero_power_is_an_absolute_zero():
    assert _integrated_power(0.0, 500e-6) == 0.0


def test_settings_change_moves_the_live_cell_mode_but_not_the_fixed_display():
    base, changed = (s for _, s in _cases())
    live = [G.live_sim_gold_gaussian("pump", build_source_chain(s), s).cell_centre.radius_m
            for s in (base, changed)]
    assert not math.isclose(*live, rel_tol=1e-3)
    assert G.trace_sim_gold_gaussian("pump").cell_centre.radius_m == pytest.approx(530e-6)


@pytest.mark.parametrize("arm", ["pump", "seed"])
def test_display_rows_and_export_point_at_the_same_planes(arm):
    settings = SetupSettings()
    trace = G.live_sim_gold_gaussian(arm, build_source_chain(settings), settings)
    rows = ui.plane_rows(trace)
    assert [r["plane_id"] for r in rows] == [p.plane.plane_id for p in trace.planes]
    exported = json.loads(ui.export_planes(trace, ui.INCIDENT_LIVE, rows))
    assert exported["model"] == ui.INCIDENT_LIVE
    assert [p["plane_id"] for p in exported["planes"]] == [r["plane_id"] for r in rows]
    for row, plane in zip(rows, trace.planes):
        assert row["radius_m"] == plane.radius_m and row["z_m"] == plane.z_m


APP = """
import streamlit as st
from gabes_ui.sabes.sim_gold import render_gaussian
from sabes.beamline import SetupSettings, build_source_chain
settings = SetupSettings()
render_gaussian(key="g", chain=build_source_chain(settings), settings=settings)
"""


def test_live_option_renders_and_fixed_stays_the_default(monkeypatch):
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_string(APP, default_timeout=30).run()
    assert not app.exception
    assert app.radio(key="g_model").value == ui.INCIDENT_FIXED
    assert "Fixed incident display" in " ".join(c.value for c in app.caption)
    app.radio(key="g_model").set_value(ui.INCIDENT_LIVE).run()
    assert not app.exception
    text = " ".join(c.value for c in app.caption)
    assert "Current incident beam at the collimator exit" in text
    assert app.get("download_button")
