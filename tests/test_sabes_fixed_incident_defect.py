"""B7 R18a: the fixed incident Gaussian display, its source, and its recorded defect.

These tests pin today's invariant behaviour as a DEFECT CASE, not as correct
physics: edits that should move the cell-centre mode do not. R18b-R18c add the
live propagation; the switch is R18d.
"""
from dataclasses import replace

import pytest

from gabes.schemes.fwm.common import W_PROBE, W_PUMP
from gabes_ui.sabes import sim_gold as ui
from sabes import sim_gold_gaussian as G
from sabes.layout import lab_sim_gold


def _with_focal(monkeypatch, lens, focal_mm):
    geometry = lab_sim_gold.load_sim_gold_geometry()
    optics = tuple(replace(o, focal_length_mm=focal_mm) if o.id == lens else o
                   for o in geometry.optics)
    patched = replace(geometry, optics=optics)
    monkeypatch.setattr(G, "load_sim_gold_geometry", lambda: patched)


def test_record_names_the_source_and_the_invariance():
    record = ui.FIXED_INCIDENT_DISPLAY
    assert "W_PUMP (530 µm)" in record["calibration_source"]
    assert "W_PROBE (330 µm)" in record["calibration_source"]
    assert set(record["invariant_under"]) == {
        "lens focal length", "lens position (telescope gap)", "incident beam at the collimator"}
    assert "circular" in record["consequence"]
    assert "does not change" in ui.fixed_incident_caption() or \
        "do not change" in ui.fixed_incident_caption()


@pytest.mark.parametrize("arm,waist", [("pump", W_PUMP), ("seed", W_PROBE)])
def test_defect_first_lens_300_to_200_mm_keeps_the_cell_mode(monkeypatch, arm, waist):
    nominal = G.trace_sim_gold_gaussian(arm)
    _with_focal(monkeypatch, f"{arm}_l1", 200.0)
    changed = G.trace_sim_gold_gaussian(arm)
    # DEFECT: a different first lens returns the same cell-centre and entrance modes.
    assert changed.cell_centre.radius_m == nominal.cell_centre.radius_m == pytest.approx(waist)
    assert changed.entrance.mode.q == pytest.approx(nominal.entrance.mode.q, rel=1e-12)
    # Only the inferred launch moves to absorb the edit.
    assert changed.launch.mode.q != pytest.approx(nominal.launch.mode.q)


@pytest.mark.parametrize("arm", ["pump", "seed"])
def test_defect_lens_position_and_input_beam_keep_the_cell_mode(arm):
    nominal = G.trace_sim_gold_gaussian(arm)
    moved = G.trace_sim_gold_gaussian(arm, telescope_gap_m=nominal.telescope_gap_m + 0.02)
    assert moved.cell_centre.radius_m == pytest.approx(nominal.cell_centre.radius_m, rel=1e-12)
    assert moved.entrance.mode.q == pytest.approx(nominal.entrance.mode.q, rel=1e-12)
    # A different incident beam quality is absorbed into the launch, not the cell mode.
    other_input = G.trace_sim_gold_gaussian(arm, m2=1.2)
    assert other_input.cell_centre.radius_m == pytest.approx(nominal.cell_centre.radius_m,
                                                             rel=1e-12)


def test_folded_probe_reading_states_that_it_is_the_fixed_display():
    import inspect

    from gabes_ui.sabes import page

    source = inspect.getsource(page._physical_probe)
    assert "FIXED_INCIDENT_DISPLAY" in source and "does not follow lens or input edits" in source
