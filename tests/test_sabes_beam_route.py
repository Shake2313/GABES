"""Ray, frame and route in one description, with focus markers (RT03; C01, C03, C04)."""
from dataclasses import replace
import json
import math

import numpy as np
import pytest

from gabes.beam_transport import Frame, free_space, thin_lens
from gabes_ui.sabes import page, render
from sabes import beam_route as br
from sabes.beamline import SetupSettings, build_source_chain, incident_collimator_beam
from sabes.beamstate import GaussianMode
from sabes.detection import DetectionSettings, geometry
from sabes.layout.lab_sim_gold import SIM_GOLD_PHYSICAL_LAYOUT as TABLE
from sabes.layout.parts import PART1, PART2
from sabes.sim_gold_gaussian import live_sim_gold_gaussian

LENSES = [dict(), dict(pump_telescope_f1_mm=200., seed_telescope_f1_mm=250.),
          dict(pump_telescope_f1_mm=400., pump_telescope_f2_mm=100.,
               seed_telescope_f1_mm=300., seed_telescope_f2_mm=200.)]


def _setup(**changes):
    settings = SetupSettings(**changes)
    return settings, build_source_chain(settings)


def test_the_frame_law_is_the_law_of_the_gaussian_mode():
    mode = GaussianMode(waist_m=.4e-3, wavelength_m=795e-9, z_m=.3, m2=1.4)
    frame = Frame.from_mode(mode)
    assert frame.radius_m[0] == pytest.approx(mode.radius_m, rel=1e-14)
    for step, matrix in ((lambda m: m.propagated(.7), free_space(.7)),
                         (lambda m: m.through_thin_lens(.15), thin_lens(.15)),
                         (lambda m: m.through_thin_lens(-.4), thin_lens(-.4))):
        mode, (frame, _) = step(mode), frame.through(matrix)
        assert frame.q_x == pytest.approx(mode.q, rel=1e-13)
        assert frame.radius_m[0] == pytest.approx(mode.radius_m, rel=1e-13)
        assert frame.waist_radius_m[0] == pytest.approx(mode.waist_m, rel=1e-13)


@pytest.mark.parametrize("changes", LENSES)
@pytest.mark.parametrize("arm", ["pump", "seed"])
def test_markers_agree_with_an_independent_ray_matrix(arm, changes):
    settings, chain = _setup(**changes)
    route = br.incident_route(TABLE, arm, chain, settings)
    foci = {focus.lens: focus for focus in route.foci()}
    q = incident_collimator_beam(chain, arm).mode.q
    f1, f2 = (getattr(settings, f"{arm}_telescope_{name}_mm")*1e-3 for name in ("f1", "f2"))
    lengths = {(link.a, link.b): link.path_m for link in TABLE.links_for(arm)}
    before = sum(length for (a, _), length in lengths.items()
                 if a in (f"col_{arm}", f"qwp_{arm}", f"hwp_{arm}"))
    gap = lengths[f"{arm}_l1", f"{arm}_l2"]
    behind_1 = 1/(1/(q+before)-1/f1)
    behind_2 = 1/(1/(behind_1+gap)-1/f2)
    for lens, value in ((f"{arm}_l1", behind_1), (f"{arm}_l2", behind_2)):
        if value.real < 0:
            assert foci[lens].distance_m == pytest.approx(-value.real, abs=1e-4)
        else:
            assert lens not in foci
    first = foci[f"{arm}_l1"]
    link = TABLE.link_between(f"{arm}_l1", f"{arm}_l2")
    if first.distance_m < gap:
        (ax, ay), (bx, by) = TABLE.points(link)
        share = first.distance_m/link.path_m
        assert first.drawn_at == pytest.approx((ax+share*(bx-ax), ay+share*(by-ay)))
        # Near the geometric focus, because the beam is wide at the first lens.
        assert first.distance_m == pytest.approx(f1, rel=.03)
    else:
        assert first.drawn_at is None and "next lens" in first.reason
    # The same cell-centre mode as the live Gaussian display.
    cell = route.link("cell_entrance", "cell")
    live = live_sim_gold_gaussian(arm, chain, settings).cell_centre.mode
    assert cell.frame_at(cell.link.path_m).q_x == pytest.approx(live.q, rel=1e-12)


def test_only_physical_lengths_move_a_focus():
    settings, chain = _setup()
    base = {f.lens: f for f in br.focus_markers(TABLE, chain, settings)}
    shifted = replace(TABLE, nodes=tuple(
        replace(node, x=node.x+60.) if node.id == "pump_l2" else node for node in TABLE.nodes))
    drawn = {f.lens: f for f in br.focus_markers(shifted, chain, settings)}
    assert [f.distance_m for f in drawn.values()] == [f.distance_m for f in base.values()]
    assert drawn["pump_l1"].drawn_at != base["pump_l1"].drawn_at
    longer = replace(TABLE, links=tuple(
        replace(link, path_m=link.path_m+.2) if (link.a, link.b) == ("hwp_pump", "pump_l1") else link
        for link in TABLE.links))
    moved = {f.lens: f for f in br.focus_markers(longer, chain, settings)}
    assert moved["pump_l1"].distance_m != base["pump_l1"].distance_m
    assert moved["seed_l1"] == base["seed_l1"]


def test_a_link_without_length_has_no_marker_and_says_why():
    settings, chain = _setup()
    foci = {f.lens: f for f in br.focus_markers(TABLE, chain, settings)}
    detector = geometry(chain, settings, DetectionSettings())
    for lens, arm in (("lens_probe", 0), ("lens_conj", 1)):
        assert foci[lens].drawn_at is None and foci[lens].reason == br.UNMEASURED
        # The spot that the detection model already puts on the photodiode.
        assert foci[lens].radius_m == pytest.approx(detector.arms[arm].spot_radius_m, rel=1e-12)
        assert "atoms" in foci[lens].origin
    assert "weak waist" in foci["pump_l2"].reason
    part2 = br.incident_route(PART2, "pump", chain, settings)
    assert "m_pump_a" in part2.stopped and "left out" in part2.origin
    assert br.focus_markers(PART1, chain, settings) == ()
    with pytest.raises(ValueError):
        br.incident_route(TABLE, "probe", chain)
    with pytest.raises(ValueError):
        br.twin_route(TABLE, "pump", chain)


def test_a_marker_can_fall_behind_a_mirror_and_on_a_bend():
    assert br.point_along(((0, 0), (10, 0), (10, 30)), .5) == pytest.approx((10, 10))
    assert br.point_along(((0, 0), (10, 0)), 2.) == (10, 0)
    settings, chain = _setup(pump_telescope_f1_mm=300.)
    route = br.incident_route(TABLE, "pump", chain, settings)
    item = route.link("pump_l1", "pump_l2")
    narrow = Frame.from_radius(2e-3, 795e-9).through(thin_lens(.25))[0]
    links = tuple(replace(step, frame=narrow, lens_m=.25 if step.link.a == "pump_l1" else None)
                  if step is item else step for step in route.links)
    where = replace(route, links=links)
    focus = next(f for f in where.foci() if f.lens == "pump_l2")
    behind = [step.link for step in links][links.index(where.link("pump_l1", "pump_l2"))+1:]
    travelled = 0.
    for link in behind:
        if travelled+link.path_m >= focus.distance_m:
            assert (focus.a, focus.b) == (link.a, link.b)
            break
        travelled += link.path_m


def test_the_table_draws_the_marker_and_the_lens_panel_states_it():
    settings, chain = _setup()
    foci = br.focus_markers(TABLE, chain, settings)
    spec, plain = render.build_spec(TABLE, chain, foci=foci), render.build_spec(TABLE, chain)
    rings = [s for s in spec["shapes"] if str(s.get("id")).startswith("focus_")]
    assert [s["id"] for s in rings] == ["focus_pump_l1", "focus_seed_l1"]
    assert all(not s["clickable"] and s["label"] is None for s in rings)
    assert "299.2 mm behind the lens" in rings[0]["title"]
    assert [s for s in spec["shapes"] if s not in rings] == plain["shapes"]
    json.dumps(spec)
    assert page.focus_text(foci[0]) in rings[0]["title"]


def test_the_page_shows_the_focus_of_a_selected_lens():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_string("""
import streamlit as st
from gabes_ui.sabes import page
from sabes.beam_route import focus_markers
from sabes.beamline import SetupSettings, build_source_chain
from sabes.detection import DetectionSettings
from sabes.layout.lab_sim_gold import SIM_GOLD_PHYSICAL_LAYOUT as TABLE
settings = SetupSettings()
foci = focus_markers(TABLE, build_source_chain(settings), settings)
page._render_optic_panel(TABLE, "pump_l1", settings, DetectionSettings(), foci=foci)
page._render_optic_panel(TABLE, "lens_probe", settings, DetectionSettings(), foci=foci)
page._render_optic_panel(TABLE, "hwp_pump", settings, DetectionSettings(), foci=foci)
""", default_timeout=60).run()
    assert not app.exception
    text = "\n".join(item.value for item in app.markdown)
    assert text.count("mm behind the lens") == 2
    assert any("length of this link is not known" in item.value for item in app.caption)
