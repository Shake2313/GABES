"""The calculated light on the SABES page (RT08): what a click shows and what it does not."""
import io
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gabes import beam_accuracy as ba
from gabes import fwm_local_response as local
from gabes_ui.sabes import calculated_beam as ui
from gabes_ui.sabes import page
from gabes.schemes import fwm
from sabes import beam_picture as picture
from sabes import bridge
from sabes.beam_route import point_along
from sabes.calibration import default_calibration
from sabes.detection import DetectionSettings
from sabes.layout.lab_sim_gold import SIM_GOLD_PHYSICAL_LAYOUT as TABLE

ROOT = Path(__file__).resolve().parents[1]


def link(beam, a, b):
    return next(item for item in TABLE.links if (item.beam, item.a, item.b) == (beam, a, b))


@pytest.fixture(scope="module")
def screen():
    """One session of the real app, with every shown record noted."""
    from streamlit.testing.v1 import AppTest

    patch, shown, solves = pytest.MonkeyPatch(), [], []
    show, solve = ui._show, local.engine.build_response
    ui._medium.clear()
    ui._passage.clear()
    patch.setattr(ui, "_show", lambda *a, **k: (shown.append(a[5].record), show(*a, **k)))
    patch.setattr(local.engine, "build_response", lambda *a, **k: (solves.append(1), solve(*a, **k))[1])
    app = AppTest.from_file(str(ROOT/"streamlit_app.py"), default_timeout=300)
    app.query_params["app"] = "sabes"
    app.run()
    # Lumped gain: then only the calculated picture solves these atoms.
    next(g for g in app.get("button_group") if g.label == "Gain model").set_value(fwm.SEEDED_GAIN_LUMPED).run()
    ui._medium.clear()
    ui._passage.clear()
    del app.session_state[page._key("calculated_beam_done")]
    assert not app.exception
    names = [part.title.split("—")[0].strip() for part in page._table_parts()]
    app.session_state[page._key("part")] = names[1]

    def click(beam, a, b, share, instrument="Beam profiler"):
        shown.clear()
        solves.clear()
        app.session_state[page._key("instrument")] = instrument
        app.session_state[page._probe_key(TABLE.key)] = list(point_along(TABLE.points(link(beam, a, b)), share))
        app.run()
        want = f"{TABLE.key}:{beam}:{a}->{b}"
        for box in app.selectbox:
            if "probe_route" in str(box.key) and box.value != want:
                box.set_value(want).run()
        assert not app.exception
        return app
    yield SimpleNamespace(app=app, click=click, shown=shown, solves=solves)
    patch.undo()


def text(app):
    return "\n".join(str(item.value) for kind in (app.markdown, app.caption, app.info) for item in kind)


def test_a_click_behind_the_cell_shows_provisional_then_checked(screen):
    app = screen.click("probe", "pbs_out", "dm_probe", .5)
    assert [record.status for record in screen.shown] == [ba.PROVISIONAL, ba.MET]
    assert screen.shown[0].bound == math.inf and screen.shown[1].bound <= ba.SCREEN_TOLERANCE
    assert screen.solves                        # a new table for a new atomic condition
    seen = text(app)
    assert "Calculated light" in seen and "calculation within" in seen
    assert "Gain, whole beam over plane wave | 0.77" in seen
    assert "Provisional" not in seen and "Calculating the atoms" not in seen
    # The present reading stays above it, and no method or solver name appears.
    assert "**probe beam**" in seen
    for word in ("rung", "Spatial", "fwm_", "tolerance"):
        assert word not in seen.split("Calculated light")[1].split("Incoming arm")[0]
    assert not any("method" in str(box.label).lower() for box in app.selectbox)


def test_a_moved_plane_and_another_beam_solve_no_atoms(screen):
    screen.click("probe", "pbs_out", "dm_probe", .5)
    for where in (("probe", "pbs_out", "dm_probe", .8), ("pump", "cell_exit", "pbs_out", .5),
                  ("conjugate", "pbs_out", "dm_conj", .5), ("pump", "cell", "cell_exit", .5)):
        app = screen.click(*where)
        assert not screen.solves and [record.status for record in screen.shown] == [ba.MET], where
        assert "Calculated light" in text(app)


def test_other_places_and_instruments_stay_as_they_were(screen):
    assert "Calculated light" not in text(screen.click("pump", "pump_l1", "pump_l2", .5))
    assert "Calculated light" not in text(screen.click("probe", "pbs_out", "dm_probe", .5, "Power meter"))
    assert not screen.shown and not screen.solves
    unknown = text(screen.click("pump", "pbs_out", "dump", .5))
    assert "No calculated picture here: the length of this link is not known." in unknown


@pytest.fixture(scope="module")
def checked():
    result = bridge.run(solve=False)
    medium = picture.medium(result.params)
    beams = picture.entrance_beams(result.chain, result.params)
    return result, medium, picture.through_cell(beams, medium, picture.cell_length_m(result.params))


def test_sentence_picture_cut_and_export_name_one_plane(checked):
    """BP2: the same plane everywhere. The cut is a row of the picture."""
    result, medium, run = checked
    where = link("probe", "pbs_out", "dm_probe")
    beam, distance = picture.at_point(run.value, TABLE, where, .25, result.chain)
    assert distance == pytest.approx(link("probe", "cell_exit", "pbs_out").path_m+.25*where.path_m)
    note = picture.record(run, medium, beam=beam, link=where, distance_m=distance, plane_id="plane-7")
    data = np.load(io.BytesIO(ui.export(beam, note)))
    stored = json.loads(str(data["record_json"]))
    assert stored["plane"]["plane_id"] == "plane-7"
    assert stored["plane"]["distance_behind_cell_exit_m"] == distance
    assert stored["calculation"]["bound"] == run.record.bound
    assert picture.sentence(run.record).count(f"{100*run.record.bound:.2g} %") == 1
    middle = len(data["y_m"])//2
    offsets = data["x_m"]-beam.ray[0]
    assert ui.cut(beam, offsets) == pytest.approx(data["intensity_w_m2"][middle], rel=1e-12)
    power = data["intensity_w_m2"].sum()*np.diff(data["x_m"])[0]*np.diff(data["y_m"])[0]
    assert power == pytest.approx(beam.power_w, rel=1e-9)
    table = dict((name, value) for name, value, _ in ui.rows(where, beam, beam, distance, {}))
    assert table["Behind the cell exit"] == ui._length(distance)


def test_planes_in_the_cell_join_the_planes_behind_it(checked):
    result, _, run = checked
    last, before = picture.at_point(run.value, TABLE, link("pump", "cell", "cell_exit"), 1., result.chain)
    first, behind = picture.at_point(run.value, TABLE, link("pump", "cell_exit", "pbs_out"), 0., result.chain)
    assert before == behind == 0.
    assert last.moments()["radius_x_m"] == pytest.approx(first.moments()["radius_x_m"], rel=1e-9)
    entering, _ = picture.at_point(run.value, TABLE, link("seed", "cell_entrance", "cell"), 0., result.chain)
    assert entering.power_w == pytest.approx(1e-6*result.params["probe_uw"], rel=1e-6)
    with pytest.raises(picture.NoPlane):
        picture.at_point(run.value, TABLE, link("pump", "pump_l1", "pump_l2"), .5, result.chain)


def test_a_blocked_seed_shows_the_pump_and_says_why_there_is_no_twin(checked):
    result, medium, _ = checked
    beams = picture.entrance_beams(result.chain, dict(result.params, probe_uw=0.))
    run = picture.through_cell(beams, medium, picture.cell_length_m(result.params))
    assert picture.gain_ratios(medium, run) == {}
    picture.at_point(run.value, TABLE, link("pump", "cell_exit", "pbs_out"), .5, result.chain)
    with pytest.raises(picture.NoPlane, match="no probe light"):
        picture.at_point(run.value, TABLE, link("probe", "pbs_out", "dm_probe"), .5, result.chain)


def test_a_moved_lens_behind_the_cell_needs_no_new_calculation(checked):
    """The exit field is reused; only the way behind the cell changes."""
    result, medium, run = checked
    where, solves = link("probe", "lens_probe", "bpd"), medium.table.solves
    radii = [picture.at_point(run.value, TABLE, where, 1., result.chain, calibration=default_calibration(),
                              detection=DetectionSettings(probe_lens_focal_mm=focal))[0].moments()["radius_x_m"]
             for focal in (75., 150.)]
    assert radii[1] > 1.5*radii[0] and medium.table.solves == solves


def test_a_result_above_the_tolerance_is_said_plainly(checked):
    note = checked[2].record
    missed = ba.Record("field", note.medium, .05, .2, ba.NOT_MET, note.levels)
    assert "did not reach 5 %" in picture.sentence(missed) and "within" not in picture.sentence(missed)
    quick = ba.Record("field", note.medium, .05, math.inf, ba.PROVISIONAL, note.levels)
    assert "without an error bound" in picture.sentence(quick)
