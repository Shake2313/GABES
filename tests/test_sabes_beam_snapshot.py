"""Freeze of the SABES beam values before the beam module (RT02, constraint C04).

The fixture holds what the table, the Gaussian display, the nominal modes behind
the cell and the bridge returned on main 0bb69be. Regenerate only on a recorded
decision: ``PYTHONPATH=. python tests/test_sabes_beam_snapshot.py --write``.
"""
import json
import math
import re
from pathlib import Path

import pytest

from sabes import bridge
from sabes.beamline import SetupSettings, build_source_chain
from sabes.calibration import default_calibration
from sabes.detection import DetectionSettings, geometry
from sabes.layout.lab_sim_gold import (SIM_GOLD_PHYSICAL_LAYOUT, beam_rays,
                                       load_sim_gold_geometry)
from sabes.layout.parts import PART2
from sabes.layout.planes import resolve_segment_plane
from sabes.layout.trace import trace
from sabes.sim_gold_gaussian import live_sim_gold_gaussian, trace_sim_gold_gaussian

FIXTURE = Path(__file__).parent/"fixtures"/"sabes_beam_snapshot"/"main_0bb69be.json"
SETTINGS = {
    "default": {},
    "pump_lens": {"pump_telescope_f1_mm": 200.0},
    "seed_lens": {"seed_telescope_f1_mm": 300.0, "seed_telescope_f2_mm": 100.0},
}


def _arms(settings, chain):
    out = {}
    for arm in ("pump", "seed"):
        fixed, live = trace_sim_gold_gaussian(arm), live_sim_gold_gaussian(arm, chain, settings)
        # Ten planes: the seven named ones and three between the lenses.
        for name, value in (("fixed", fixed), ("live", live)):
            planes = list(value.planes)+list(value.samples(5)[6:9])
            out[f"{arm}_{name}"] = [[p.z_m, p.mode.q.real, p.mode.q.imag, p.radius_m]
                                    for p in planes]
    return out


def _behind_the_cell(layout, chain):
    out = {}
    for link in layout.links:
        if link.beam not in ("probe", "conjugate"):
            continue
        for fraction in (0.0, 0.5, 1.0):
            res = resolve_segment_plane(layout, link, chain, fraction=fraction)
            q = res.beam.mode.q
            out[f"{link.beam}:{link.a}->{link.b}@{fraction}"] = [
                res.plane.s_m, q.real, q.imag, res.beam.mode.radius_m]
    return out


def snapshot():
    geom = load_sim_gold_geometry()
    record = {"rays": {name: [[hit.id, hit.x, hit.y] for hit in trace(
        SIM_GOLD_PHYSICAL_LAYOUT.nodes, ray)] for name, ray in beam_rays(geom).items()}}
    for name, changes in SETTINGS.items():
        settings = SetupSettings(**changes)
        chain = build_source_chain(settings)
        det = geometry(chain, settings, DetectionSettings(), default_calibration())
        params = bridge.to_gabes_params(chain, settings, det)
        record[name] = {
            "arms": _arms(settings, chain),
            "behind_cell": {key: _behind_the_cell(layout, chain)
                            for key, layout in (("table", SIM_GOLD_PHYSICAL_LAYOUT),
                                                ("part2", PART2))},
            "bridge": {key: params[key] for key in bridge.DERIVED_KEYS},
        }
    return json.loads(json.dumps(record))


def _differences(old, new, path=""):
    if isinstance(old, dict):
        assert old.keys() == new.keys(), path
        for key in old:
            yield from _differences(old[key], new[key], f"{path}/{key}")
    elif isinstance(old, list):
        assert len(old) == len(new), path
        for index, (a, b) in enumerate(zip(old, new)):
            yield from _differences(a, b, f"{path}[{index}]")
    elif isinstance(old, float) and isinstance(new, (int, float)):
        # Last-digit freedom of the platform's libm, nothing more.
        if not math.isclose(old, new, rel_tol=1e-12, abs_tol=1e-13):
            yield path, old, new
    elif old != new:
        yield path, old, new


def test_rays_modes_and_bridge_inputs_are_unchanged():
    frozen = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert list(_differences(frozen, snapshot())) == []


def test_the_snapshot_notices_a_change():
    frozen = json.loads(FIXTURE.read_text(encoding="utf-8"))
    moved = json.loads(json.dumps(frozen))
    moved["default"]["arms"]["pump_live"][3][1] *= 1+1e-9
    assert len(list(_differences(frozen, moved))) == 1
    assert frozen["default"]["arms"]["pump_live"] != frozen["pump_lens"]["arms"]["pump_live"]
    assert frozen["default"]["arms"]["pump_fixed"] == frozen["pump_lens"]["arms"]["pump_fixed"]
    with pytest.raises(AssertionError):
        list(_differences(frozen, {}))


def test_every_constraint_of_the_design_has_its_named_test():
    root = Path(__file__).parents[1]
    design = (root/"docs/sabes_beam/design.md").read_text(encoding="utf-8")
    defined = "".join((root/"tests"/f"test_{name}.py").read_text(encoding="utf-8") for name in (
        "beam_transport", "beam_accuracy", "beam_medium", "fwm_local_response", "sabes_beam_route",
        "sabes_beam_snapshot", "sabes_beam_profiler_ui", "sabes_beam_export"))
    table = dict(re.findall(r"^\| (C\d\d) \| (`test_.*`) \|$", design, re.M))
    # C24 (M2 above 1) waits with the dormant node RT07.
    assert sorted(table) == [f"C{number:02d}" for number in range(1, 30) if number != 24]
    for names in table.values():
        for name in re.findall(r"`(\w+)`", names):
            assert f"def {name}(" in defined, name


if __name__ == "__main__":
    import sys

    if "--write" in sys.argv:
        FIXTURE.parent.mkdir(exist_ok=True)
        FIXTURE.write_text(json.dumps(snapshot(), indent=1)+"\n", encoding="utf-8", newline="\n")
