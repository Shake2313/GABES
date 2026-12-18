"""Opt-in SABES geometry, tested without any local bench data."""
import json

import pytest

from gabes_lab.blocks.io import write_json
from gabes_lab.tools.sabes_setup import load_setup, main
from sabes import layout
from sabes.layout.lab_sim_gold import SIM_GOLD_PHYSICAL_LAYOUT, load_sim_gold_geometry
from sabes.layout.planes import PROVENANCE_UNMEASURED
from sabes.layout.table import GEOMETRIC_CENTERLINE, PROVENANCE_DIAGRAM_ESTIMATE


@pytest.fixture
def bench():
    return {
        "id": "synthetic",
        "base_record": load_sim_gold_geometry().record_id,
        "optics": {
            "turn": {"xy_pitch": [10, 17], "kind": "mirror", "label": "Turn",
                     "angle_deg": -45, "plane": "reflection"},
            "stop": {"xy_pitch": [7, 17], "label": "Stop", "plane": "aperture"},
            "pd": {"symbol_xy_pitch": [5, 17], "kind": "detector",
                   "label": "Detector", "plane": "unknown"},
        },
        "routes": {
            "seed": ["cell"],
            "probe": ["dm_probe", "turn", "stop", "pd"],
            "sql_test": ["pbs_in", "turn", "stop", "pd"],
        },
    }


def test_local_routes_use_dated_planes_and_stay_out_of_registered_tables(tmp_path, bench):
    tables = layout.LAYOUTS
    original = SIM_GOLD_PHYSICAL_LAYOUT
    routes = load_setup(write_json(tmp_path / "bench.json", bench))
    probe = routes["probe"]
    assert probe.legacy_probe_layout is None
    shared = load_sim_gold_geometry().route("probe")
    assert probe.links[:len(shared)] == tuple(
        l for l in original.links_for("probe") if l.length_kind == GEOMETRIC_CENTERLINE)
    assert probe.links[len(shared)].start_plane == "dm_probe:reflection"
    assert routes["seed"].links[-1].end_plane == "cell:model_centre"
    assert probe.node("turn").angle == -45
    assert probe.path_length_m("turn", "stop") == pytest.approx(0.0762)
    sql = routes["sql_test"]
    assert [n.id for n in sql.nodes] == ["pbs_in", "turn", "stop", "pd"]
    assert all(l.beam == layout.BEAM_REFERENCE for l in sql.links)
    assert sql.links[-2].provenance == PROVENANCE_DIAGRAM_ESTIMATE
    assert sql.links[-2].uncertainty_m is None
    assert layout.LAYOUTS is tables
    assert probe.key not in {table.key for table in (*tables, original)}
    assert "turn" not in {n.id for table in (*tables, original) for n in table.nodes}


def test_symbol_does_not_supply_detector_distance(tmp_path, bench, capsys):
    path = write_json(tmp_path / "bench.json", bench)
    probe = load_setup(path)["probe"]
    with pytest.raises(ValueError, match="no path length"):
        probe.path_length_m("turn", "stop", "pd")
    main(["--setup", str(path), "--route", "probe", "--json"])
    result = json.loads(capsys.readouterr().out)
    assert list(result) == ["probe"]
    assert result["probe"][-1]["path_m"] is None
    assert result["probe"][-1]["provenance"] == PROVENANCE_UNMEASURED
    main(["--setup", str(path), "--route", "sql_test"])
    output = capsys.readouterr().out
    assert "sql_test from pbs_in" in output
    assert "unknown /  unknown" in output


@pytest.mark.parametrize("fault, message", [
    ("base", "records differ"), ("overlap", "shared optic"),
    ("gap", "start at dm_probe"), ("unknown", "unknown local stop"),
    ("invalid", "invalid coordinates"),
])
def test_bad_overlay_cannot_override_shared_geometry(tmp_path, bench, fault, message):
    if fault == "base":
        bench["base_record"] = "another"
    elif fault == "overlap":
        bench["optics"]["cell"] = bench["optics"]["stop"]
    elif fault == "gap":
        bench["routes"]["probe"][0] = "dm_conj"
    elif fault == "unknown":
        bench["routes"]["probe"].append("missing")
    else:
        bench["optics"]["turn"]["xy_pitch"][0] = float("inf")
    with pytest.raises(ValueError, match=message):
        load_setup(write_json(tmp_path / "bench.json", bench, allow_nan=True))
