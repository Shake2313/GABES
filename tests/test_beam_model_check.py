"""The judge of the local beam response quotes no unconverged Spatial number (RT10)."""
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gabes.beam_accuracy import MODEL_NOT_ASSESSED
from gabes.fwm_spatial_contracts import comparison_setup
from gabes_lab.pipelines import beam_model_check as check

ROOT = Path(__file__).resolve().parents[1]
SIM = replace(comparison_setup("Sim", radius_m=3e-3), emission_mode="hyperfine_secular")


def receiver(probe, conjugate):
    return SimpleNamespace(whole_gain=np.array([[probe, 0.], [conjugate, 0.]]))


def test_todays_spatial_results_assess_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(check, "through_cell", lambda *a, **k: pytest.fail("no calculation is needed"))
    rows = check.main(["--out", str(tmp_path/"run")])
    assert [row["label"] for row in rows] == list(check.OPEN_POINTS)
    assert all(row["model_error"] == MODEL_NOT_ASSESSED for row in rows)
    assert not any("relative_difference" in row or "spatial_gain" in row for row in rows)
    assert json.loads((tmp_path/"run"/"table.json").read_text(encoding="utf-8")) == json.loads(json.dumps(rows))
    assert "0 of 4 conditions assessed" in capsys.readouterr().out


def test_a_number_from_an_open_result_is_never_quoted():
    row = check.compare(check.case("open", SIM, "REFINEMENT_REQUIRED", receiver(15.2, 14.1)))
    assert "15.2" not in json.dumps(row) and row["model_error"] == MODEL_NOT_ASSESSED


def test_a_converged_pair_returns_its_difference_for_this_condition_only():
    entry = json.loads(json.dumps(check.case("made up", SIM, "RESOLVED", receiver(13.9, 13.0))))
    row = check.compare(entry)
    assert row["model_error"] == check.ASSESSED and row["local_bound"] <= .01
    for name, truth in (("probe", 13.9), ("conjugate", 13.0)):
        assert row["relative_difference"][name] == pytest.approx(row["local_gain"][name]/truth-1.)
        assert row["local_gain"][name] == pytest.approx({"probe": 13.877, "conjugate": 13.149}[name], rel=5e-3)
    assert "only" in row["valid_for"] and row["setup"] == entry["setup"]


def test_different_physics_is_refused():
    other = comparison_setup("Sim", radius_m=3e-3)
    assert other.emission_mode != SIM.emission_mode
    with pytest.raises(check.NotComparable, match="emission forms differ"):
        check.compare(check.case("other form", other, "RESOLVED", receiver(1., 1.)))
    with pytest.raises(check.NotComparable, match="thermal"):
        check.compare(check.case("pumped", replace(SIM, entry_f3_fraction=.5), "RESOLVED", receiver(1., 1.)))
    rows = check.table([check.case("other form", other, "RESOLVED", receiver(1., 1.))])
    assert "emission forms differ" in rows[0]["refused"] and rows[0]["model_error"] == MODEL_NOT_ASSESSED


def test_the_app_does_not_read_the_judge():
    for folder in ("gabes_ui", "sabes", "gabes"):
        for path in (ROOT/folder).rglob("*.py"):
            assert "beam_model_check" not in path.read_text(encoding="utf-8"), path
