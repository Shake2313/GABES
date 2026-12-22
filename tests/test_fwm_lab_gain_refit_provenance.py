"""C4: the lab gain refit records what it was fitted on, never overwrites the applied
v3 calibration and reproduces itself on the same inputs.

⟦AI⟧ The fit itself is stubbed (a smooth synthetic gain curve instead of the Ultra
solve), so these checks run in seconds; the real refit is run by hand with
python -m gabes_lab.pipelines.fwm_lab_gain_refit --out A, then --out B --reproduces A.
"""
import json
import shutil
import sys

import numpy as np
import pytest

from gabes import fwm_experiment_gain, fwm_measured_gain as measured
from gabes_lab.blocks import provenance
from gabes_lab.pipelines import fwm_lab_gain_refit as refit


def _synthetic_raw(params):
    axis = np.linspace(-0.2, 0.2, 801) + 1.0
    center = 1.0
    shape = np.exp(-((axis - center) / 0.03) ** 2)
    return dict(probe_axis_GHz=axis, raman_center_minus_GHz=center,
                G_s=1.0 + 20.0 * shape, G_c=0.05 + 20.0 * shape,
                gain_source_model=dict(name="synthetic"), stark_recompute_context={})


@pytest.fixture
def stub(monkeypatch):
    def exact_gains(raw, delta_mhz):
        x = raw["raman_center_minus_GHz"] + np.asarray(delta_mhz) * 1e-3
        return {key: np.interp(x, raw["probe_axis_GHz"], raw[key]) for key in ("G_s", "G_c")}

    monkeypatch.setattr(refit, "exact_gains", exact_gains)
    monkeypatch.setattr(refit, "refit", lambda params, source=None, compute=None,
                        _real=refit.refit: _real(params, source, compute=_synthetic_raw))
    monkeypatch.setattr(refit, "fit_params", lambda: dict(resolution="stub", temp_c=113.0))


def test_provenance_names_engine_data_config_and_versions():
    params = dict(resolution="stub", temp_c=113.0)
    record = refit.provenance_record(params)
    assert record["schema"] == refit.PROVENANCE_SCHEMA
    assert set(record["engine_revision"]) == {"commit", "branch", "dirty"}
    assert "gabes/schemes/fwm/seeded.py" in record["engine_sources"]
    assert "gabes/fwm_experiment_gain.py" in record["engine_sources"]
    assert {"python", "numpy", "scipy", "numba"} <= set(record["versions"])
    data = record["inputs"]["raw_data"]
    assert data["source_workbook_sha256"] == measured.SOURCE_WORKBOOK_SHA256
    assert set(data["observations"]) == {"eom_MHz", "probe_ratio", "conjugate_ratio"}
    assert record["applied_record"]["model_id"] == fwm_experiment_gain.CURRENT_MODEL_ID
    assert record["applied_record"]["sha256"] == provenance.sha256_file(refit.APPLIED_RECORD)
    # The inputs hash moves with each input and with nothing else.
    again = refit.provenance_record(dict(params))
    assert again["inputs_sha256"] == record["inputs_sha256"]
    assert refit.provenance_record(dict(params, temp_c=114.0))["inputs_sha256"] != record["inputs_sha256"]
    source = dict(measured.observations())
    source["probe_ratio"] = source["probe_ratio"] * (1 + 1e-12)
    assert refit.provenance_record(params, source=source)["inputs_sha256"] != record["inputs_sha256"]


def test_engine_sources_cover_every_loaded_gabes_module():
    record = refit.provenance_record(dict(resolution="stub"))
    sources = record["engine_sources"]
    for name in ("constants", "species", "beam", "angular", "hyperfine", "fwm_calibration_common",
                 "schemes/base", "core", "atoms", "pole_doppler"):
        assert f"gabes/{name}.py" in sources, name
    for name, module in list(sys.modules.items()):
        path = getattr(module, "__file__", None)
        if (name == "gabes" or name.startswith("gabes.")) and path and path.endswith(".py"):
            rel = refit.Path(path).resolve().relative_to(refit.REPO_ROOT.resolve()).as_posix()
            assert rel in sources, rel


def test_a_constants_change_alters_the_inputs_hash(tmp_path):
    for entry in refit.ENGINE_SOURCES:
        source = refit.REPO_ROOT / entry
        target = tmp_path / entry
        if source.is_dir():
            shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__", "data"))
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    params = dict(resolution="stub", temp_c=113.0)
    _, _, before = refit.inputs_record(params, root=tmp_path)
    assert before == refit.inputs_record(params)[2]       # same files, same hash
    constants = tmp_path / "gabes" / "constants.py"
    constants.write_text(constants.read_text(encoding="utf-8") + "\n# G1 edit\n", encoding="utf-8")
    sources, inputs, after = refit.inputs_record(params, root=tmp_path)
    assert after != before
    assert sources["gabes/constants.py"] != refit.source_hashes()["gabes/constants.py"]


def test_output_guard_refuses_the_applied_record(tmp_path):
    with pytest.raises(ValueError, match="must not be written under"):
        refit.guard_output(refit.PROTECTED_FOLDER)
    with pytest.raises(ValueError, match="must not be written under"):
        refit.guard_output(refit.PROTECTED_FOLDER / "candidates")
    copy = tmp_path / "copy"
    copy.mkdir()
    (copy / "profile.json").write_bytes(refit.APPLIED_RECORD.read_bytes())
    with pytest.raises(ValueError, match="copy of the applied v3 record"):
        refit.guard_output(copy)
    labelled = tmp_path / "labelled"
    labelled.mkdir()
    (labelled / "profile.json").write_text(json.dumps({"model_id": fwm_experiment_gain.CURRENT_MODEL_ID}))
    with pytest.raises(ValueError, match="holds the applied model"):
        refit.guard_output(labelled)
    refit.guard_output(tmp_path / "fresh")   # a new folder is fine
    refit.guard_output(None)                 # default runs/ folder


def test_main_refuses_before_any_compute(monkeypatch):
    monkeypatch.setattr(refit, "refit", lambda *a, **k: pytest.fail("refit ran"))
    with pytest.raises(ValueError):
        refit.main(["--out", str(refit.PROTECTED_FOLDER)])


def test_same_inputs_reproduce_the_same_refit(stub, tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    assert refit.main(["--out", str(first)]) == 0
    assert refit.main(["--out", str(second), "--reproduces", str(first)]) == 0
    assert refit.compare_runs(first, second) == []
    profile = json.loads((first / "profile.json").read_text())
    assert profile["model_id"] == refit.CANDIDATE_MODEL_ID != fwm_experiment_gain.CURRENT_MODEL_ID
    assert profile["applied_model_id"] == fwm_experiment_gain.CURRENT_MODEL_ID
    record = json.loads((first / "provenance.json").read_text())
    assert profile["provenance"]["inputs_sha256"] == record["inputs_sha256"]
    # The applied record is untouched.
    assert provenance.sha256_file(refit.APPLIED_RECORD) == record["applied_record"]["sha256"]


def test_compare_runs_separates_other_inputs_from_a_changed_fit(stub, tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    refit.main(["--out", str(first)])
    refit.main(["--out", str(second)])
    training = json.loads((second / "training.json").read_text())
    training["arms"]["probe"]["model_gain_at_exact_nodes"][0] *= 1 + 1e-15
    (second / "training.json").write_text(json.dumps(training))
    assert refit.compare_runs(first, second) == ["training.json: same inputs, different fit"]
    record = json.loads((second / "provenance.json").read_text())
    record["inputs"]["fit_config_sha256"] = "0" * 64
    record["inputs_sha256"] = "1" * 64
    (second / "provenance.json").write_text(json.dumps(record))
    problems = refit.compare_runs(first, second)
    assert len(problems) == 1 and "fit_config_sha256" in problems[0]
