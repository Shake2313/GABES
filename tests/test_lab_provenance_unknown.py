"""Unknown git state stays unknown and blocks only official publication (DAG R16)."""
import pytest

from gabes_lab.blocks import provenance, runner
from gabes_lab.blocks.publish_to_archive import PublishError, publish_to_archive


def mocked_git(answers):
    def git(*args, **_kwargs):
        return answers[args[0]]
    return git


@pytest.mark.parametrize("status, dirty", [("", False), (" M gabes/core.py", True), (None, None)])
def test_git_state_for_clean_changed_and_failed_status(monkeypatch, status, dirty):
    monkeypatch.setattr(provenance, "git", mocked_git(
        {"rev-parse": "abc", "branch": "main", "status": status}))
    assert provenance.git_state() == {"commit": "abc", "branch": "main", "dirty": dirty}


def test_everything_failing_is_unknown_not_clean(monkeypatch):
    monkeypatch.setattr(provenance, "git", lambda *a, **k: None)
    assert provenance.git_state() == {"commit": None, "branch": None, "dirty": None}


def archive(tmp_path):
    root = tmp_path / "GABES-archive"
    (root / "engine").mkdir(parents=True)
    (root / ".gitmodules").write_text('[submodule "engine"]\n\tpath = engine\n', encoding="utf-8")
    return root


def finished(tmp_path, dirty):
    run = runner.start_run("demo", out=tmp_path / "run")
    run.path("out", "x.txt").write_text("result", encoding="utf-8")
    run.record["git"] = {"commit": "a" * 40, "branch": "main", "dirty": dirty}
    run.finish()
    return run.dir


def test_unknown_state_refuses_official_publication_only(tmp_path):
    target, source = archive(tmp_path), finished(tmp_path, None)
    dry = publish_to_archive(source, target, "analysis/demo", dry_run=True)
    assert dry["source"]["dirty"] is None and dry["source"]["dirty_known"] is False
    for allow_dirty in (False, True):
        with pytest.raises(PublishError, match="unknown"):
            publish_to_archive(source, target, "analysis/demo", allow_dirty=allow_dirty)
    assert not (target / "analysis").exists()


def test_known_states_publish_as_before(tmp_path):
    target = archive(tmp_path)
    clean = publish_to_archive(finished(tmp_path / "c", False), target, "clean")
    assert clean["source"]["dirty"] is False and clean["source"]["dirty_known"] is True
    changed = finished(tmp_path / "d", True)
    with pytest.raises(PublishError, match="dirty"):
        publish_to_archive(changed, target, "changed")
    assert publish_to_archive(changed, target, "changed", allow_dirty=True)["source"]["dirty"] is True


def test_runner_records_unknown_state_and_warns(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(provenance, "git", lambda *a, **k: None)
    run = runner.start_run("demo", out=tmp_path / "run")
    assert run.record["git"]["dirty"] is None
    assert "cannot be published officially" in capsys.readouterr().err
