"""Reference-database generators write nothing on import (DAG R20)."""
import builtins
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
GENERATORS = {
    "rydberg": REPO / "references/rydberg_experiments/_curate_records.py",
    "psr": REPO / "references/psr_experiments/_curate_foundations.py",
    "fwm": REPO / "references/fwm_experiments/_build_new_records.py",
}


@pytest.fixture
def no_writes(monkeypatch):
    attempts = []

    def deny_write_text(self, *args, **kwargs):
        attempts.append(str(self))
        raise AssertionError(f"write on import: {self}")

    real_open = builtins.open

    def guarded_open(file, mode="r", *args, **kwargs):
        if any(flag in mode for flag in "wax+"):
            attempts.append(str(file))
            raise AssertionError(f"write on import: {file}")
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", deny_write_text)
    monkeypatch.setattr(Path, "write_bytes", deny_write_text)
    monkeypatch.setattr(Path, "mkdir", lambda self, *a, **k: attempts.append(str(self)))
    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(os, "replace", lambda *a, **k: attempts.append(a))
    return attempts


def _load(name):
    spec = importlib.util.spec_from_file_location(f"_ref_generator_{name}", GENERATORS[name])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", sorted(GENERATORS))
def test_import_writes_nothing_and_needs_no_pdf(name, no_writes):
    module = _load(name)
    assert no_writes == []
    assert callable(module.main)
    if name == "fwm":
        assert "pymupdf" not in vars(module)          # PDFs are opened only by main()
        assert all(source["sha256"] is None for source, _ in module._PDF_SOURCES)


def test_fwm_main_refuses_before_any_write_when_a_pdf_is_missing(tmp_path, monkeypatch):
    module = _load("fwm")
    missing = [path for _source, path in module._PDF_SOURCES if not path.is_file()]
    if not missing:
        pytest.skip("all source PDFs are present in this checkout")
    writes = []
    monkeypatch.setattr(Path, "write_text", lambda self, *a, **k: writes.append(self))
    monkeypatch.setattr(os, "replace", lambda *a, **k: writes.append(a))
    with pytest.raises(FileNotFoundError, match="nothing was written"):
        module.main()
    assert writes == []


@pytest.mark.parametrize("name,expected", [("rydberg", 27), ("psr", 9)])
def test_explicit_run_writes_only_its_records_and_leaves_no_partial_files(name, expected, tmp_path):
    # Run a copy: the tracked papers/*.json carry later manual edits that the
    # one-time curation script would overwrite (the reason it must not run on import).
    import json

    source_dir = GENERATORS[name].parent
    copy = tmp_path / source_dir.name
    shutil.copytree(source_dir, copy)
    before = {p.relative_to(copy) for p in copy.rglob("*") if p.is_file()}
    subprocess.run([sys.executable, "-I", str(copy / GENERATORS[name].name)], check=True,
                   capture_output=True, cwd=tmp_path)
    after = {p.relative_to(copy): p for p in copy.rglob("*") if p.is_file()
             if "__pycache__" not in p.parts}
    assert set(after) <= before | {p.relative_to(copy) for p in copy.rglob("*.json")}
    assert not [p for p in after if p.name.endswith(".tmp")]
    written = [p for p in after.values() if p.stat().st_mtime_ns > GENERATORS[name].stat().st_mtime_ns
               and p.suffix == ".json"]
    assert len(written) >= expected
    for path in written:
        json.loads(path.read_text(encoding="utf-8"))
