"""The seed-leak approximation runs only as an explicit backend audit (DAG XK)."""
import subprocess
from pathlib import Path

import pytest

from gabes_lab.pipelines.squeezing.variable_audit import scan_variable_audit as audit

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def no_engine(monkeypatch):
    class _Pool:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def map(self, fn, items):
            return [fn(item) for item in items]

    monkeypatch.setattr(audit, "pool", lambda n: _Pool())
    monkeypatch.setattr(audit, "scan", lambda *a, **k: None)
    monkeypatch.setattr(audit, "readout", lambda *a, **k: dict(G_fixed=14.0, xi_fixed=-3.0, xi_best=-3.1))


def test_default_seed_section_leaves_the_leak_approximation_out(no_engine, monkeypatch):
    monkeypatch.setattr(audit, "seed_leak_fixture", lambda *a, **k: pytest.fail("fixture used"))
    result = audit.sec_seed(quick=True)
    assert "leakage" not in result and "leakage_covariance_comparison" not in result
    assert result["leakage_audit"].startswith("not run: explicit backend audit only")
    assert len(result["power"]) == 3


def test_explicit_audit_reports_both_models_and_the_question(no_engine):
    result = audit.sec_seed(quick=True, leak_audit=True)
    assert result["leakage_audit"] == audit.SEED_LEAK_AUDIT_QUESTION
    assert result["leakage"] == audit.seed_leak_fixture(14.0)
    assert result["leakage_covariance_comparison"] == audit.seed_leak_covariance_comparison(14.0)
    lines = []
    audit._write_seed_leak_audit(lines.append, audit.promote_gain_referred_schema(result))
    text = "\n".join(lines)
    assert audit.SEED_LEAK_AUDIT_QUESTION in text
    assert "canonical" in text and "fixture" in text


def test_audit_flag_is_off_by_default():
    parser_source = Path(audit.__file__).read_text(encoding="utf-8")
    assert '"--seed-leak-audit", action="store_true"' in parser_source
    assert "leak_audit=args.seed_leak_audit" in parser_source


def test_no_general_readout_imports_the_leak_approximation():
    found = subprocess.run(
        ["git", "grep", "-l", "-E", "seed_leak_fixture|seed_leak_covariance_comparison|seed_leak_audit",
         "--", "gabes", "gabes_ui", "gabes_lab", "sabes", "streamlit_app.py"],
        cwd=ROOT, capture_output=True, text=True)
    if found.returncode not in (0, 1):
        pytest.skip("git grep unavailable")
    assert found.stdout.split() == ["gabes_lab/pipelines/squeezing/variable_audit/scan_variable_audit.py"]
