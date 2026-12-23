"""The slow spatial FWM reference stays out of the front-end (user decision, 2026-12-23)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRONT_END = ("streamlit_app.py", "gabes_ui", "sabes", "gabes/schemes")


def _python_files(relative):
    path = ROOT / relative
    return [path] if path.is_file() else sorted(path.rglob("*.py"))


def test_front_end_and_schemes_do_not_name_the_spatial_reference():
    files = [path for relative in FRONT_END for path in _python_files(relative)]
    assert len(files) > len(FRONT_END)
    offenders = [path.relative_to(ROOT).as_posix() for path in files
                 if "fwm_spatial" in path.read_text(encoding="utf-8")]
    assert not offenders, (
        f"{offenders} name gabes.fwm_spatial_*; see docs/fwm_precision_backend.md")


def test_agents_are_pointed_to_the_backend_guide():
    guide = "docs/fwm_precision_backend.md"
    assert (ROOT / guide).is_file()
    for relative in ("AGENTS.md", ".agents/skills/fwm-squeezing-frontier/SKILL.md"):
        assert guide in (ROOT / relative).read_text(encoding="utf-8"), relative
