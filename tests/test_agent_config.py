"""Shared agent configuration: skill mirror, skill format and hook decisions."""

from __future__ import annotations

import io
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from gabes_lab.tools import agent_hooks as hooks
from gabes_lab.tools import sync_agent_skills

ROOT = Path(__file__).resolve().parents[1]
HOOK = ROOT / "gabes_lab" / "tools" / "agent_hooks.py"


def test_claude_skill_folder_mirrors_the_shared_skills():
    assert sync_agent_skills.differences() == [], (
        "run: python -m gabes_lab.tools.sync_agent_skills")


@pytest.mark.parametrize("skill", sorted((ROOT / ".agents" / "skills").glob("*/SKILL.md")),
                         ids=lambda p: p.parent.name)
def test_skill_follows_the_agent_skills_standard(skill):
    text = skill.read_text(encoding="utf-8")
    head = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    assert head, "SKILL.md must open with YAML frontmatter"
    front = head.group(1)
    name = re.search(r"^name:\s*(\S+)\s*$", front, re.M).group(1)
    assert name == skill.parent.name
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", name) and len(name) <= 64
    match = re.search(r"^description:\s*(>-?|\|)?\s*(.*?)(?=^\S[\w-]*:|\Z)", front, re.M | re.S)
    description = " ".join(match.group(2).split())
    assert 0 < len(description) <= 1024


def test_hook_configs_call_the_shared_script():
    claude = json.loads((ROOT / ".claude/settings.json").read_text(encoding="utf-8"))
    codex = json.loads((ROOT / ".codex/hooks.json").read_text(encoding="utf-8"))
    anti = json.loads((ROOT / ".agents/hooks.json").read_text(encoding="utf-8"))
    commands = [h["command"] for group in claude["hooks"].values() for g in group for h in g["hooks"]]
    commands += [h["command"] for group in codex["hooks"].values() for g in group for h in g["hooks"]]
    for entry in anti.values():
        for event, groups in entry.items():
            for g in groups:
                commands += [h["command"] for h in g.get("hooks", [g])]
    assert len(commands) == 6
    for command in commands:
        assert "gabes_lab/tools/agent_hooks.py" in command
        assert re.search(r"--agent (claude|codex|antigravity)$", command)


@pytest.mark.parametrize("name, tool_input, blocked", [
    ("Edit", {"file_path": str(ROOT / "tests/baseline_focused.npz")}, True),
    ("Write", {"file_path": "tests/baseline_focused_manifest.json"}, True),
    ("Edit", {"file_path": "tests/fixtures/README.md"}, False),
    ("Edit", {"file_path": "tests/fixtures/atomic_qrt.py"}, True),
    ("Write", {"file_path": "tests/fixtures/new_record.json"}, False),
    ("apply_patch", {"command": "*** Begin Patch\n*** Update File: tests/fixtures/atomic_qrt.py\n"}, True),
    ("apply_patch", {"command": "*** Begin Patch\n*** Add File: tests/fixtures/new.py\n"}, False),
    ("edit_file", {"Path": "tests/baseline_focused.npz", "Target": "a"}, True),
    ("Edit", {"file_path": "gabes/core.py"}, False),
    ("Bash", {"command": "python tests/capture_baseline.py"}, False),
    ("Bash", {"command": "cp x tests/baseline_focused.npz"}, True),
    ("Bash", {"command": "python -m pytest -q tests/test_regression.py"}, False),
    ("Bash", {"command": "python - <<'EOF'\nx = 'running capture_baseline needs a decision'\nEOF"}, False),
    ("Bash", {"command": "cat tests/baseline_focused_manifest.json"}, False),
    ("Bash", {"command": "cat > memo.md <<'EOF'\nnever run git push -f here\nEOF\nmv memo.md x.md"}, False),
    ("Bash", {"command": "cat > memo.md <<'EOF'\ntext\nEOF\ngit push -f"}, True),
    ("Bash", {"command": "rm tests/fixtures/atomic_qrt.py"}, True),
    ("Bash", {"command": "cp src.json tests/fixtures/new_record.json"}, False),
    ("PowerShell", {"command": "Copy-Item x tests\\baseline_focused.npz"}, True),
    ("Bash", {"command": "git push --force origin main"}, True),
    ("Bash", {"command": "git push origin main -f"}, True),
    ("Bash", {"command": "git push origin +main"}, True),
    ("Bash", {"command": "git push --force-with-lease origin main"}, False),
    ("Bash", {"command": "git push -u origin main --follow-tags"}, False),
    ("run_command", {"CommandLine": "git push -f"}, True),
    ("PowerShell", {"command": "Set-Content a.md '한글'"}, True),
    ("PowerShell", {"command": "'한글' > a.md"}, True),
    ("PowerShell", {"command": "Get-Content a.md | Select-String '한글'"}, False),
    ("PowerShell", {"command": f"Set-Content '{ROOT}/x.txt' 'ascii'"}, False),
    ("Bash", {"command": "echo 한글 > a.md"}, False),
    ("Grep", {"pattern": "git push --force"}, False),
])
def test_pre_tool_rules(name, tool_input, blocked, monkeypatch):
    monkeypatch.delenv("GABES_HOOK_ALLOW", raising=False)
    assert (hooks.check_tool(name, tool_input) is not None) is blocked


@pytest.mark.parametrize("command, asks", [
    ("python tests/capture_baseline.py", True),
    ("cd x && python3 tests/capture_baseline.py", True),
    ("python -m pytest -q tests/test_regression.py", False),
    ("python - <<'EOF'\nx = 'running capture_baseline needs a decision'\nEOF", False),
])
def test_baseline_capture_asks_the_user(command, asks, monkeypatch):
    monkeypatch.delenv("GABES_HOOK_ALLOW", raising=False)
    assert (hooks.approval_reason("Bash", {"command": command}) is not None) is asks
    monkeypatch.setenv("GABES_HOOK_ALLOW", "protected")
    assert hooks.approval_reason("Bash", {"command": command}) is None


def test_user_escape_allows_protected_edits(monkeypatch):
    monkeypatch.setenv("GABES_HOOK_ALLOW", "protected")
    assert hooks.check_tool("Edit", {"file_path": "tests/baseline_focused.npz"}) is None


@pytest.mark.parametrize("agent, event, code, stdout", [
    ("claude", {"tool_name": "Bash", "tool_input": {"command": "git push -f"}}, 2, ""),
    ("codex", {"tool_name": "Bash", "tool_input": {"command": "git push -f"}}, 2, ""),
    ("antigravity", {"toolCall": {"name": "run_command", "args": {"CommandLine": "git push -f"}}},
     0, '"decision": "deny"'),
    ("claude", {"tool_name": "Bash", "tool_input": {"command": "ls"}}, 0, ""),
    ("antigravity", {"toolCall": {"name": "run_command", "args": {"CommandLine": "ls"}}},
     0, '"decision": "allow"'),
    ("claude", {"tool_name": "Bash", "tool_input": {"command": "python tests/capture_baseline.py"}},
     0, '"permissionDecision": "ask"'),
    ("antigravity", {"toolCall": {"name": "run_command",
                                  "args": {"CommandLine": "python tests/capture_baseline.py"}}},
     0, '"decision": "ask"'),
    ("codex", {"tool_name": "Bash", "tool_input": {"command": "python tests/capture_baseline.py"}},
     2, ""),
])
def test_hook_script_replies_in_each_agent_format(agent, event, code, stdout):
    proc = subprocess.run([sys.executable, str(HOOK), "pre-tool", "--agent", agent],
                          input=json.dumps(event).encode("utf-8"), capture_output=True,
                          cwd=ROOT, timeout=60)
    assert proc.returncode == code, proc.stderr
    assert stdout in proc.stdout.decode("utf-8")
    if code == 2:
        err = proc.stderr.decode("utf-8").lower()
        assert "push" in err or "capture_baseline" in err


def test_stop_selects_tests_by_name_and_import():
    chosen = hooks.related_tests(["gabes/vapor_cell.py"])
    assert "tests/test_vapor_cell.py" in chosen
    assert hooks.related_tests(["tests/test_detection.py"]) == ["tests/test_detection.py"]
    assert hooks.related_tests(["docs/checklist.json", "README.md"]) == []


def test_stop_reply_formats(capsys):
    assert hooks.reply("stop", "codex", None) == 0
    assert capsys.readouterr().out == "{}"
    assert hooks.reply("stop", "claude", "fail") == 2
    assert hooks.reply("stop", "antigravity", "fail") == 0
    assert '"continue"' in capsys.readouterr().out


def test_unreadable_event_is_empty():
    assert hooks.read_event(io.BytesIO(b"not json")) == {}
