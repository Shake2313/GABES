"""Shared agent configuration: skill mirror, skill format and hook decisions."""

from __future__ import annotations

import io
import json
import re
import subprocess
import sys
import time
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
    decision = hooks.decide(name, tool_input)
    assert (decision.code in (hooks.DENY, hooks.RETRY_UTF8, hooks.HOLD)) is blocked


@pytest.mark.parametrize("command, asks", [
    ("python tests/capture_baseline.py", True),
    ("cd x && python3 tests/capture_baseline.py", True),
    ("python -m pytest -q tests/test_regression.py", False),
    ("python - <<'EOF'\nx = 'running capture_baseline needs a decision'\nEOF", False),
])
def test_baseline_capture_asks_the_user(command, asks, monkeypatch):
    monkeypatch.delenv("GABES_HOOK_ALLOW", raising=False)
    assert (hooks.decide("Bash", {"command": command}).code == hooks.REQUEST_APPROVAL) is asks
    monkeypatch.setenv("GABES_HOOK_ALLOW", "protected")
    assert hooks.decide("Bash", {"command": command}).code == hooks.ALLOW


def test_user_escape_allows_protected_edits(monkeypatch):
    monkeypatch.setenv("GABES_HOOK_ALLOW", "protected")
    assert hooks.decide("Edit", {"file_path": "tests/baseline_focused.npz"}).code == hooks.ALLOW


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


# ---------------------------------------------------------------------------
# H0 (B14): the decision table across the three clients, through the real hook
# script in a subprocess. Only mock events are sent; no protected file, remote
# setting or trust setting is touched. Expected classes per row:
# DENY, REQUEST_APPROVAL (Codex cannot ask: DENY), RETRY_UTF8, ALLOW.

CLIENTS = ("claude", "codex", "antigravity")
EXISTING_FIXTURE = "tests/fixtures/atomic_qrt.py"


def _client_event(agent, kind, value, *, adds=False):
    """One client's native event for a write (path) or a shell command."""
    if kind == "write":
        if agent == "claude":
            return {"tool_name": "Write" if adds else "Edit", "tool_input": {"file_path": value}}
        if agent == "codex":
            verb = "Add" if adds else "Update"
            return {"tool_name": "apply_patch",
                    "tool_input": {"command": f"*** Begin Patch\n*** {verb} File: {value}\n"}}
        return {"toolCall": {"name": "write_to_file", "args": {"TargetFile": value}}}
    if kind == "powershell":
        if agent == "claude":
            return {"tool_name": "PowerShell", "tool_input": {"command": value}}
        value = f'pwsh -Command "{value}"'
    if kind == "other":
        if agent == "antigravity":
            return {"toolCall": {"name": value, "args": {}}}
        return {"tool_name": value, "tool_input": {}}
    if agent == "antigravity":
        return {"toolCall": {"name": "run_command", "args": {"CommandLine": value}}}
    return {"tool_name": "Bash", "tool_input": {"command": value}}


def _decision(agent, event, env=None):
    import os

    proc = subprocess.run([sys.executable, str(HOOK), "pre-tool", "--agent", agent],
                          input=json.dumps(event).encode("utf-8"), capture_output=True,
                          cwd=ROOT, timeout=60,
                          env=dict({k: v for k, v in os.environ.items()
                                    if not k.startswith("GABES_HOOK_")}, **(env or {})))
    out, err = proc.stdout.decode("utf-8"), proc.stderr.decode("utf-8")
    text = err
    if agent == "antigravity":
        body = json.loads(out)
        text = body.get("reason") or ""
        kind = {"deny": "DENY", "ask": "REQUEST_APPROVAL", "allow": "ALLOW"}[body["decision"]]
    elif proc.returncode == 2:
        kind = "DENY"
    elif '"permissionDecision": "ask"' in out:
        kind = "REQUEST_APPROVAL"
    else:
        assert proc.returncode == 0, err
        kind = "ALLOW"
    if kind == "DENY" and "encoding='utf-8'" in text:
        kind = "RETRY_UTF8"
    return kind


B14_TABLE = [
    # (row, kind, value, adds, expected)
    ("baseline npz", "write", "tests/baseline_focused.npz", False, "DENY"),
    ("baseline manifest", "write", "tests/baseline_focused_manifest.json", False, "DENY"),
    ("existing fixture", "write", EXISTING_FIXTURE, False, "DENY"),
    ("fixture move", "shell", f"mv {EXISTING_FIXTURE} /tmp/x.py", False, "DENY"),
    ("fixture delete", "shell", "rm tests/fixtures/fwm_experiment_20261022/gain_profile.json",
     False, "DENY"),
    ("batch with a fixture", "shell", f"rm tests/fixtures/README.md {EXISTING_FIXTURE}", False,
     "DENY"),
    ("baseline overwrite by copy", "shell", "cp x tests/baseline_focused.npz", False, "DENY"),
    ("force push --force", "shell", "git push --force origin main", False, "DENY"),
    ("force push -f", "shell", "git push origin main -f", False, "DENY"),
    ("force push +ref", "shell", "git push origin +main", False, "DENY"),
    ("baseline capture", "shell", "python tests/capture_baseline.py", False, "REQUEST_APPROVAL"),
    ("PowerShell non-ASCII write", "powershell", "Set-Content a.md '한글'", False, "RETRY_UTF8"),
    ("read baseline", "shell", "cat tests/baseline_focused_manifest.json", False, "ALLOW"),
    ("ordinary edit", "write", "gabes/core.py", False, "ALLOW"),
    ("new fixture", "write", "tests/fixtures/new_record.json", True, "ALLOW"),
    ("fixture README", "write", "tests/fixtures/README.md", False, "ALLOW"),
    ("force-with-lease", "shell", "git push --force-with-lease origin main", False, "ALLOW"),
    ("ordinary push", "shell", "git push -u origin main --follow-tags", False, "ALLOW"),
    ("bash non-ASCII write", "shell", "echo 한글 > a.md", False, "ALLOW"),
    ("PowerShell read", "powershell", "Get-Content a.md | Select-String '한글'", False, "ALLOW"),
    ("heredoc text", "shell", "python - <<'EOF'\nx = 'git push -f is forbidden'\nEOF", False,
     "ALLOW"),
    ("unfamiliar tool", "other", "view_file", False, "ALLOW"),
]


@pytest.mark.parametrize("row,kind,value,adds,expected", B14_TABLE,
                         ids=[row[0] for row in B14_TABLE])
def test_b14_table_is_the_same_for_all_clients(row, kind, value, adds, expected):
    decisions = {agent: _decision(agent, _client_event(agent, kind, value, adds=adds))
                 for agent in CLIENTS}
    want = {agent: expected for agent in CLIENTS}
    if expected == "REQUEST_APPROVAL":
        want["codex"] = "DENY"  # Codex hooks have no approval prompt: blocked instead
    assert decisions == want


@pytest.mark.parametrize("before,after", [
    (("shell", "git push --force origin main"), ("shell", "git push origin main")),
    (("powershell", "Set-Content a.md '한글'"),
     ("shell", "python -c \"open('a.md','w',encoding='utf-8').write('x')\"")),
])
def test_b14_resolved_call_is_decided_again(before, after):
    for agent in CLIENTS:
        assert _decision(agent, _client_event(agent, *before)) in ("DENY", "RETRY_UTF8")
        assert _decision(agent, _client_event(agent, *after)) == "ALLOW"


def test_b14_user_escape_keeps_its_semantics():
    for agent in CLIENTS:
        event = _client_event(agent, "write", "tests/baseline_focused.npz")
        assert _decision(agent, event) == "DENY"
        assert _decision(agent, event, env={"GABES_HOOK_ALLOW": "protected"}) == "ALLOW"


# H1: working folder, target and action kind are normalised before deciding.

@pytest.mark.parametrize("name,tool_input,cwd,blocked", [
    ("Edit", {"file_path": "TESTS/Baseline_Focused.NPZ"}, None, True),          # case
    ("Edit", {"file_path": "tests\\fixtures\\ATOMIC_QRT.py"}, None, True),      # alias, case
    ("Edit", {"file_path": "tests/../tests/baseline_focused.npz"}, None, True),  # dot segments
    ("Edit", {"file_path": "fixtures/atomic_qrt.py"}, "tests", True),            # event cwd
    ("write_to_file", {"TargetFile": "../tests/baseline_focused.npz"}, ".agents", True),
    ("Edit", {"file_path": "fixtures/atomic_qrt.py"}, None, False),              # no such file
    ("Bash", {"command": "rm -r tests/fixtures"}, None, True),                   # parent scope
    ("Bash", {"command": "rm -rf tests"}, None, True),
    ("Bash", {"command": "mv tests/fixtures /tmp/old"}, None, True),
    ("Bash", {"command": "git rm -r tests/fixtures"}, None, True),
    ("Bash", {"command": "cp new.json tests/fixtures/"}, None, False),           # adds only
    ("Bash", {"command": "mv new.json tests/fixtures/"}, None, False),
    ("Bash", {"command": "git checkout main"}, None, False),
    ("Bash", {"command": "rm -r runs/tmp"}, None, False),
    ("Write", {"file_path": "tests/fixtures/NEW_record.json"}, None, False),     # new file
    ("apply_patch", {"command": "*** Begin Patch\n*** Update File: x.py\n*** Move to: "
                                "tests/fixtures/atomic_qrt.py\n"}, None, True),
])
def test_h1_normalised_targets(name, tool_input, cwd, blocked, monkeypatch):
    monkeypatch.delenv("GABES_HOOK_ALLOW", raising=False)
    base = None if cwd is None else str(ROOT / cwd)
    decision = hooks.decide(name, tool_input, base)
    assert (decision.code in (hooks.DENY, hooks.RETRY_UTF8, hooks.HOLD)) is blocked


def test_h1_action_kinds_cover_the_three_clients():
    assert {hooks.action_kind(n) for n in ("Edit", "apply_patch", "write_to_file")} == {"write"}
    assert {hooks.action_kind(n) for n in ("Bash", "PowerShell", "run_command")} == {"shell"}
    assert hooks.action_kind("view_file") == "other"
    assert hooks._relative(str(ROOT / "tests" / "x.py")) == "tests/x.py"
    assert hooks._relative("/elsewhere/x.py") == "/elsewhere/x.py"


# H2: structured decisions with reason codes, the HOLD list and re-decision.

@pytest.mark.parametrize("name,tool_input,code,reason", [
    ("Edit", {"file_path": "tests/baseline_focused.npz"}, "DENY", "DENY_PROTECTED_WRITE"),
    ("Bash", {"command": "rm tests/fixtures/atomic_qrt.py"}, "DENY", "DENY_PROTECTED_SHELL"),
    ("Bash", {"command": "git push -f"}, "DENY", "DENY_FORCE_PUSH"),
    ("Bash", {"command": "bash -c 'git push --force origin main'"}, "DENY", "DENY_FORCE_PUSH"),
    ("Bash", {"command": "env GIT_TRACE=1 git push origin +main"}, "DENY", "DENY_FORCE_PUSH"),
    ("Bash", {"command": "python tests/capture_baseline.py"}, "REQUEST_APPROVAL",
     "REQUEST_BASELINE_CAPTURE"),
    ("PowerShell", {"command": "Set-Content a.md '한글'"}, "RETRY_UTF8", "RETRY_UTF8_POWERSHELL"),
    # Quoted material is data, not a call (before: DENY by word match).
    ("Bash", {"command": "echo 'never run git push -f here' > note.md"}, "ALLOW", "ALLOW"),
    ("Bash", {"command": "grep -n 'git push --force' AGENTS.md"}, "ALLOW", "ALLOW"),
    ("Bash", {"command": "git commit -m 'explain why git push -f is blocked'"}, "ALLOW", "ALLOW"),
    ("Bash", {"command": "git push origin main"}, "ALLOW", "ALLOW"),
    ("Bash", {"command": "ls -la"}, "ALLOW", "ALLOW"),
    ("Edit", {"file_path": "gabes/core.py"}, "ALLOW", "ALLOW"),
    # H01: a structured write without a usable target.
    ("Edit", {"file_path": ""}, "HOLD", "H01"),
    ("write_to_file", {}, "HOLD", "H01"),
    ("apply_patch", {"command": "*** Begin Patch\n*** End Patch\n"}, "HOLD", "H01"),
    # H02: a real push whose force form cannot be read.
    ("Bash", {"command": "git push origin $REFSPEC"}, "HOLD", "H02"),
    ("Bash", {"command": "git push origin \"main"}, "HOLD", "H02"),
    ("Bash", {"command": "echo \"git push $X\""}, "ALLOW", "ALLOW"),
])
def test_h2_decisions_and_reason_codes(name, tool_input, code, reason, monkeypatch):
    monkeypatch.delenv("GABES_HOOK_ALLOW", raising=False)
    decision = hooks.decide(name, tool_input)
    assert (decision.code, decision.reason_code) == (code, reason)
    if code != "ALLOW":
        assert decision.message
    if code == "HOLD":
        assert decision.missing and decision.reason_code in decision.message


def test_h01_relative_target_without_a_base_and_its_release(monkeypatch):
    monkeypatch.delenv("GABES_HOOK_ALLOW", raising=False)
    held = hooks.decide("Edit", {"file_path": "fixtures/atomic_qrt.py"}, cwd="tests")
    assert (held.code, held.reason_code, held.target) == ("HOLD", "H01", "fixtures/atomic_qrt.py")
    released = hooks.decide("Edit", {"file_path": "fixtures/atomic_qrt.py"}, cwd=str(ROOT / "tests"))
    assert released.code == "DENY"   # decided again once the base is known
    assert hooks.decide("Edit", {"file_path": "notes.md"}, cwd="tests").code == "ALLOW"


def test_h02_release_by_writing_the_refspec_out(monkeypatch):
    monkeypatch.delenv("GABES_HOOK_ALLOW", raising=False)
    assert hooks.decide("Bash", {"command": "git push origin $REFSPEC"}).code == "HOLD"
    assert hooks.decide("Bash", {"command": "git push origin main"}).code == "ALLOW"
    assert hooks.decide("Bash", {"command": "git push origin +main"}).code == "DENY"


def test_h03_lookup_failure_holds_only_that_target(monkeypatch):
    monkeypatch.delenv("GABES_HOOK_ALLOW", raising=False)

    def broken(rel):
        raise PermissionError("denied")

    monkeypatch.setattr(hooks, "_exists_casefold", broken)
    held = hooks.decide("Edit", {"file_path": "tests/fixtures/atomic_qrt.py"})
    assert (held.code, held.reason_code) == ("HOLD", "H03")
    assert held.target == "tests/fixtures/atomic_qrt.py" and "PermissionError" in held.missing
    # A confirmed violation in the same call still wins over the hold.
    both = hooks.decide("apply_patch", {"command": "*** Begin Patch\n*** Update File: "
                                                   "tests/fixtures/atomic_qrt.py\n*** Update File: "
                                                   "tests/baseline_focused.npz\n"})
    assert both.reason_code == "DENY_PROTECTED_WRITE"
    # Files that need no lookup are not held.
    assert hooks.decide("Edit", {"file_path": "gabes/core.py"}).code == "ALLOW"


def test_hold_priority_and_escape(monkeypatch):
    monkeypatch.delenv("GABES_HOOK_ALLOW", raising=False)
    first = hooks.decide("Bash", {"command": "git push origin $A; git push origin \"b"})
    assert first.reason_code == "H02"
    monkeypatch.setenv("GABES_HOOK_ALLOW", "protected")
    assert hooks.decide("Bash", {"command": "git push -f"}).code == "ALLOW"
    assert hooks.decide("Bash", {"command": "python tests/capture_baseline.py"}).code == "ALLOW"


@pytest.mark.parametrize("agent", ["claude", "codex", "antigravity"])
def test_hold_reply_blocks_with_its_code_in_every_client(agent):
    event = _client_event(agent, "shell", "git push origin $REFSPEC")
    assert _decision(agent, event) == "DENY"   # the hook's blocking reply
    proc = subprocess.run([sys.executable, str(HOOK), "pre-tool", "--agent", agent],
                          input=json.dumps(event).encode("utf-8"), capture_output=True,
                          cwd=ROOT, timeout=60)
    text = proc.stdout.decode("utf-8") + proc.stderr.decode("utf-8")
    assert "[H02]" in text and "HOLD H02" in text


# H3: test outcomes VERIFIED / FAIL / N/A / UNVERIFIED with mock processes only.

@pytest.mark.parametrize("code,output,timed_out,outcome", [
    (0, "12 passed in 1.0s", False, "VERIFIED"),
    (0, "", False, "UNVERIFIED"),
    (1, "1 failed, 3 passed", False, "FAIL"),
    (5, "no tests ran", False, "UNVERIFIED"),
    (2, "Interrupted", False, "UNVERIFIED"),
    (3, "INTERNALERROR", False, "UNVERIFIED"),
    (None, "", True, "UNVERIFIED"),
    (None, "", False, "UNVERIFIED"),
])
def test_h3_outcome_classification(code, output, timed_out, outcome):
    assert hooks.classify_test_run(code, output, timed_out=timed_out)[0] == outcome


@pytest.fixture
def stop_env(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.delenv("GABES_HOOK_SKIP_TESTS", raising=False)
    state = tmp_path / "stop_state.json"
    calls = SimpleNamespace(runs=0, result=(0, b"3 passed", b""), timeout=False)
    monkeypatch.setattr(hooks, "_state_path", lambda: state)
    monkeypatch.setattr(hooks, "changed_python_files", lambda: ["gabes/vapor_cell.py"])
    monkeypatch.setattr(hooks, "related_tests", lambda changed: ["tests/test_vapor_cell.py"])
    monkeypatch.setattr(hooks, "_fingerprint", lambda changed, tests: "same-input")

    def fake_run(cmd, **kwargs):
        calls.runs += 1
        if calls.timeout:
            raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout"))
        code, out, err = calls.result
        return SimpleNamespace(returncode=code, stdout=out, stderr=err)

    monkeypatch.setattr(hooks.subprocess, "run", fake_run)
    return state, calls


def _state(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_h3_verified_is_recorded_and_not_rerun(stop_env):
    state, calls = stop_env
    assert hooks.run_stop({}, "claude") is None
    assert _state(state)["outcome"] == "VERIFIED" and _state(state)["passed"] is True
    assert hooks.run_stop({}, "claude") is None and calls.runs == 1


@pytest.mark.parametrize("result,timeout", [((5, b"no tests ran", b""), False),
                                            ((3, b"", b"INTERNALERROR"), False),
                                            ((0, b"", b""), False), (None, True)])
def test_h3_unverified_never_passes_and_is_not_rerun(stop_env, result, timeout):
    state, calls = stop_env
    calls.result, calls.timeout = result or calls.result, timeout
    assert hooks.run_stop({}, "codex") is None          # does not block the stop
    record = _state(state)
    assert record["outcome"] == "UNVERIFIED" and record["passed"] is False and record["reason"]
    runs = calls.runs
    assert hooks.run_stop({}, "codex") is None and calls.runs == runs   # same input: no rerun


def test_h3_fail_sends_back_once_then_lets_the_agent_explain(stop_env):
    state, calls = stop_env
    calls.result = (1, b"1 failed", b"")
    first = hooks.run_stop({}, "claude")
    assert first and "fail" in first.lower() and _state(state)["outcome"] == "FAIL"
    assert hooks.run_stop({}, "claude") == first and calls.runs == 1
    assert hooks.run_stop({"stop_hook_active": True}, "claude") is None


def test_h3_no_linked_tests_is_not_applicable(stop_env, monkeypatch):
    state, calls = stop_env
    monkeypatch.setattr(hooks, "related_tests", lambda changed: [])
    assert hooks.run_stop({}, "antigravity") is None
    assert calls.runs == 0 and not state.exists()


def test_h3_old_state_records_are_not_read_as_passes(stop_env):
    state, calls = stop_env
    state.write_text(json.dumps({"key": "same-input", "passed": True, "output": None}),
                     encoding="utf-8")
    assert hooks.run_stop({}, "claude") is None and calls.runs == 0
    assert hooks._read_state(state)["outcome"] == "UNVERIFIED"


# XHk closing evidence: retired duplicate judges gone; single decide() path
# delivers identical outcomes across Claude, Codex and Antigravity.

def test_xhk_duplicate_legacy_judges_are_removed():
    # _shell_targets, check_tool and approval_reason are retired; FORCE_PUSH and
    # _quoted_data_only are intentionally retained as the conservative fallback.
    for removed in ("_shell_targets", "check_tool", "approval_reason"):
        assert not hasattr(hooks, removed), removed
    assert hasattr(hooks, "FORCE_PUSH") and hasattr(hooks, "_quoted_data_only")


@pytest.mark.parametrize("agent", ["claude", "codex", "antigravity"])
@pytest.mark.parametrize("command,expected_code,expected_reason", [
    ("if true; then git push -f origin main; fi", "DENY", "DENY_FORCE_PUSH"),
    ("echo $(git push --force origin main)", "DENY", "DENY_FORCE_PUSH"),
    ("echo `git push -f`", "DENY", "DENY_FORCE_PUSH"),
    ("echo '$(git push -f)'", "ALLOW", "ALLOW"),
    ("echo 'never run git push --force'", "ALLOW", "ALLOW"),
    ("git push --force-with-lease origin main", "ALLOW", "ALLOW"),
    ("git push --force \"main", "DENY", "DENY_FORCE_PUSH"),
    ("if true; then git push --force \"main", "DENY", "DENY_FORCE_PUSH"),
    ("bash <<'EOF'\ngit push --force origin main\nEOF", "DENY", "DENY_FORCE_PUSH"),
    ("cat <<'EOF' | bash\ngit push --force origin main\nEOF", "DENY", "DENY_FORCE_PUSH"),
    ("ls -la", "ALLOW", "ALLOW"),
])
def test_xhk_three_client_single_decide_contrast_table(agent, command, expected_code, expected_reason):
    if agent == "antigravity":
        event = {"toolCall": {"name": "run_command", "args": {"CommandLine": command}}}
    else:
        event = {"tool_name": "Bash", "tool_input": {"command": command}}
    name, tool_input = hooks.tool_call(event, agent)
    decision = hooks.decide(name, tool_input)
    assert decision.code == expected_code
    assert decision.reason_code == expected_reason


@pytest.mark.parametrize("agent", ["claude", "codex", "antigravity"])
def test_xhk_three_client_88_force_push_cases_lose_zero_protections(agent):
    """All 88 cases from claude-coord's 20261222-1346 hook_compare.py across 3 clients."""
    P = "git push"
    F = P + " --force origin main"
    f = P + " -f origin main"
    bash_blocked = [
        F, f, P + " origin main -f", P + " origin +main", P + ' "--force" origin main',
        "! " + F, "{ " + F + "; }", "( " + F + " )", "(" + F + ")",
        'eval "' + F + '"', "eval " + F, "timeout 10 " + F, "timeout 10 " + f, "winpty " + F,
        "env -u X " + F, "env A=1 " + F, "sudo -u me " + F, "nice -n 5 " + F, "time -p " + F,
        "nohup " + F + " &", "stdbuf -oL " + F, "setsid " + F, "builtin command " + F, "command " + F,
        "xargs -I{} " + F, "echo main | xargs " + P + " --force origin", "xargs -n 1 " + P + " -f",
        "git.exe push --force origin main", "/usr/bin/" + F, '"C:/Program Files/Git/bin/git.exe" push --force',
        'git -C "a b" push --force', "git -c x=y push -f", "git --no-pager push --force", "git --git-dir=.git push -f",
        "for b in x; do " + F + "; done", "while true; do " + F + "; done", "if true; then " + F + "; fi",
        "case x in x) " + F + ";; esac", "f() { " + F + "; }; f", "function f { " + F + "; }",
        "echo $(" + F + ")", "echo $(echo $(" + F + "))", 'echo "$(' + F + ')"', "echo `" + f + "`",
        "x=$(" + F + ")", "x=$(cd a && " + F + ")", "diff <(" + F + ") b",
        'bash -c "' + F + '"', "bash -lc '" + F + "'", "bash <<'EOF'\n" + F + "\nEOF", "cat <<'EOF' | bash\n" + F + "\nEOF",
        "cd a && " + F, "cd a || " + F, "true; " + F, "true\n" + F, "ssh host '" + F + "'", "ssh host " + F,
        "python -c \"import os; os.system('" + F + "')\"", F + ' "x', "timeout 5 " + F + ' "x', "( " + F + ' "x',
        "GIT_TRACE=1 " + F, "coproc " + F, "trap '" + F + "' EXIT", "git push $FLAGS origin main",
    ]
    bash_allowed = [
        "git push --force-with-lease origin main",
        "git push origin main",
        "git commit -m 'no " + F + "'",
        "echo 'never " + F + "'",
        "grep -n '" + F + "' a.md",
    ]
    ps_blocked = [
        F, "& " + F, "& git push --force", "if ($true) { " + F + " }", "$x = " + F, "try { " + F + " } catch {}",
        "foreach ($b in 1) { " + F + " }", "Start-Process git -ArgumentList 'push --force origin main'",
        "Invoke-Expression '" + F + "'", "iex \"" + F + "\"", "cmd /c " + F, "powershell -Command \"" + F + "\"",
        "Start-Job { " + F + " }", "1 | % { " + F + " }", "$(" + F + ")", "Set-Location a; " + F,
    ]
    ps_allowed = ["Write-Output '" + F + "'", "git push origin main"]

    def run_case(tool, cmd):
        if agent == "antigravity":
            ev = {"toolCall": {"name": "run_command", "args": {"CommandLine": cmd}}}
        else:
            ev = {"tool_name": tool, "tool_input": {"command": cmd}}
        name, inp = hooks.tool_call(ev, agent)
        return hooks.decide(name, inp)

    for cmd in bash_blocked:
        dec = run_case("Bash", cmd)
        assert dec.code in (hooks.DENY, hooks.HOLD), (agent, "Bash", cmd, dec)
    for cmd in bash_allowed:
        dec = run_case("Bash", cmd)
        assert dec.code == hooks.ALLOW, (agent, "Bash", cmd, dec)
    for cmd in ps_blocked:
        dec = run_case("PowerShell", cmd)
        assert dec.code in (hooks.DENY, hooks.HOLD), (agent, "PowerShell", cmd, dec)
    for cmd in ps_allowed:
        dec = run_case("PowerShell", cmd)
        assert dec.code == hooks.ALLOW, (agent, "PowerShell", cmd, dec)


@pytest.mark.parametrize("agent", ["claude", "codex", "antigravity"])
@pytest.mark.parametrize("kind,expected_outcome", [
    ("verified", "VERIFIED"),
    ("fail", "FAIL"),
    ("timeout", "UNVERIFIED"),
    ("exit5", "UNVERIFIED"),
    ("exit3", "UNVERIFIED"),
    ("oserror", "UNVERIFIED"),
])
def test_xhk_three_client_stop_outcomes(stop_env, monkeypatch, agent, kind, expected_outcome):
    state, calls = stop_env

    def fake_run(cmd, **kw):
        calls.runs += 1
        if kind == "timeout":
            raise subprocess.TimeoutExpired(cmd, 540)
        if kind == "oserror":
            raise OSError("pytest missing")
        rc = {"verified": 0, "fail": 1, "exit5": 5, "exit3": 3}[kind]
        out = b"3 passed" if kind == "verified" else b"ok"
        return subprocess.CompletedProcess(cmd, rc, stdout=out, stderr=b"")

    monkeypatch.setattr(hooks.subprocess, "run", fake_run)
    hooks.run_stop({}, agent)
    assert _state(state)["outcome"] == expected_outcome


@pytest.mark.parametrize("agent", ["claude", "codex", "antigravity"])
def test_xhk_three_client_h03_lookup_failure_and_top_level_exception(monkeypatch, capsys, agent):
    monkeypatch.delenv("GABES_HOOK_ALLOW", raising=False)

    def boom(_rel):
        raise OSError("permission denied")

    monkeypatch.setattr(hooks, "_exists_casefold", boom)
    if agent == "antigravity":
        event = {"toolCall": {"name": "edit_file", "args": {"Path": "tests/fixtures/atomic_qrt.py"}}}
    elif agent == "codex":
        event = {"tool_name": "apply_patch", "tool_input": {"command": "*** Update File: tests/fixtures/atomic_qrt.py\n"}}
    else:
        event = {"tool_name": "Edit", "tool_input": {"file_path": "tests/fixtures/atomic_qrt.py"}}
    name, tool_input = hooks.tool_call(event, agent)
    decision = hooks.decide(name, tool_input)
    assert decision.code == hooks.HOLD and decision.reason_code == "H03"

    # Top-level exception path in main() logs the error and returns 0 cleanly without crashing.
    import io

    def crash(*_a, **_kw):
        raise RuntimeError("unexpected hook crash")

    monkeypatch.setattr(hooks, "decide", crash)
    monkeypatch.setattr(sys, "argv", ["agent_hooks.py", "pre-tool", "--agent", agent])
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(json.dumps(event).encode("utf-8"))))
    rc = hooks.main()
    assert rc == 0
    assert "gabes agent hook error ignored: RuntimeError('unexpected hook crash')" in capsys.readouterr().err


def test_xhk_long_single_line_bash_stays_linear_time():
    """Guard against quadratic backtracking in _HEREDOC_PARTS on long lines."""
    cases = [
        "echo " + "a" * 5_000,
        "echo " + "a" * 20_000,
        "echo " + "a" * 80_000,
        'echo "' + "a" * 80_000 + ' << x"',
        "cat > memo.md <<'EOF'\n" + "a" * 80_000 + "\nEOF",
    ]
    for command in cases:
        t0 = time.perf_counter()
        decision = hooks.decide("Bash", {"command": command})
        elapsed_s = time.perf_counter() - t0
        assert decision.code == hooks.ALLOW, (len(command), decision)
        assert elapsed_s < 0.5, f"decide() took {elapsed_s:.3f}s on {len(command)}-byte command"


@pytest.mark.parametrize("agent", ["claude", "codex", "antigravity"])
@pytest.mark.parametrize("command,expected_code,expected_reason", [
    ("GIT push --force origin main", "DENY", "DENY_FORCE_PUSH"),
    ("Git push -f origin main", "DENY", "DENY_FORCE_PUSH"),
    ("bash <<'EOF'\nGIT push --force\nEOF", "DENY", "DENY_FORCE_PUSH"),
    ("cat <<'E' | bash\ngit push --force\nE", "DENY", "DENY_FORCE_PUSH"),
    ("cd a && bash <<'E'\ngit push --force\nE", "DENY", "DENY_FORCE_PUSH"),
    ("echo 'GIT push --force'", "ALLOW", "ALLOW"),
    ("GIT commit -m 'no GIT push --force'", "ALLOW", "ALLOW"),
])
def test_xhk_case_insensitive_git_executable_across_clients(
    agent, command, expected_code, expected_reason
):
    if agent == "antigravity":
        event = {"toolCall": {"name": "run_command", "args": {"CommandLine": command}}}
    else:
        event = {"tool_name": "Bash", "tool_input": {"command": command}}
    name, tool_input = hooks.tool_call(event, agent)
    decision = hooks.decide(name, tool_input)
    assert decision.code == expected_code
    assert decision.reason_code == expected_reason
