"""Shared lifecycle hooks for the coding agents in this repository.

One script serves Claude Code (`.claude/settings.json`), Codex
(`.codex/hooks.json`) and Antigravity (`.agents/hooks.json`). Only the event
reading and the reply format differ per agent; the rules are the same.

    python gabes_lab/tools/agent_hooks.py pre-tool --agent claude|codex|antigravity
    python gabes_lab/tools/agent_hooks.py stop     --agent claude|codex|antigravity

pre-tool blocks, before the tool runs (user decision 2026-12-01):
  * edits to the FWM compatibility baseline and to existing byte copies in
    tests/fixtures/ (value changes need a recorded user decision, AGENTS.md ->
    Unified engine);
  * `git push --force` / `-f` / `+ref` (`--force-with-lease` stays allowed);
  * PowerShell text writes whose text carries non-ASCII characters (CP949,
    AGENTS.md -> Text encoding). Path segments of the repository and home
    folder are ignored, since the repository path itself is non-ASCII.
pre-tool asks the user before running tests/capture_baseline.py: the agent's
own approval prompt is the user's approval of that capture (user decision
2026-12-01). Codex hooks cannot ask, so Codex keeps the block.
stop runs the tests related to the changed Python files and sends the agent
back with the failure output when they fail.

Escapes for the user, set in their own environment:
  GABES_HOOK_ALLOW=protected   allow the baseline/fixture/force-push guard
  GABES_HOOK_SKIP_TESTS=1      skip the stop-time tests

Standard library only: hooks run before any environment is checked, and gabes /
gabes_ui must not depend on this file.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import posixpath
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AGENTS = ("claude", "codex", "antigravity")

PROTECTED_FILES = ("tests/baseline_focused.npz", "tests/baseline_focused_manifest.json")
FIXTURE_DIR = "tests/fixtures/"

WRITE_TOOLS = {
    "Edit", "Write", "MultiEdit", "NotebookEdit",              # Claude Code
    "apply_patch",                                              # Codex
    "write_file", "edit_file", "write_to_file", "replace_file_content",  # Antigravity
}
SHELL_TOOLS = {"Bash", "PowerShell", "shell", "exec_command", "local_shell", "run_command"}
PATH_KEYS = ("file_path", "notebook_path", "path", "Path", "TargetFile", "AbsolutePath")

BASELINE_RUN = re.compile(r"\bpython[\w.]*\b[^\n;&|]*\bcapture_baseline(?:\.py)?\b", re.I)
FORCE_PUSH = re.compile(
    r"\b(?i:git)\b[^\n;&|]*\bpush\b[^\n;&|]*?(\s--force(?![-\w])|\s-[a-zA-Z]*f[a-zA-Z]*\b|\s\+[^\s]+)")
PS_TEXT_WRITE = re.compile(
    r"\b(Set-Content|Add-Content|Out-File|New-Item)\b|\[(System\.)?IO\.File\]::(Write|Append)", re.I)
PS_REDIRECT = re.compile(r"(?<![<>=-])>{1,2}(?!&)")
POWERSHELL_HEAD = re.compile(r"^\s*(&\s*)?[\"']?(powershell|pwsh)(\.exe)?\b", re.I)
NON_ASCII = re.compile(r"[^\x00-\x7f]")


# ---------------------------------------------------------------- events

def read_event(stream=None) -> dict:
    raw = (stream or sys.stdin.buffer).read()
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="replace")
    try:
        event = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        event = {}
    return event if isinstance(event, dict) else {}


def tool_call(event: dict, agent: str) -> tuple[str, dict]:
    if agent == "antigravity":
        call = event.get("toolCall") or {}
        return str(call.get("name", "")), dict(call.get("args") or {})
    return str(event.get("tool_name", "")), dict(event.get("tool_input") or {})


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)


def _command_text(tool_input: dict) -> str:
    for key in ("command", "CommandLine", "cmd"):
        value = tool_input.get(key)
        if isinstance(value, str):
            return value
        if isinstance(value, list):
            return " ".join(map(str, value))
    return "\n".join(_strings(tool_input))


def _relative(path: str, cwd: str | None = None) -> str:
    """Repository-relative POSIX path of a tool target (H1).

    Backslashes, ``./``, repeated slashes and ``..`` are normalised. A relative
    path is taken from the event's working folder when one is given (an
    Antigravity hook runs from ``.agents``); otherwise from the repository root.
    Paths outside the repository are returned as given (never protected).
    """
    text = path.replace("\\", "/")
    try:
        candidate = Path(text)
        if not candidate.is_absolute() and cwd:
            base = Path(str(cwd).replace("\\", "/"))
            if base.is_absolute():
                candidate = base / candidate
        if candidate.is_absolute():
            resolved = Path(os.path.normpath(str(candidate)))
            root = Path(os.path.normpath(str(ROOT.resolve())))
            try:
                text = resolved.relative_to(root).as_posix()
            except ValueError:
                folded = str(resolved).replace("\\", "/").casefold()
                prefix = str(root).replace("\\", "/").casefold().rstrip("/") + "/"
                text = (str(resolved).replace("\\", "/")[len(prefix):]
                        if folded.startswith(prefix) else resolved.as_posix())
    except (ValueError, OSError):
        pass
    text = posixpath.normpath(text) if text else text
    return "" if text == "." else text


ACTION_KINDS = ("write", "shell", "other")


def action_kind(name: str) -> str:
    """One action kind for the tool aliases of the three clients."""
    if name in WRITE_TOOLS:
        return "write"
    if name in SHELL_TOOLS:
        return "shell"
    return "other"


def _exists_casefold(rel: str) -> bool:
    """Does ``rel`` exist under ROOT, matching each segment without case (Windows)."""
    current = ROOT
    for part in [p for p in rel.split("/") if p]:
        exact = current / part
        if not current.is_dir():
            return False
        if exact.exists():
            current = exact
            continue
        match = next((c for c in current.iterdir() if c.name.casefold() == part.casefold()), None)
        if match is None:
            return False
        current = match
    return current != ROOT


def _protected_under(rel: str) -> list[str]:
    """Protected files inside a folder target (parent scope), for removals and moves."""
    folded = rel.casefold().rstrip("/")
    prefix = "" if folded in ("", ".") else folded + "/"
    found = [path for path in PROTECTED_FILES if path.casefold().startswith(prefix)]
    fixtures = ROOT / FIXTURE_DIR
    if FIXTURE_DIR.casefold().startswith(prefix) or prefix.startswith(FIXTURE_DIR.casefold()):
        # An I/O error here propagates: the caller turns it into HOLD H03.
        for item in fixtures.rglob("*"):
            path = item.relative_to(ROOT).as_posix()
            if (item.is_file() and path != FIXTURE_DIR + "README.md"
                    and path.casefold().startswith(prefix)):
                found.append(path)
    return found


def _write_targets(name: str, tool_input: dict, cwd: str | None = None) -> list[tuple[str, bool]]:
    """(repository-relative path, adds a new file) for each file a write touches."""
    targets = []
    for key in PATH_KEYS:
        value = tool_input.get(key)
        if isinstance(value, str) and value:
            targets.append((_relative(value, cwd), False))
    if name == "apply_patch" or not targets:
        for text in _strings(tool_input):
            for verb, path in re.findall(r"^\*\*\* (Add|Update|Delete) File: (.+)$", text, re.M):
                targets.append((_relative(path.strip(), cwd), verb == "Add"))
            for path in re.findall(r"^\*\*\* Move to: (.+)$", text, re.M):
                targets.append((_relative(path.strip(), cwd), False))
    return targets


# ---------------------------------------------------------------- rules

def _protected(rel: str, adds: bool) -> bool:
    """Baseline files, or an existing fixture other than its README (case-insensitive)."""
    folded = rel.casefold()
    if folded in {path.casefold() for path in PROTECTED_FILES}:
        return True
    if folded.startswith(FIXTURE_DIR.casefold()) and folded != (FIXTURE_DIR + "README.md").casefold():
        return not adds and _exists_casefold(rel)
    return False


def _strip_known_paths(command: str, cwd: str | None) -> str:
    segments = set()
    for base in (ROOT, Path.home(), Path(cwd) if cwd else None):
        if base is None:
            continue
        segments.update(part for part in base.parts if NON_ASCII.search(part))
    for part in sorted(segments, key=len, reverse=True):
        command = command.replace(part, "")
    return command


_HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1[^\n]*\n.*?^\s*\2\s*$", re.S | re.M)
_HEREDOC_PARTS = re.compile(
    r"^(?P<head>[^\n]*?)<<-?\s*(['\"]?)(?P<tag>\w+)\2(?P<tail>[^\n]*)\n(?P<body>.*?)^\s*(?P=tag)\s*$",
    re.S | re.M,
)
_SHELL_TARGET = re.compile(r"\b(bash|sh|zsh|dash|pwsh|powershell)(\.exe)?\b", re.I)


def _strip_heredocs(command: str) -> str:
    """Drop bash here-document bodies: their text is data, not commands."""
    if "<<" not in command:
        return command
    return _HEREDOC.sub("<<heredoc", command)


def _shell_heredoc_bodies(command: str) -> list[str]:
    """Return bodies of heredocs executed directly by or piped into a shell.

    Known limit: scripts written to a file via a non-shell heredoc (for
    example ``tee a.sh <<'E' ... E; bash a.sh``) are not statically traced to
    subsequent execution.
    """
    if "<<" not in command:
        return []
    bodies = []
    for match in _HEREDOC_PARTS.finditer(command):
        head, tail = match.group("head"), match.group("tail")
        head_words = _segment_words(_SEGMENT.split(head)[-1])
        head_is_shell = bool(
            head_words and head_words[0].lower().rsplit("/", 1)[-1] in _SHELLS
        )
        tail_is_shell = bool(re.search(r"\|\s*" + _SHELL_TARGET.pattern, tail, re.I))
        if head_is_shell or tail_is_shell:
            bodies.append(match.group("body"))
    return bodies


_SEGMENT = re.compile(r"[\n;&|]+")
_REMOVERS = {"rm", "del", "remove-item", "mv", "move-item", "set-content", "add-content",
             "out-file", "rmdir", "unlink", "truncate"}
_COPIERS = {"cp", "copy-item"}
_GIT_WRITERS = {"rm", "mv", "checkout", "restore"}
_GIT_OPTION_WITH_VALUE = {"-C", "-c", "--git-dir", "--work-tree"}


def _shell_target_scopes(text: str) -> list[tuple[str, bool]]:
    """(path, folder scope applies) for each shell target.

    Folder scope (H1) applies to paths that a command removes or moves away
    (rm, del, mv sources, git rm, git mv sources): naming a folder there touches
    every file inside it. A copy or redirect destination and a
    move destination only add files and keep the file-level rule.
    """
    targets = []
    for segment in _SEGMENT.split(text.replace("\\", "/")):
        targets += [(path, False) for path in
                    re.findall(r">{1,2}\s*[\"']?([^\s\"';&|>]+)", segment)]
        words = [w.strip("\"'") for w in re.sub(r">{1,2}\s*\S+", " ", segment).split()]
        while words and ("=" in words[0] or words[0] in {"sudo", "command", "&"}):
            words.pop(0)
        if not words:
            continue
        verb = words[0].lower()
        if verb == "git":
            rest, i = [], 1
            while i < len(words):
                if words[i] in _GIT_OPTION_WITH_VALUE:
                    i += 2
                    continue
                rest.append(words[i])
                i += 1
            rest = [w for w in rest if not w.startswith("-")]
            if rest and rest[0] in _GIT_WRITERS:
                # A checkout/restore returns committed bytes; only rm and mv sources
                # take folder scope.
                scoped = (rest[1:-1] if rest[0] == "mv" else rest[1:] if rest[0] == "rm"
                          else [])
                targets += [(w, w in scoped) for w in rest[1:]]
            continue
        args = [w for w in words[1:] if not w.startswith("-")]
        if verb in _REMOVERS:
            sources = args[:-1] if verb in ("mv", "move-item") else args
            targets += [(w, w in sources) for w in args]
        elif verb in _COPIERS and args:
            targets.append((args[-1], False))
    return targets


def _is_powershell(name: str, command: str) -> bool:
    return name == "PowerShell" or bool(POWERSHELL_HEAD.search(command))


# ---------------------------------------------------------------- decisions (H2)

DENY, REQUEST_APPROVAL, RETRY_UTF8, ALLOW, HOLD = (
    "DENY", "REQUEST_APPROVAL", "RETRY_UTF8", "ALLOW", "HOLD")
HOLD_CODES = ("H01", "H02", "H03")

_MSG_PROTECTED_WRITE = ("{target} is a sealed record or the FWM compatibility baseline. "
                        "Changing it is a value change that needs a user decision recorded in "
                        "docs/checklist.json (AGENTS.md -> Unified engine). Ask the user; they "
                        "can run it themselves or set GABES_HOOK_ALLOW=protected.")
_MSG_PROTECTED_SHELL = ("This command may change the FWM baseline or a sealed test fixture "
                        "({target}). Ask the user first (AGENTS.md -> Unified engine).")
_MSG_FORCE_PUSH = ("Force push rewrites shared history and cannot be undone here. "
                   "Ask the user; --force-with-lease is allowed.")
_MSG_UTF8 = ("PowerShell writes CP949 here and breaks non-ASCII text. Write the text "
             "with Python and encoding='utf-8' instead (AGENTS.md -> Text encoding).")
_MSG_CAPTURE = ("tests/capture_baseline.py rewrites the FWM compatibility baseline. Approve "
                "only for a value change the user has decided; record the decision in "
                "docs/checklist.json and commit the new baseline with that change.")
_HOLD_TEXT = {
    "H01": ("HOLD H01: the write's target is missing, damaged or relative without a base, "
            "so the protected-path check cannot be decided. Missing: {missing}. Send the call "
            "again with the target path (or an absolute working folder); it is decided again."),
    "H02": ("HOLD H02: this git push cannot be read for a forced update ({missing}). "
            "Send it again with the options and refspec written out; it is decided again."),
    "H03": ("HOLD H03: the protection lookup for {target} failed ({missing}). Only that "
            "lookup is retried when the call is sent again."),
}


class Decision:
    """One structured hook decision: result, reason code, target, missing information."""

    __slots__ = ("code", "reason_code", "message", "target", "missing")

    def __init__(self, code, reason_code, message=None, target=None, missing=None):
        self.code, self.reason_code, self.message = code, reason_code, message
        self.target, self.missing = target, missing

    def as_dict(self):
        return {key: getattr(self, key) for key in self.__slots__}

    def __repr__(self):
        return f"Decision({self.code}, {self.reason_code}, target={self.target!r})"


class _LookupFailure(Exception):
    def __init__(self, target, detail):
        super().__init__(detail)
        self.target, self.detail = target, detail


def _checked_protected(rel: str, adds: bool) -> bool:
    try:
        return _protected(rel, adds)
    except OSError as exc:
        raise _LookupFailure(rel, f"{type(exc).__name__}: {exc}") from exc


_SHELLS = {"bash", "sh", "zsh", "dash", "pwsh", "powershell", "pwsh.exe", "powershell.exe",
           "cmd", "cmd.exe"}
_WRAPPERS = {"sudo", "command", "env", "time", "nice", "nohup", "exec", "xargs", "&"}
_DATA_VERBS = {"echo", "printf", "grep", "rg", "findstr", "select-string", "write-output",
               "write-host"}
_CONTROL_PREFIXES = {"if", "then", "do", "else", "elif", "while", "until"}
_SUBSHELL = re.compile(r"\$\(([^()]*)\)|`([^`]*)`")
_EXPANSION = re.compile(r"\$|`")


def _strip_single_quoted(text: str) -> str:
    """Drop single-quoted regions where bash performs no command substitution."""
    out = []
    i = 0
    in_double = False
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            out.append(text[i:i + 2])
            i += 2
            continue
        if ch == '"' :
            in_double = not in_double
            out.append(ch)
            i += 1
            continue
        if ch == "'" and not in_double:
            end = text.find("'", i + 1)
            if end == -1:
                break
            i = end + 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _segment_words(segment: str) -> list[str] | None:
    try:
        import shlex
        words = shlex.split(segment, posix=True)
    except ValueError:
        return None  # unbalanced quotes: the arguments cannot be read
    while words and ("=" in words[0].split("/")[0] and not words[0].startswith("-")
                     or words[0].lower() in _WRAPPERS
                     or words[0].lower() in _CONTROL_PREFIXES):
        words.pop(0)
    return words


def _git_push_calls(text: str, depth: int = 0):
    """Yield (args or None, raw segment) for each real git push invocation.

    A shell called with -c / -Command, and unquoted/double-quoted command
    substitutions ``$(...)`` / backticks, are read recursively. Words inside a
    quoted argument of another command are data, not a call. ``None`` args
    mean the segment's quoting could not be read.
    """
    for segment in _SEGMENT.split(text):
        if not re.search(r"\bgit\b", segment, re.I) or not re.search(r"\bpush\b", segment):
            continue
        if depth < 3:
            active = _strip_single_quoted(segment)
            for match in _SUBSHELL.finditer(active):
                inner = match.group(1) if match.group(1) is not None else match.group(2)
                if re.search(r"\bgit\b", inner, re.I) and re.search(r"\bpush\b", inner):
                    yield from _git_push_calls(inner, depth + 1)
        words = _segment_words(segment)
        if words is None:
            if re.match(
                r"\s*((if|then|do|else|elif|while|until)\s+)*(\w+=\S*\s+)*(sudo\s+)?git\b",
                segment,
                re.I,
            ):
                yield None, segment
            continue
        if not words:
            continue
        verb = words[0].lower().rsplit("/", 1)[-1]
        if verb in _SHELLS and depth < 3:
            for i, word in enumerate(words[1:-1], start=1):
                if word.lower() in ("-c", "-command", "/c"):
                    yield from _git_push_calls(words[i + 1], depth + 1)
                    break
            continue
        if verb != "git":
            continue
        rest, i = [], 1
        while i < len(words):
            if words[i] in _GIT_OPTION_WITH_VALUE:
                i += 2
                continue
            rest.append(words[i])
            i += 1
        if rest and rest[0] == "push":
            yield rest[1:], segment


def _is_force(args) -> bool:
    for arg in args:
        if arg == "--force" or arg.startswith("--force=") or arg == "--force-if-includes":
            if arg == "--force-if-includes":
                continue
            return True
        if re.fullmatch(r"-[a-zA-Z]*f[a-zA-Z]*", arg):
            return True
        if arg.startswith("+") and len(arg) > 1:
            return True
    return False


def _quoted_data_only(shell_text: str) -> bool:
    """Every segment that mentions git push is a data command (echo, grep, ...)."""
    found = False
    for segment in _SEGMENT.split(shell_text):
        if not (re.search(r"\bgit\b", segment, re.I) and re.search(r"\bpush\b", segment)):
            continue
        found = True
        words = _segment_words(segment)
        if not words:
            return False
        verb = words[0].lower()
        if verb in _DATA_VERBS:
            continue
        if verb == "git":
            # A git subcommand other than push (commit -m, tag -m, log --grep):
            # the push words sit inside one of its arguments.
            rest = [w for w in words[1:] if not w.startswith("-")]
            if rest and rest[0] != "push":
                continue
        return False
    return found


def decide(name: str, tool_input: dict, cwd: str | None = None) -> Decision:
    """The B14 decision for one tool call (H2).

    Order: confirmed protection violations (DENY); then the baseline capture
    approval (REQUEST_APPROVAL) and the PowerShell UTF-8 retry (RETRY_UTF8);
    then only the defined holds H01 -> H02 -> H03; otherwise ALLOW. An ALLOW
    grants no permission of its own.
    """
    allow_protected = os.environ.get("GABES_HOOK_ALLOW", "") == "protected"
    holds = []
    try:
        return _decide(name, tool_input, cwd, allow_protected, holds)
    except _LookupFailure as failure:
        holds.append(Decision(HOLD, "H03", None, failure.target, failure.detail))
    holds.sort(key=lambda d: HOLD_CODES.index(d.reason_code))
    hold = holds[0]
    hold.message = _HOLD_TEXT[hold.reason_code].format(target=hold.target, missing=hold.missing)
    return hold


def _decide(name, tool_input, cwd, allow_protected, holds):
    kind = action_kind(name)
    if kind == "write" and not allow_protected:
        targets = _write_targets(name, tool_input, cwd)
        for rel, adds in targets:
            try:
                hit = _checked_protected(rel, adds)
            except _LookupFailure as failure:
                holds.append(Decision(HOLD, "H03", None, failure.target, failure.detail))
                continue
            if hit:
                return Decision(DENY, "DENY_PROTECTED_WRITE",
                                _MSG_PROTECTED_WRITE.format(target=rel), rel)
        if not targets:
            holds.append(Decision(HOLD, "H01", None, None,
                                  "no target path in " + (", ".join(PATH_KEYS)
                                                          if name != "apply_patch"
                                                          else "the patch's File lines")))
        elif cwd and not Path(str(cwd).replace("\\", "/")).is_absolute():
            for key in PATH_KEYS:
                value = tool_input.get(key)
                if (isinstance(value, str) and not Path(value.replace("\\", "/")).is_absolute()
                        and re.search(r"baseline_focused|fixtures", value, re.I)):
                    holds.append(Decision(HOLD, "H01", None, value,
                                          f"absolute working folder (event cwd {cwd!r})"))
    if kind == "shell":
        command = _command_text(tool_input)
        if command:
            powershell = _is_powershell(name, command)
            shell_text = command if powershell else _strip_heredocs(command)
            if not allow_protected:
                for path, scoped in _shell_target_scopes(shell_text):
                    rel = _relative(path, cwd)
                    try:
                        hit = ("baseline_focused" in rel.casefold() or _protected(rel, adds=False)
                               or (scoped and _protected_under(rel)))
                    except OSError as exc:
                        holds.append(Decision(HOLD, "H03", None, rel,
                                              f"{type(exc).__name__}: {exc}"))
                        continue
                    if hit:
                        return Decision(DENY, "DENY_PROTECTED_SHELL",
                                        _MSG_PROTECTED_SHELL.format(target=rel), rel)
                push_texts = [shell_text]
                if not powershell:
                    push_texts.extend(_shell_heredoc_bodies(command))
                for push_text in push_texts:
                    calls = list(_git_push_calls(push_text))
                    for args, segment in calls:
                        if args is not None and _is_force(args):
                            return Decision(DENY, "DENY_FORCE_PUSH", _MSG_FORCE_PUSH, "git push")
                    if FORCE_PUSH.search(push_text) and not _quoted_data_only(push_text) and not any(
                            args is not None for args, _ in calls):
                        # Conservative fallback: a force flag beside git push that is
                        # neither a readable call nor plain quoted data stays blocked.
                        return Decision(DENY, "DENY_FORCE_PUSH", _MSG_FORCE_PUSH, "git push")
                    for args, segment in calls:
                        if args is None:
                            holds.append(Decision(HOLD, "H02", None, "git push",
                                                  "unbalanced quotes or a truncated command"))
                        elif any(_EXPANSION.search(arg) for arg in args) or segment.rstrip().endswith("\\"):
                            holds.append(Decision(HOLD, "H02", None, "git push",
                                                  "unresolved expansion in the options or refspec"))
                if BASELINE_RUN.search(shell_text):
                    return Decision(REQUEST_APPROVAL, "REQUEST_BASELINE_CAPTURE", _MSG_CAPTURE,
                                    "tests/capture_baseline.py")
            if powershell:
                writes = PS_TEXT_WRITE.search(command) or PS_REDIRECT.search(command)
                if writes and NON_ASCII.search(_strip_known_paths(command, cwd)):
                    return Decision(RETRY_UTF8, "RETRY_UTF8_POWERSHELL", _MSG_UTF8)
    if holds:
        holds.sort(key=lambda d: HOLD_CODES.index(d.reason_code))
        hold = holds[0]
        hold.message = _HOLD_TEXT[hold.reason_code].format(target=hold.target, missing=hold.missing)
        return hold
    return Decision(ALLOW, "ALLOW")


# ---------------------------------------------------------------- stop

SOURCE_DIRS = ("gabes/", "gabes_ui/", "gabes_lab/", "sabes/")


def changed_python_files() -> list[str]:
    out = subprocess.run(
        ["git", "-c", "core.quotepath=false", "status", "--porcelain=v1", "-z",
         "--untracked-files=all"],
        cwd=ROOT, capture_output=True, check=False).stdout.decode("utf-8", "replace")
    files, entries = [], out.split("\0")
    i = 0
    while i < len(entries):
        entry = entries[i]
        i += 1
        if len(entry) < 4:
            continue
        status, path = entry[:2], entry[3:]
        if status[0] in "RC":
            i += 1  # skip the rename source
        if path.endswith(".py") and "D" not in status and (ROOT / path).exists():
            files.append(path)
    return sorted(set(files))


def related_tests(changed: list[str], limit: int = 12) -> list[str]:
    tests_dir = ROOT / "tests"
    all_tests = sorted(p for p in tests_dir.glob("test_*.py"))
    direct, by_name, by_import = set(), set(), set()
    texts: dict[Path, str] = {}
    for rel in changed:
        if rel.startswith("tests/") and Path(rel).name.startswith("test_"):
            direct.add(rel)
            continue
        if not (rel.startswith(SOURCE_DIRS) or rel == "streamlit_app.py"):
            continue
        stem = Path(rel).stem
        if stem == "__init__":
            stem = Path(rel).parent.name
            module = Path(rel).parent.as_posix().replace("/", ".")
        else:
            module = rel[:-3].replace("/", ".")
        package, _, leaf = module.rpartition(".")
        pattern = re.compile(
            rf"\b{re.escape(module)}\b|from\s+{re.escape(package)}\s+import\s+[^\n]*\b{re.escape(leaf)}\b"
            if package else rf"\bimport\s+{re.escape(module)}\b|from\s+{re.escape(module)}\b")
        for test in all_tests:
            name = test.stem[len("test_"):]
            if name == stem or name.startswith(stem + "_"):
                by_name.add(test.relative_to(ROOT).as_posix())
            text = texts.setdefault(test, test.read_text(encoding="utf-8", errors="replace"))
            if pattern.search(text):
                by_import.add(test.relative_to(ROOT).as_posix())
    chosen = sorted(direct | by_name)
    extra = sorted(by_import - set(chosen))
    if len(chosen) + len(extra) <= limit:
        chosen += extra
    return chosen


def _state_path() -> Path:
    out = subprocess.run(["git", "rev-parse", "--git-path", "gabes_agent_hooks"], cwd=ROOT,
                         capture_output=True, check=False).stdout.decode("utf-8", "replace").strip()
    base = (ROOT / out) if out else ROOT / ".git" / "gabes_agent_hooks"
    return base / "stop_state.json"


def _fingerprint(changed: list[str], tests: list[str]) -> str:
    digest = hashlib.sha256()
    for rel in sorted(set(changed) | set(tests)):
        digest.update(rel.encode("utf-8"))
        path = ROOT / rel
        digest.update(path.read_bytes() if path.exists() else b"<missing>")
    return digest.hexdigest()


# H3: test outcomes are kept apart; only VERIFIED is a pass.
VERIFIED, FAIL, NOT_APPLICABLE, UNVERIFIED = "VERIFIED", "FAIL", "N/A", "UNVERIFIED"
TEST_TIMEOUT_S = 540
_PYTEST_EXIT = {2: "interrupted (pytest exit 2)", 3: "internal error (pytest exit 3)",
                4: "usage error (pytest exit 4)", 5: "no tests collected (pytest exit 5)"}


def classify_test_run(returncode, output, *, timed_out=False):
    """(outcome, reason) of one pytest run. Exit 5, timeouts and errors are UNVERIFIED."""
    if timed_out:
        return UNVERIFIED, f"timed out after {TEST_TIMEOUT_S} s"
    if returncode == 0:
        if re.search(r"\b\d+ passed\b", output or ""):
            return VERIFIED, "pytest exit 0 with passed tests"
        return UNVERIFIED, "pytest exit 0 without a passed count (result missing)"
    if returncode == 1:
        return FAIL, "pytest exit 1 (test failures)"
    if returncode in _PYTEST_EXIT:
        return UNVERIFIED, _PYTEST_EXIT[returncode]
    return UNVERIFIED, f"unexpected exit {returncode!r}"


def _read_state(state_file):
    try:
        state = json.loads(state_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if isinstance(state, dict) and "outcome" not in state and "passed" in state:
        # Records written before H3: a pass was exit 0 or 5; keep only an explicit failure.
        state = dict(state, outcome=FAIL if not state["passed"] else UNVERIFIED,
                     reason="recorded before outcome separation")
    return state if isinstance(state, dict) else {}


def run_stop(event: dict, agent: str) -> str | None:
    """Return failing-test output to send the agent back, or None to let it stop.

    Outcomes (H3): VERIFIED (collected, exit 0, tests passed), FAIL (real test
    failures: the agent is sent back), N/A (no related tests; counted nowhere)
    and UNVERIFIED (timeout, nothing collected, internal error, interruption
    or missing result). UNVERIFIED never counts as a pass, does not block the
    stop, and is not run again automatically for the same input.
    """
    if os.environ.get("GABES_HOOK_SKIP_TESTS") == "1":
        return None
    changed = changed_python_files()
    tests = related_tests(changed)
    if not tests:
        return None  # N/A: no linked tests; nothing recorded as passed
    key = _fingerprint(changed, tests)
    state_file = _state_path()
    state = _read_state(state_file)
    again = bool(event.get("stop_hook_active") or event.get("continuationActive"))
    if state.get("key") == key:
        outcome = state.get("outcome")
        if outcome in (VERIFIED, UNVERIFIED) or again:
            return None  # same input: no repeated run; an unverified result stays unverified
        return state.get("output")
    cmd = [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *tests]
    if len(tests) > 1 and importlib.util.find_spec("xdist") is not None:
        cmd[4:4] = ["-n", "4", "--dist", "loadgroup"]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    timed_out, returncode, text = False, None, ""
    try:
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, timeout=TEST_TIMEOUT_S, env=env)
        if proc.returncode == 3 and "-n" in cmd:
            # pytest-xdist cannot start its workers under some shells (Git Bash):
            # an internal error, not a test failure. Run in one process instead.
            del cmd[4:8]
            proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, timeout=TEST_TIMEOUT_S,
                                  env=env)
        returncode = proc.returncode
        text = (proc.stdout + proc.stderr).decode("utf-8", "replace")
    except subprocess.TimeoutExpired:
        timed_out = True
    except OSError as exc:
        text = f"could not start pytest: {exc!r}"
    outcome, reason = classify_test_run(returncode, text, timed_out=timed_out)
    tail = "\n".join(text.strip().splitlines()[-60:])
    output = None if outcome != FAIL else (
        f"Tests related to the changed Python files fail ({' '.join(tests)}):\n{tail}\n"
        "Fix them, or tell the user why the failure is unrelated to this work "
        "(another session's changes share this worktree).")
    try:
        state_file.parent.mkdir(parents=True, exist_ok=True)
        state_file.write_text(json.dumps({
            "key": key, "outcome": outcome, "reason": reason, "tests": tests,
            "passed": outcome == VERIFIED, "output": output}), encoding="utf-8")
    except OSError:
        pass
    return output


# ---------------------------------------------------------------- replies

def reply(event_name: str, agent: str, reason: str | None, ask: str | None = None) -> int:
    """Write the agent-specific reply and return the exit code."""
    if ask and not reason:
        if agent == "claude":
            sys.stdout.write(json.dumps({"hookSpecificOutput": {
                "hookEventName": "PreToolUse", "permissionDecision": "ask",
                "permissionDecisionReason": ask}}))
            return 0
        if agent == "antigravity":
            sys.stdout.write(json.dumps({"decision": "ask", "reason": ask}))
            return 0
        reason = ask + " Codex hooks cannot ask: ask the user in chat to run it."
    if agent == "antigravity":
        if event_name == "stop":
            body = {"decision": "continue", "reason": reason} if reason else {"decision": "stop"}
        else:
            body = {"decision": "deny", "reason": reason} if reason else {"decision": "allow"}
        sys.stdout.write(json.dumps(body))
        return 0
    if reason:
        sys.stderr.write(reason + "\n")
        return 2
    if agent == "codex" and event_name == "stop":
        sys.stdout.write("{}")  # Codex requires JSON from Stop on exit 0
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GABES agent hooks")
    parser.add_argument("event", choices=("pre-tool", "stop"))
    parser.add_argument("--agent", choices=AGENTS, required=True)
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    event = read_event()
    ask = None
    try:
        if args.event == "pre-tool":
            name, tool_input = tool_call(event, args.agent)
            decision = decide(name, tool_input, event.get("cwd"))
            reason = (f"[{decision.reason_code}] {decision.message}"
                      if decision.code in (DENY, RETRY_UTF8, HOLD) else None)
            ask = decision.message if decision.code == REQUEST_APPROVAL else None
        else:
            reason = run_stop(event, args.agent)
    except Exception as exc:  # a broken hook must not block work
        sys.stderr.write(f"gabes agent hook error ignored: {exc!r}\n")
        reason = None
    return reply(args.event, args.agent, reason, ask)


if __name__ == "__main__":
    sys.exit(main())
