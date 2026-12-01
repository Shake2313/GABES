"""Mirror the shared agent skills into Claude Code's skill folder.

`.agents/skills/` is the source: Codex and Antigravity read it, and it follows
the Agent Skills standard (agentskills.io). Claude Code reads only
`.claude/skills/`, so this tool writes an exact copy there. Symbolic links are
avoided on purpose: the working copy sits on a Google Drive volume on Windows,
where links are not reliable.

    python -m gabes_lab.tools.sync_agent_skills          # write the copy
    python -m gabes_lab.tools.sync_agent_skills --check  # exit 1 if it differs
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / ".agents" / "skills"
MIRROR = ROOT / ".claude" / "skills"
SKIP_PARTS = {"__pycache__"}


def _files(base: Path) -> dict[str, bytes]:
    if not base.is_dir():
        return {}
    out = {}
    for path in sorted(base.rglob("*")):
        rel = path.relative_to(base)
        if path.is_file() and not SKIP_PARTS.intersection(rel.parts):
            out[rel.as_posix()] = path.read_bytes()
    return out


def differences(source: Path = SOURCE, mirror: Path = MIRROR) -> list[str]:
    """Relative paths that are missing, extra or different in the mirror."""
    src, dst = _files(source), _files(mirror)
    return sorted(p for p in set(src) | set(dst) if src.get(p) != dst.get(p))


def sync(source: Path = SOURCE, mirror: Path = MIRROR) -> list[str]:
    changed = differences(source, mirror)
    if mirror.exists():
        shutil.rmtree(mirror)
    shutil.copytree(source, mirror, ignore=shutil.ignore_patterns(*SKIP_PARTS))
    return changed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="report differences, change nothing")
    args = parser.parse_args(argv)
    if args.check:
        diff = differences()
        for path in diff:
            print(f"differs: {path}")
        if diff:
            print("Run: python -m gabes_lab.tools.sync_agent_skills")
        return 1 if diff else 0
    for path in sync():
        print(f"synced: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
