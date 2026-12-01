---
name: gabes-validation
description: Choose and report the checks for a change in THIS GABES repository - which pytest files to run, when the full suite is required, when a run can be reused, and what to tell the GABES-archive. Use it before committing or claiming a change is done, when deciding whether a full-suite run is needed, or when a test or the agent stop hook fails (검증 범위, 테스트 선택, 전체 테스트 필요 여부, 회귀 테스트).
---

# GABES change-scoped validation

User policy (AGENTS.md → Validation): reduce costly regression runs for minor
patches, omit unrelated Grand Challenge checks, and consolidate validation
across development turns.

## ⟦AI⟧ Commands

- One file: `python -m pytest -q tests/test_<area>.py`
- Several files or the full suite (user decision 2026-11-27):
  `python -m pytest -q -n 4 --dist loadgroup --durations=20 [files]`
- Benchmarks and timing: one process, no `-n`.
- FWM compatibility baseline: `tests/test_regression.py` pins
  `tests/baseline_focused.npz`. It is not needed for every patch.

The stop hook (`gabes_lab/tools/agent_hooks.py stop`) already runs the tests
whose names or imports match the changed Python files. It does not replace the
choice below; it is the floor.

## ⟦AI⟧ Choosing the scope

- Choose checks from the changed behavior and its callers and shared
  dependencies, not the chat title or the folder holding the work log. State
  the scope briefly.
- Documentation, comments, labels and styling without behavior changes: link,
  content or render checks only.
- Localized behavior changes: focused tests for that behavior and the
  integrations it affects. A minor patch may be committed with those.
- Full suite once, after edits and review fixes settle, for: broad shared-engine
  changes, cross-scheme numerical changes, test-discovery or dependency changes
  with broad impact, an unresolved cross-cutting regression, or an explicit
  full-validation or release request. A commit alone does not require it.
- Reuse a passed run while the relevant code, tests, data and environment are
  unchanged. Later localized edits need only their own checks unless they
  invalidate the broader result. Do not restart a long run for unrelated prose.

## ⟦AI⟧ Grand Challenge

GC suites, audits and research campaigns run in `GABES-archive` against its
pinned engine. When a main change touches shared solvers or other engine code
that GC uses, say so in the handoff: the archive bumps its pin and runs its
affected GC checks. Main does not run them.

## ⟦AI⟧ Reporting

Report commands, outcomes and intentional omissions briefly. Focused success is
not a full-suite pass. Record deferred required validation in
`docs/checklist.json` before handoff.
