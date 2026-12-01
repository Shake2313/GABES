---
name: gabes-lab-blocks
description: Write analysis scripts, pipelines, developer tools or result records in THIS GABES repository using the gabes_lab package - path, hash and git-state helpers, JSON, figures, run folders under runs/, before/after snapshots and publishing results to GABES-archive. Use it before writing a helper without physics (paths, provenance, JSON I/O, figure saving, run records), a reusable analysis that calls gabes, or anything that saves results (분석 스크립트, 파이프라인, 결과 저장, 아카이브 게시).
---

# gabes_lab blocks

User request 2026-11-09: document the consolidated layout and block usage so
agents stop rewriting the same helpers; a guide, not an iron rule. The package
map and every block's API are in `gabes_lab/README.md`; read it first.

## ⟦AI⟧ Rules

- `gabes_lab/blocks/`: helpers without physics - `paths` (repository root),
  `provenance` (hashes, git state, portable paths), `io` (UTF-8 JSON),
  `figures`, `snapshot` (before/after comparison for refactors that keep
  results), `runner` (run folders under `runs/` with a `run.json` record) and
  `publish_to_archive`.
- `gabes_lab/pipelines/`: reusable analyses that call `gabes`.
  `gabes_lab/tools/`: developer tools.
- Look for a block first and import it. If none fits, write the helper in your
  script. When a second caller needs it and it has no physics, move it into
  `blocks`. An analysis the current structure lacks may be built new.
- New results go to `runs/` through `runner`. They leave main only through
  `publish_to_archive`; `tests/test_repo_size_guard.py` keeps main light.
- `gabes` and `gabes_ui` never import `gabes_lab`.
- Run modules from the repository root: `python -m gabes_lab.<area>.<module>`.
