# AGENTS.md

Instructions for every coding agent in this repository: Claude Code, Codex and
Antigravity. This file is the single source; `CLAUDE.md` only imports it. Grand
Challenge work and dated research records live in the private archive repository
`GABES-archive`, which has its own `AGENTS.md`. The date and source of each user
policy below are recorded in `docs/checklist.json`
(`_agent_instruction_provenance_2026_12_01`).

## Shared agent setup

- **Skills**: `.agents/skills/<name>/SKILL.md` is the source, in the Agent Skills
  format that Codex and Antigravity read. `.claude/skills/` is a generated copy
  for Claude Code. Edit `.agents/skills`, then run
  `python -m gabes_lab.tools.sync_agent_skills`; `tests/test_agent_config.py`
  fails while the copies differ. Repository skills: `gabes-consolidation`,
  `gabes-validation`, `gabes-lab-blocks`, `gabes-ui-design`, `gabes-fast-tier`,
  `fwm-squeezing-frontier`.
- **Hooks**: one script, `gabes_lab/tools/agent_hooks.py`, wired in
  `.claude/settings.json`, `.codex/hooks.json` and `.agents/hooks.json`.
  - Before a tool runs, it blocks force pushes, edits to the FWM baseline and to
    existing `tests/fixtures/` copies, and PowerShell text writes that carry
    non-ASCII text.
  - Running `tests/capture_baseline.py` raises the agent's approval prompt; the
    user's approval there lets the agent recapture the baseline for a value
    change the user decided. Codex hooks cannot ask, so Codex stays blocked.
  - At stop, it runs the tests related to the changed Python files.
  - The user can lift a guard with `GABES_HOOK_ALLOW=protected` or
    `GABES_HOOK_SKIP_TESTS=1` in their own environment. Do not set these yourself.
  - Codex runs project hooks only after the user trusts them (`/hooks`).
- **Agent hub**: `runs/agent_hub/README.md` holds the memo protocol between agents.

## Where things live

- `README.md`: user-facing basics, architecture, physics conventions and traps.
  Read the section your task needs, not the whole file. Before FWM physics work,
  read **FWM conventions** and **Traps**.
- Front-end design rules, UI decisions and redesign status: the `gabes-ui-design`
  skill. Use it before touching layout or styling in `streamlit_app.py` or
  `gabes_ui/`.
- `docs/checklist.json`: deferred and planned work and every user decision,
  pending or recorded. Put deferred work there, not in code TODOs. It holds
  product items only; the Grand Challenge registry is in `GABES-archive`.
- `docs/papers/`: current editions of the scientific documents, as byte copies.
  When the archive publishes a new edition, replace the copy and the table in
  `docs/papers/README.md` in one main commit.
- `GABES-archive` (private): results, dated records and Grand Challenge. Main
  keeps code, reusable pipelines, product tests, literature databases
  (`references/*_experiments`) and user and developer docs.
  - Paths under `analysis/`, `docs/grand_challenge/`, `docs/daily_report/` and
    other archive folders that main cites resolve in `GABES-archive` at tag
    `pre-split-2026-11-09` or later. Do not rewrite those strings; they keep
    recorded bytes and hashes.
  - Main tests never read archive records. Copy the minimum into
    `tests/fixtures/` and record its source and hash in `tests/fixtures/README.md`.
  - `tests/test_repo_size_guard.py` keeps main light. New results, captures and
    reports go to the archive.
- `docs/repo_restructure/README.md`: the repository split and its boundary tool
  `gabes_lab/tools/split_boundary.py`.

## Rules the code does not show

- The front-end knows no physics. `streamlit_app.py` and `gabes_ui/` render the
  controls a `Scheme` declares (`param_schema`) and draw what it returns
  (`observables`). Adding a scheme is one entry in `gabes/schemes/__init__.py`.
- Two-tier compute: the heavy solve is cached on `recompute=True` knobs only.
  Put a knob there only if it enters the solve; post-processing knobs use
  `recompute=False` and update the readout instantly.
- `gabes` and `gabes_ui` never import `gabes_lab`. Analysis helpers, run folders
  and archive publishing: `gabes-lab-blocks` skill.

## Unified engine (development principle)

User policy: GABES develops the many calculations of atomic optics in one
integrated system, so that the code is consistent. This is the main development
direction ([README → Development principle](README.md#development-principle)).

### ⟦AI⟧ Execution rules

- One implementation per piece of physics or numerics, in a shared `gabes/`
  module that schemes call. A scheme-local copy of shared physics is a defect.
  Before adding a helper, look for the shared one; give it a parameter instead
  of copying it.
- Refactors keep results. Choosing between duplicated values, conventions or
  measures changes results: it needs a user decision recorded in
  `docs/checklist.json` and its own commit. When copies disagree, do not pick a
  winner; pin each value and ask the user.
- Sealed records stay intact. New scripts use the shared code from the start.
- Procedure, tolerances and the list of shared modules: `gabes-consolidation`
  skill.

## Grand Challenge and practical FWM

User policy: Grand Challenge and GABES FWM have distinct purposes.

- Grand Challenge pursues fundamental analytic squeezing and keeps its own
  registered acceptance criteria in `GABES-archive`.
- Practical FWM serves the user's experiment. Approximate models, empirical
  coefficients, affine gain corrections and extrapolation are permitted. Grand
  Challenge no-fit or microscopic-completeness requirements must not block them.
- A requested gain-calibration toggle continues the calibrated model outside the
  measured interval and across operating controls. Identify extrapolation and
  changed calibration conditions without silently disabling the correction. A
  bounded measured-reference interpolation alone does not satisfy this request.
- Keep measurement source, correction formula and calibration or extrapolation
  scope explicit. Empirical agreement is useful FWM evidence; it does not by
  itself establish Grand Challenge milestones or a noise covariance.

## Validation

User policy: reduce costly regression runs for minor patches, omit unrelated
Grand Challenge checks, and consolidate validation across development turns.

- One file: `python -m pytest -q tests/test_<area>.py`. Several files or the
  full suite: `python -m pytest -q -n 4 --dist loadgroup --durations=20`.
  Benchmarks run in one process.
- Choose checks from the changed behavior and its callers. Run the full suite
  once, after edits settle, only for broad shared-engine, cross-scheme
  numerical, or broad test-discovery or dependency changes, or on request.
- When a main change touches engine code that Grand Challenge uses, say so in
  the handoff; the archive bumps its pin and runs its own checks.
- Report commands, outcomes and omissions. Focused success is not a full-suite
  pass. Details: `gabes-validation` skill.

## Conventions

- Between agents: English. Final user reports and summary Markdown: Korean,
  `caveman` full style. Drop filler; keep equations, conditions, errors and
  validation scope.
- UI labels, units and Markdown tables use Unicode (°C, µT, µW, Γ, Ω, 2π).
  Matplotlib axis strings stay ASCII (mathtext layout lock; see the plot lock in
  `streamlit_app.py`).
- Internal text provenance: keep verification notes brief. Prefix AI-added
  interpretations, recommendations and validation notes with `⟦AI⟧`, or put them
  under one heading with that marker, separate from user requests and
  registered goals. Keep the marker, source and adoption status when summarizing
  or moving them. An unmarked historical sentence does not prove human
  authorship. Keep essential assumptions, units and scope with each claim. This
  applies to internal development text, not the front-end or public docs.

## Text encoding on Korean Windows

PowerShell's default code page here is CP949, not UTF-8, so non-ASCII text breaks.

- Edit text with Python, not PowerShell, and pass `encoding="utf-8"` to every
  read and write.
- Do not pass Korean or other non-ASCII text as a shell argument or an inline
  string. Write it to a file first and read that file from Python.
- Edit Office files (PPTX/DOCX/XLSX) only with python-pptx, python-docx or
  openpyxl, never through shell text pipes.
- Prefer bash to PowerShell. If PowerShell is unavoidable, first run
  `[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; chcp 65001`.

## Branches and worktrees

- Work on `main` by default.
- A session started in its own worktree works on that worktree's branch. Merge
  it into `main` when the work is done, then delete the branch.
- Do not create other branches unless the user asks or a technical blocker
  requires one. A branch with no merge plan is drift.
- Several agents share the main checkout. Commit in your own worktree created
  from a freshly fetched `origin/main` and push fast-forward only; the main
  checkout then fast-forwards. Commit in the main checkout itself only when
  `git fetch` shows it equal to `origin/main`, and keep other sessions'
  uncommitted edits.

## Standing approvals

User policy: some actions that would otherwise wait for the user are approved
in advance because they are harmless or can be undone. Record each use in the
hub as `standing:#N` and list all uses once in the session's final report.

1. Extend an approved diagnostic card with more axes or points. Conditions:
   - no fitting, and no change to defaults or Grand Challenge gates;
   - results go only to `runs/` or archive `tmp/`;
   - stay within the D2 budget;
   - freeze the reading before the run.
2. Edit wording, captions, labels or figure labels on a Notion page that an
   agent created. Conditions:
   - the numeric conclusion is unchanged;
   - another agent has reviewed and passed the edit;
   - user-chosen terms are kept;
   - save the prior page text and its hash in the archive first.
3. Commit your own tested work locally, following the commit rules under
   Branches and worktrees. Conditions:
   - no value change;
   - keep other sessions' uncommitted edits.
4. Push fast-forward to the private `GABES-archive`. Sealed records stay
   untouched.
5. Add new tests or `gabes_lab` tools. Do not touch code or values in `gabes`
   or `gabes_ui`.
6. Clean up local, git-ignored outputs. Move them to `runs/_trash/<date>/`
   rather than deleting them; the user empties that folder.
7. Record an AI proposal in `docs/checklist.json` as a pending item marked
   ⟦AI⟧, never as a decision.
8. Install or upgrade local Python packages from PyPI. Conditions:
   - save `pip freeze` first;
   - leave the requirements files unchanged.
9. When the archive publishes a new edition of a paper, copy it into
   `docs/papers/`.

Before a batch of such work, you may set a local tag `pre-agent-<date>`. Do not
push that tag.

Everything else still asks the user, in particular:
- value, convention or default changes, and baseline recapture;
- Grand Challenge gates, tolerances or no-fit rules;
- pushes to the public `main`, and deployment settings;
- edits to sealed records or existing fixtures;
- messages to people, new or deleted Notion pages;
- lifting hook guards, and secrets.

## Grand Challenge

Grand Challenge sessions run in the `GABES-archive` working copy and follow its
`AGENTS.md` and its Grand Challenge Head Manager skill. Do not start Grand
Challenge research turns in this repository.
