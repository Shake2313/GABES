---
name: gabes-ui-design
description: Front-end work in THIS GABES repository - the Streamlit app (streamlit_app.py), the gabes_ui package, its assets, and the SABES optical-table screen (gabes_ui/sabes). Use it before changing layout, styling, components, labels, plots shown in the app, or anything a user sees in GABES or SABES, including small UI fixes, and when asked about the UI redesign status or a design decision (D1-D23). Not for physics or scheme numerics in gabes/.
---

# GABES UI design

This skill is the single home of the GABES and SABES design rules, the UI
decision digest and the redesign status. The dated history (full decisions,
development log, stage plans, audit records up to 2026-12-01) is in
GABES-archive under `docs/ui_redesign/` and `docs/SABES/`.

The app is scheme-driven: `streamlit_app.py` and `gabes_ui` draw whatever a
scheme declares (`param_schema`) and returns (`observables`). They hold no
physics. Keep it that way.

## Read first

1. `memory/status.md` - where the redesign stands and what is open.
2. The reference for the area you touch:
   - `references/visual-system.md` - tokens, typography, reduction rule,
     information hierarchy R1-R6, number display, labels.
   - `references/package-map.md` - which `gabes_ui` module does what.
   - `references/sabes-table.md` - SABES optical-table rules and finish checks.
   - `references/verification.md` - tests, ui_audit, the DOM contract.
   - `references/decisions.md` - one line per decision D1-D23. Code comments
     cite these numbers.

## Rules that always apply

- The UI computes no physics. A UI change never edits a calculation path.
  One exception: the P4 metric display contract (`tier`, `attach_to`,
  `evidence`, D5) may edit `gabes/schemes/*`, after the calculation session's
  commit.
- Colours and fonts come from `gabes_ui.theme` tokens only, also inside
  component iframes. Assets are found through `gabes_ui.paths`.
- Look for an existing building block in `gabes_ui` before adding one; extend
  it with a parameter.
- A new on-screen element replaces at least one existing element or shows only
  conditionally (D4).
- Information hierarchy R1-R6 (D22) applies to every new or changed screen.
- UI labels and units use unicode; matplotlib axis strings stay ASCII.
- Changing a value the user sees by default, a colour/brightness token (D21) or
  a User rule in this skill is a user decision. Record the user's words with
  the date. Rules marked ⟦AI⟧ are working standards; an agent may refine them
  and notes the change in `memory/status.md`.

## After the change

- Run the checks in `references/verification.md`.
- A new design decision: add the next `D<n>` line to `references/decisions.md`
  with the user's words and date; a reversal is a new line, never an edit.
- Update `memory/status.md`: the current state and open items, and one dated
  line under "Recent work" (keep the newest 10; older lines go to the archive
  log `GABES-archive:docs/ui_redesign/log.md`).
- Long records (audit summaries, critiques, screenshots) go to `runs/ui_audit/`
  and, when worth keeping, to the archive through `publish_to_archive`
  (`gabes-lab-blocks` skill).
- Open work is tracked in `docs/checklist.json`, not in this skill.
- The working tree is shared with other agents: commit only your own files.
