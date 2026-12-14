# Verification

The test selection and full-suite rules are in the `gabes-validation` skill.
This file adds what is specific to the UI.

## Checks

1. Tests: `python -m pytest -q tests/test_ui_*.py tests/test_sabes_*.py`, plus
   the tests of the components you changed.
2. When the screen changes, measure it:
   - `python -m gabes_lab.tools.ui_audit --tag <tag>` writes `metrics.json`,
     `summary.md` and first-screen PNGs to `runs/ui_audit/<tag>/` (local, not
     in git).
   - `python -m gabes_lab.tools.ui_audit --compare <before> <tag>` prints a
     markdown comparison. If `<before>` is not in `runs/ui_audit/`, measure it
     at the earlier commit, or restore it from
     `GABES-archive:docs/ui_redesign/audit/<tag>/metrics.json` (the last
     archived tag is `post_anti_slop`, 2026-12-01).
   - Look at the screenshots. If needed, use the `design:design-critique` and
     `design:accessibility-review` skills.
3. Look at the running app through the `gabes` launch configuration
   (`streamlit run streamlit_app.py`); SABES is `?app=sabes`.
4. A label change also updates the User Guide (D12).

## ui_audit DOM contract

ui_audit depends on these. If you change one, fix the tool in the same commit.
- `stApp` carries `data-test-script-state` (Streamlit).
- The scheme switcher is `role=combobox` with "Scheme" in its `aria-label`;
  options are `role=option` with the scheme title as text.
- The main plot is the largest of `stMain`'s `img`, `iframe`, `canvas` and the
  OD/SAS overview `.mc-overview svg`, including inline-component shadow roots.
- ⟦AI⟧ All six schemes have Beam and Advanced buttons under
  `.st-key-gabes_conditions`. `conditions_desktop` and `conditions_mobile`
  capture a pointer click, a visible `stPopoverBody` with content and Escape.
  Keep the phone row scrollable to both targets.
- Sidebar round trips are N/A without a sidebar. FWM retains the rail for
  defaults and mode-dependent selectors. The legacy sidebar Advanced probe
  measures only a separate rail expander when present.
- ScrubField knobs live inside shadow DOM (`.stBidiComponent` host, then
  `.sf`); the value is `[role=spinbutton]`. DOM walkers must recurse into
  `el.shadowRoot`.

## Useful skills

`design:design-critique`, `design:accessibility-review`, `design:ux-copy`,
`dataviz`, `run`, `simplify`, `code-review`.
