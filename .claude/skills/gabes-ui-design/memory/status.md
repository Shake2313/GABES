# UI redesign status

Memory for agents. Update it after every UI change: the state, the open work
and one line under "Recent work". Open work itself is tracked in
`docs/checklist.json`; this file only points to it.

## Where it stands (2026-12-01)

- Shell, ScrubField and portrait desktop done (P0-P3, P4.5).
- The three-view plan is done: shared map and selection (stage 1), Lambda view
  (stage 2) and Rydberg view (stage 3). Its stages 4-5 are not started.
- Comparison and shared exploration are applied to Lambda, Rydberg, Magneto and
  PSR (G05-G08). The shared Atom popover is applied to 6 schemes (D18).
- OD/SAS spectrum and measured-CSV fitting are on one screen (D20 revision).
  Three- and four-channel scope imports share the channel detector and fit solver used by AutoOD.
- Information hierarchy R1-R6 (D22) is applied to the shared components and to
  Rydberg. Stage 4 audit: `post_anti_slop`.
  - Still to do: OD/SAS `model_compare` R4, after the OD lane releases those
    files. Checklist `ui-anti-ai-slop-information-hierarchy` stays in_progress.
- D21 colour/brightness tokens are waiting for a user decision; D2 holds.

## Open work (checklist ids)

- `ui-anti-ai-slop-information-hierarchy`: OD/SAS R4 application.
- `gabes-ui-cards-gradients-after-csv`: D21 tokens; parked for the user.
- `ui-p4-readout-contract`: readout contract P4 (D5): tier, attach_to,
  evidence tagging in 5 schemes.
- `ui-p5-polish-mobile-a11y-guide`: phone 390, WCAG AA and ux-copy, optional
  dark theme, User Guide screenshots, final audit.
- `sabes-optical-table-open-questions-and-pump-noise`: open apparatus
  questions, unmodelled elements, residual pump noise (blocked on the user).

## Recent work (newest first, keep 10)

- 2026-12-09 · Rydberg distinguishes EIT peaks from bare resonance and flags finite-IF scan-edge results.
- 2026-12-09 · ⟦AI⟧ Retired the fixed-transit choice from OD fitting and added a notice when saved controls migrate.
- 2026-12-09 · Rydberg Advanced labels identify reference-model and assumed inputs, including scan-axis Zeeman FWHM.
- 2026-12-09 · ⟦AI⟧ OD/SAS scope imports show detected and manual channels and offer AutoOD fit models.
- 2026-12-08 · Transit follows beam and cell conditions; readouts show the applied model and rate.
- 2026-12-08 · FWM and SABES use the Fast default with the solver tier control removed (D25).
- 2026-12-08 · PSR propagated RF defaults to Maxwell thermal (D24).
- 2026-12-01 · Design hub moved into this skill; `docs/ui_redesign/` and
  `docs/SABES/` archived (D23).
- 2026-12-01 · D22 stages 3b, 3c, 4 (`12430d5`, `ce244b3`, `e09cfce`): R3
  readout weight, R4 input tails, Rydberg R5 reference group, audit receipt.
- 2026-12-01 · D22 stage 3a (`8f4a602`, `2e59d29`): shared format, readout and
  spectral_compare; grid-coordinate precision.
- 2026-12-01 · D22 R1-R6 adopted (`fb4ea43`).
- 2026-11-26 · OD and SAS transmission model switch automatically with pump on
  and off.
- 2026-11-25 · Precise fitting window: spectrum left, alignment sliders and
  numbers right.
- 2026-11-24 · Measured-CSV fitting merged into the OD/SAS spectrum screen.
