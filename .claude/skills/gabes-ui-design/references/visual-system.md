# Visual system

Source decisions: D1-D4, D7-D10, D12, D21, D22, D28, D30, D32–D36 (`decisions.md`).

## Shell

- Layout B "Instrument console" (D1): top bar (brand, scheme switcher, About,
  regime/mode, Guide, SABES), main-screen Conditions and Atom popovers (D17,
  D18), plot first, readout strip, then More.
- D34–D36 keep the spectrum workspace above optional legacy details. GABES
  has no sidebar. Use Conditions for inputs and Saved settings below the
  results. SABES has the same top bar and no sidebar (D43). Put FWM operating values beside
  the gain and noise plot. The three TPD × OPD panels share a selection
  and one direct solve, with its own values. Stack on narrow screens.
- ⟦AI⟧ D28 implementation. Declare groups on the scheme with `condition_groups`
  and `beam_conditions`. The shared renderer reads the current schema. Mark a
  1/e² radius with w and a diameter with Ø. The active comparison axis may
  have a direct editor beside the plot. OD/SAS (D30) keeps power and radius
  in each Beam popover. CSV mode keeps only Probe Beam. An inactive field
  retains its value through mode switches. Use `condition_selectors` for
  projections of saved IDs.
- Streamlit 1.54 is the design basis (`st.components.v2`, `st.popover`,
  `segmented_control`). After a version bump, re-measure with ui_audit.
- ⟦AI⟧ The live app installs the newest Streamlit (1.69 on 2027-01-02), which
  draws widgets with React Aria and has no `data-baseweb`. Widget rules name both
  (D42): `role="group"`, `stRadioOption`, `data-selected`, `data-variant`.

## Colour and type (D2, D32; tokens in `gabes_ui/theme.py`)

- IBM Plex Sans for UI text, IBM Plex Mono (tabular) for hero numbers, slider
  values and ticks. Ribbon values use Plex Sans tabular. Status strings use Sans
  unless they start with a digit (D7).
- D32 uses rubidium-inspired burgundy (780 nm), teal (480 nm), cobalt (420 nm),
  cool grey and deep slate. Light surfaces are off-white. Dark surfaces use
  deep slate and brighter traces at the same hue and chroma. Keep chrome
  quiet, with restrained gradients from these colours, flat plot backgrounds,
  and strong colour concentrated in curves and maps.
- ⟦AI⟧ Implementation in `theme.py`: 18% slate in OKLab before normalizing
  OKLCH L to .50 / .75 and C to .11 (.09 for teal in sRGB). Cobalt marks
  selection and focus, teal positive status, burgundy warnings and errors.
  Distinguish curves by styles and labels too. Preserve SABES beam semantics.
- No accent cards, per-group colour dots or chrome emoji. D12 still applies
  to the static User Guide. D33 uses original monochrome Atom and Beam marks
  with visible native button names and values.
- ⟦AI⟧ Keep the full names in the scheme list. Compact only the closed menu.
  On phones use separate title and value lines, grouping units with values.
  Use a frame for zoom, bars under the x-axis for scope, and hatching for
  missing map cells. Count visible conditions for the current observable.
  Keep unavailable cases and their reasons accessible.
- matplotlib keeps DejaVu Sans; axis strings stay ASCII (plot layout lock).

## Reduction rule (D4)

Ask: "must the user see this every moment while turning a knob?"
- Keep: controls, key metrics, the plot.
- Merge duplicates (title = scheme switcher, plot title = rail values).
- Attach verdicts to their evidence: a status chip sits next to its value; the
  evidence metrics open from the chip.
- One action away: captions and references (About), data overlay, export,
  tables, diagnostics, heavy scans (More), Advanced inline in each group.
- Delete decoration, "use arrows" hints, fixed-height iframe gaps, trailing
  zeros.
- A new element replaces at least one element or shows only conditionally.

## Information hierarchy R1-R6 (D22, adopted 2026-12-01)

D22 extends D4 and D7; it reverses neither.

- R1: no always-on definitions or explanations in the normal state; move them
  to a tooltip, Advanced or the Guide (one action away). Conditional warnings
  stay on the main screen: readout validity, extrapolation or calibration
  changes, unsupported or missing reasons.
- R2: do not repeat an already-selected condition or axis in column or axis
  titles.
- R3: bold only for section titles and key numbers, with existing tokens.
- R4: on-screen numbers use 4 significant digits and show `-0` as `0`. JSON,
  CSV and copy keep full precision. ⟦AI⟧ implementation refinement: grid-identifying coordinates (`Sample`
  column, `.mc-loc`, optimum coordinates) keep
  `max(4, ceil(log10(|x|/dx_min)) + 1)` digits, and the decision to hide a
  `Sample` column uses the raw coordinates.
- R5: separate key controls and observables from reference values and cell
  constants.
- R6: never stack the same physical quantity twice vertically.

## Number display (D7, D9, D22)

- Slider digits = max(step digits, min(default digits, step digits + 2)); an
  explicit `format` wins. Readouts follow R4 through `gabes_ui.format`
  (`display_number`, `normalize_zero`).
- A typed value that the display format would not round-trip is shown in full
  (ScrubField never hides exact input by rounding).
- Units are parsed in Python only (`gabes_ui.units`).

## Interaction

- ScrubField (D3, D9): spinbutton; drag (Shift x0.1), click/Enter to type with
  units, keys, clamp notice, a dot when the value differs from default (click
  restores). One gesture = one rerun; navigate-only knobs stream every 125 ms.
- Graph gestures preview in the browser and commit once at the end; ranges and
  readout lines move freely; a custom range clears the preset mark (D17).
- Conditions apply without an Apply button; numbers commit on Enter or blur.
  Shared dropdowns close typing search but keep arrow keys and Enter (D17).
- Help opens from the label by hover, keyboard and touch (D21 note).

## Layout facts (D8, D10)

- Plot titles leave the image and become a muted caption in the card head;
  PNG/JSON export keeps the title (D4).
- Readout strip: status chips, hero metrics, up to 4 secondary cells,
  "+N more" popover.
- CSS injection: `st.markdown(<style>...<span class=gabes-style-anchor>)`;
  `st.html` style-only blocks do not apply in 1.54.
- Portrait desktop (1080x1920): do not fill spare vertical space; spectra keep
  their aspect ratio.
