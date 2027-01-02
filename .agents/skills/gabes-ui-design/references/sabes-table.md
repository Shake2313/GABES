# SABES optical table

Finish rules for the SABES optical-table screen, applied on top of the shared
console rules (`visual-system.md`). Not a separate theme. Source decisions:
D13, D19. Full history: `GABES-archive:docs/SABES/design_rules.md` and
`optical_table_ui_plan.md`.

## User requirements (2026-10-22)

These are the user's own requirements. Changing one is a user decision.
- Reuse the console fonts, colours, spacing and components.
- Draw the optical table as a deliberately tidy, professional schematic.
- No repeated `(lumped)` per element. An element whose detailed model is
  incomplete gets `*` next to its name.
- No line-width explanation in the user legend.
- Top summary: three cards `Noise level [dB]`, `Gain G_s / G_c`,
  `Detector clearance`. `G_s` is the probe/seed gain; the old name
  `Pump gain` is gone. The noise level is described as the dB value of the
  computed NF. Model status is a small badge next to the title. ⟦AI⟧ The title stands in the top bar (D43). Linear NF,
  algebraic detection floor and RIN diagnostics belong under Detection;
  residual carrier : seed belongs under Power budget.

## ⟦AI⟧ working standards

The sections below (Visual language through Finish check) are agent working
standards that implement the user requirements above. They were not promoted
to separate user decisions.

## Visual language

| Role | Rule |
|---|---|
| Surface, borders, body text | Existing neutral cool-grey, white surface, ink/muted tokens |
| Selection, focus | Existing accent family, kept apart from beam colours |
| common / pump | orange `#E8873A` |
| seed / probe | red `#D9534F`; seed keeps its dashed style |
| conjugate | blue `#3B82F6` |
| reference | light orange `#F0A868`; keeps its dashed style |

The SABES mark (D41) uses the brand palette of `theme.py`, not these beam colours.
Beam colours live in `gabes_ui/sabes/render.py`. The gain figure and
the analyser of SABES use them for the same light (D42). Titles and element names use
Sans; numbers and units use the shared number format. Do not show a disabled
state by lowering body contrast, and do not encode inactive, selected or
partial-model state by colour alone. No gloss, 3D shadows, gradients or
cartoon hardware.

## Schematic quality

- The same element always has the same glyph, stroke and proportions: PBS
  diagonal, mirror face, lens, waveplate, iris, cell and detector must be
  recognisable. No mixed ad-hoc icons.
- Beams connect to element centres and input/output anchors. Order and
  branching stay clear; no needless bends, short back-tracks or accidental
  crossings. The alternative SQL path and FWM links keep their physical
  meaning.
- Labels never overlap each other, glyphs or beams. Long model names go to the
  detail view; abbreviations are consistent and the full name stays reachable.
- Everything (elements, labels, selection marks) stays inside the table bounds
  and the SVG viewBox. Never hide clipping with negative margins or smaller
  fonts.
- Reading order: main beam path, elements, labels, then the helper grid.
- Both tables on screen share one scale (1.36 units per mm, 25.4 mm grid).
  Part 2 uses dated positions to the D-mirrors. All other spacing is
  approximate and follows the order of the setup drawings.
  `sabes/layout/trace.py` computes the beams from optic positions and mirror
  angles. Move the optic, never the beam;
  `tests/test_sabes_table_trace.py` checks the result.
- The table shows Sim's setup only (D40). The current bench, with its magnetic
  shield and distant detector, stays in `gabes_lab.tools.sabes_setup`.
- Re-layout must not change `path_m`, reference planes or measured values. Screen angles, spacing and grid are not
  bench measurements or scale; line width is not beam diameter.

## Model marker and legend

- `*` means the element's detailed model is incomplete; some loss, geometry or
  ideal branching may already be computed. Rule:
  `node.lumped or not node.modelled` (presentation only).
- `*` does not mean unknown model, no physics or not clickable. Unnamed steering
  mirrors get no lone `*` label.
- The legend shows beam identification and `* detailed model not built` once,
  for the beams of the shown part only. The name of the part and how its spacing
  was found stand under the legend, not above the drawing (D42).
  Omitted properties, sources and unknown models are explained once in the
  element detail or instrument info.
- No line-width, log-scale or formula explanations in the user legend.

## Selection, zoom, narrow screens

- Selection and keyboard focus-visible follow the glyph outline. They do not
  cover labels or beams, and the selected element is identifiable without
  hover. Reuse the existing popup and input components.
- Touch targets are large enough, and neighbouring hit areas do not overlap
  without reason.
- Fit view shows the whole path; zoomed view is for names, selection and
  editing. At 390 px, do not shrink the whole table into fixed tiny text; zoom,
  pan or the detail view must make it readable. After zoom, lines, label
  anchors and click coordinates stay aligned.
- At 390 px the page keeps its width: a wide table scrolls in its own frame with
  the first column in view. Tabs, radio rows, fields, group headers and the
  drawing's buttons are at least 44 px high (`sabes.css`; help marks stay small,
  as in GABES).
- SABES summary cards use the GABES readout strip with SABES number/unit
  strings; the table editor opens numeric fields for the selected element and
  disables them when calibration mode is off (D19).

## Finish check (before calling a table change done)

Check with real browser screenshots and label bounds, not static SVG strings.

| Screen | Required states |
|---|---|
| Desktop 1440x900 | Part1/Part2, default fit, selected element, popup, zoom |
| Mobile 390x844 | Part1/Part2, fit and zoom/pan, element selection and detail |
| Browser zoom 100 % and 200 % | Legend, tools, text wrapping, label clipping, focus and selection |

- Label bounds inside the viewBox and card; no label/element/beam collisions.
- Glyph consistency; beam colours and dashes kept.
- `*` explained once; no `(lumped)` repeats or line-width text; unverified
  information is not shown as fact.
- Selection, hover, keyboard focus and touch agree with zoomed coordinates;
  popup input and close work.
- Visual continuity with the console; no decoration that adds information
  load.
- Optical path, power and geometry inputs identical before and after a
  presentation change; run the SABES tests.

The 2026-10-22 finish passed all of these (27 labels per Part, 0 collisions);
record: `GABES-archive:docs/ui_redesign/audit/sabes_table_20261022/summary.md`.
