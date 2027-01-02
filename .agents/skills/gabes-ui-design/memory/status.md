# UI redesign status

Memory for agents. Update it after every UI change: the state, the open work
and one line under "Recent work". Open work itself is tracked in
`docs/checklist.json`; this file only points to it.

## Where it stands (2026-12-17)

- Shell, ScrubField and portrait desktop done (P0-P3, P4.5).
- The three-view plan is done: shared map and selection (stage 1), Lambda view
  (stage 2) and Rydberg view (stage 3). Its stages 4-5 are not started.
- Comparison and shared exploration are applied to Lambda, Rydberg, Magneto and
  PSR (G05-G08). The shared Atom popover is applied to 6 schemes (D18).
- OD/SAS spectrum and measured-CSV fitting are on one screen (D20 revision).
  Three- and four-channel scope imports share AutoOD's channel detection and fit solver.
- ⟦AI⟧ D22 now includes OD/SAS and measured data. Coordinates retain enough
  digits to distinguish adjacent samples. P4 readout work is done.
- ⟦AI⟧ D34–D36 put all six schemes on the same layout. Saved settings
  follow the workspace. Single-condition details open below the spectra
  where available. FWM uses shared Conditions, a side readout and three
  linked Zeeman24 maps in one on-demand view. On phones, Run reveals
  off-screen maps once. Compare stays mounted while spectra update.
- ⟦AI⟧ D37 adds automatic map sampling to Λ EIT coupling power, Doppler-off
  Rydberg EIT coupling power, probe power and temperature, and the shared
  FWM grid (73 × 61). FWM still needs Run. Explicit scans set their own rows.
- ⟦AI⟧ D38 adds direct display planes to eligible Λ, Rydberg and PSR maps.
  Selection and curves keep the native samples. Manual scans stay explicit.
- ⟦AI⟧ D32 implements the D21 palette in both themes. About → Dark theme
  in GABES and in SABES share the same URL preference. The app,
  popovers and native controls follow that preference.
- ⟦AI⟧ Fresh SABES sessions select the Sim 2025 model reference (D39).
- SABES Part 2 uses the dated folded geometry through D1/D2. The rest of Part 2
  and Part 1 follow the setup drawings with approximate spacing (D40). The Beam
  profiler shows the inferred incoming Gaussian mode, the empirical ⁸⁵Rb appearance and,
  in or behind the cell, the calculated light.

## Open work (checklist ids)

- `fwm-tpd-opd-map-view`: preparation for a future automatic display. The
  measurement of gains and noise from an inspection click stays independent.

- `preview-precision-dual-tier`: D31 targets one UI and preview by default after
  visual verification. D27 opt-in remains active during the transition.
- `ui-p5-polish-mobile-a11y-guide`: phone 390, WCAG AA and ux-copy, User Guide screenshots, final audit.
- `sabes-optical-table-open-questions-and-pump-noise`: open apparatus
  questions, unmodelled elements, residual pump noise (blocked on the user).

## Recent work (newest first, keep 10)

- 2027-01-02 · ⟦AI⟧ D43: SABES without a sidebar, in the top bar of GABES (`page._render_topbar`, same `gabes_topbar` styles, own parts in `sabes.css`). The part title and the note on spacing moved under the drawing, and the legend lists only the beams of the shown part (D42). Detection: two short tables and three closed groups; power budget to four figures, the session file keeps the whole numbers (`tests/test_sabes_number_tables.py`). At 390 px tables scroll in their own frame and touch targets are 44 px. Bar and phone rules were looked at by putting them into the published page (1.69), 360 to 1400 px. Tested: the gain model survives the part, the theme, a second click on it and a visit to GABES. The patched app itself: open.
- 2027-01-02 · ⟦AI⟧ D42, beam colours: the SABES gain figure and the analyser Bench view draw probe, conjugate and pump in the colours of the table, through `recolor` of `plot_theme.screen_figure` (only SABES passes it). Names beside the Bench lines are in ink after a piece of the line. Pictures drawn and looked at in both themes and in grey. In the app: open.
- 2027-01-02 · ⟦AI⟧ D42, dark theme on Streamlit 1.69: selects, unselected radio buttons, switches, segmented controls, pills, tab arrows and figure buttons stayed in the light palette in GABES and SABES, because 1.69 has no `data-baseweb`. `widgets.css` and `gabes.css` now name both DOMs, and the short scheme names on a phone work again. Looked at by adding the rules to the published 1.69 page (GABES absorption and FWM, all SABES tabs, one dialog, 390 px): no light surface and no text below 4.5:1 left. 1.54 in a browser: open.
- 2027-01-02 · ⟦AI⟧ D41: SABES mark and logo (`gabes_ui/assets/sabes-mark-v1*.svg`, `sabes-logo-v1*.svg`), shown before the page title and in the browser tab, in both themes. The title moves below the button of the closed sidebar on Streamlit 1.69 too, which marks the closed bar `data-collapsed`. Looked at by drawing it into the published page (desktop light and dark, 390 px light, sidebar open and closed). The patched app itself: open.
- 2026-12-30 · ⟦AI⟧ SABES Detection tab: one closed Balanced detector group (`gabes_ui/sabes/balanced_detector.py`) with the gain switch, the analysis frequency, a table of the usable power at each of the five gains, the shot and electronic noise at the RF output and one line with the source of the values. The gain switch now moves the electronic noise and the clearance of the tab. Browser check: open.
- 2026-12-29 · ⟦AI⟧ SABES optical table: a small ring at each focus of the pump, seed, probe and conjugate, a Focus row in the lens panel with the reason where no ring is drawn, and, for a click in or behind the cell with the Beam profiler, a Calculated light block (`gabes_ui/sabes/calculated_beam.py`): picture and cut, one sentence with atomic model and bound, a short table beside the beam without atoms, and a download calculated at 1 %. It shows only for such a click (D4). A coarse picture comes first and is marked. No choice of a method. Focus marks seen in a browser by claude-coord on 2026-12-29, the Calculated light block not yet.
- 2026-12-29 · ⟦AI⟧ SABES Power budget: two rows on the amplifier (small-signal gain, share of an input change that reaches the output) in the purity table, one closed Physical TA group (`gabes_ui/sabes/amplifier.py`) with one of two output laws and one statement about the broad light, and a table of that light along both paths that shows only with such a statement. Browser check by claude-coord on 2026-12-29 (1400 px and 390 px, group closed and open, one law with a noise figure and with a share): the group closed itself when the table appeared, and the name of the law was cut off. Both fixed. Dark theme and the second law were not looked at.
- 2026-12-29 · ⟦AI⟧ SABES Power budget: three rows on the modulator drive (index β, RF distance to the largest seed line and to a vanishing carrier) in the purity table, and one closed Physical EOM group (`gabes_ui/sabes/eom.py`) with an assumed β or a carrier : seed ratio. The installed modulator and its generator display left the optic note and the control help (D40). Browser check by claude-coord on 2026-12-29 (1400 px and 390 px, group closed and open, empty value, index, ratio, Reset): layout good. Dark theme, the side above the null and the optic editor were not looked at.
- 2026-12-28 · ⟦AI⟧ D40: SABES Part 1 and Part 2 redrawn at one scale with ray-traced beams, one-inch optics, return prisms, retracted flip mirrors and EOM fibres. Only the Sim profile is offered on screen. The “Apparatus & wiring” tab and bench dates are gone; `sabes/apparatus.py` and `sabes/session_export.py` keep the record for backend use.
- 2026-12-28 · ⟦AI⟧ SABES Power budget: per-stage etalon table (slope at the seed; temperature equivalent once a material is chosen), route labels beside the carrier ratio, and one closed Physical etalons group (`gabes_ui/sabes/etalons.py`). The transfer caption moved into the heading help (D4). An incomplete physical form keeps the calibrated route. Browser check by claude-coord on 2026-12-28 (desktop closed and open, 390 px): layout good. It found that buttons and Reset did not refresh the shown values, because Streamlit 1.54 ignores a new `value=` for a known key. Fixed by writing the widget state, now for every stored SABES control through `page._bind`. Messages are drawn in a fixed container (`_render_warnings`), because one that appeared above the tabs returned the page to the first tab.
