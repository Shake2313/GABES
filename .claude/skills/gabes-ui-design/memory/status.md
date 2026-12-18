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
  and the SABES sidebar share the same URL preference. The app, sidebar,
  popovers and native controls follow that preference.
- ⟦AI⟧ Fresh SABES sessions select the Sim 2025 model reference (D39).
- SABES Part 2 uses the dated folded geometry through D1/D2. The Beam profiler
  shows the inferred incoming Gaussian mode and the empirical ⁸⁵Rb appearance.

## Open work (checklist ids)

- `fwm-tpd-opd-map-view`: preparation for a future automatic display. The
  measurement of gains and noise from an inspection click stays independent.

- `preview-precision-dual-tier`: D31 targets one UI and preview by default after
  visual verification. D27 opt-in remains active during the transition.
- `ui-p5-polish-mobile-a11y-guide`: phone 390, WCAG AA and ux-copy, User Guide screenshots, final audit.
- `sabes-optical-table-open-questions-and-pump-noise`: open apparatus
  questions, unmodelled elements, residual pump noise (blocked on the user).

## Recent work (newest first, keep 10)

- 2026-12-17 · ⟦AI⟧ D39 starts new SABES sessions on Sim Gold. The existing folded table, BP1 probing and both profiler diagnostics remain available.
- 2026-12-16 · ⟦AI⟧ D38 adds optional Rydberg EIT Optical detuning and PSR RF × phase views. Biphoton 1D + 2D pairs the full and selected-angle maps. Continuous SAS pump comparison remains parked.
- 2026-12-16 · ⟦AI⟧ D37 keeps extra samples selectable on maps and separate from comparison curves and CSV. The mobile update notice stays on one line during repeated taps.
- 2026-12-15 · ⟦AI⟧ Themed open expanders, empty selects, number inputs and unchecked boxes. Separated hover, keyboard focus and selection. Native controls now inherit the session colour scheme. Fixed duplicate map notices, keyboard Run and below-fold phone results. Kept Compare controls outside plot polling and retired stale Defaults selectors so quick edits survive.
- 2026-12-15 · ⟦AI⟧ Browser responsiveness pass: isolated More panel in `_render_more_fragment`, added <100ms local ack and non-flashing `aria-busy` map/card placeholders without 1080p scroll, progressive 3-map -> `Direct solve` reveal, deduplicated `ResizeObserver` initial redraw, skipped empty `localStorage` load rerun, and bypassed `pandas` serialization in `liveplot`. D34–D36 remove the view switch and FWM sidebar, move the FWM inputs and link the three maps. The shared spectral component stays mounted through a condition change and coalesces rapid gestures.

- 2026-12-14 · ⟦AI⟧ D33 confirms D32. Aligned the brand and paired readouts, grouped mobile controls, added Atom/Beam marks, reflowed live FWM axes and separated zoom, scope and available conditions. Preview retains its zoom preference. D32 shares five colours across the shell, screen figures, curves, maps and SABES. Light by default. Dark links survive reload.
- 2026-12-14 · ⟦AI⟧ D30 moves OD/SAS pump and probe power into their Beam popovers. The Doppler toolbar only selects the group. CSV preserves the hidden pump settings.
- 2026-12-14 · ⟦AI⟧ D29 shows the Diamond idler as a computed value. Old files keep their explicit idler and expose a one-click conversion without overwriting the file.
- 2026-12-14 · ⟦AI⟧ D28 groups beam inputs, active scan axes and derived values. Both OD inspectors use the shared numeric formatter. The browser audit opens Beam and Advanced on desktop and phone.
- 2026-12-14 · ⟦AI⟧ About offers opt-in graph preview, Run precision restores readings and exports. FWM has a separate on-demand Zeeman24 detuning map with direct point inspection. Spectral rows use exact numeric IDs and share cache and input rules. OD measurement shares measured depths, retaining pump-off and hyperfine selection. Magneto keeps the secondary rotation sample in status details and counts only the declared heroes.
