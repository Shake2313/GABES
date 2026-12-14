# UI decisions D1-D33 (digest)

One line per decision. Code comments cite these numbers. The full text, with
alternatives, scores and the user's words, is in
`GABES-archive:docs/ui_redesign/decisions.md` (frozen 2026-12-01). From D23 on,
add the new decision here, with the user's words quoted and the date.
A reversal gets a new number that names the decision it replaces; existing
lines are never edited.

User = the user's own decision. AI = an implementation choice recorded by an
agent. D1-D4 come from the 2026-09-21 plan; the user approved pushing
P0-P3 on 2026-09-23 but recorded no separate decision on them.

| D | Date | Source | Rule now in force |
|---|---|---|---|
| D1 | 2026-09-21 | AI | Layout B "Instrument console": top bar, control rail, plot-first main (readout strip, plot card, More). Streamlit stays; no calculation-path edits; no JS library over 300 KB. |
| D2 | 2026-09-21 | AI | Tidy-instrument light theme: IBM Plex Sans/Mono, neutral cool grey, one accent, two status colours; no gradient washes, left-border cards, colour dots, chrome emoji. |
| D3 | 2026-09-21 | AI | ScrubField precise input (drag, typed units, keys, clamp, default dot); `st.slider` fallback. |
| D4 | 2026-09-21 | AI | Reduction rule: keep controls, key metrics, plot; merge duplicates; verdicts attach to evidence; secondary items one action away; a new element replaces one or is conditional; plot titles leave the app screen but stay in PNG/JSON export. |
| D5 | 2026-09-21 | AI, planned (P4) | Metric display contract `tier` (hero/key/detail), status `attach_to` and `evidence`, `delta` as a muted second line. Not implemented yet (checklist). |
| D6 | 2026-09-21 | AI | ui_audit measures 5 schemes x (1440x900, 390x844). Superseded for location: the design hub moved into this skill and the archive on 2026-12-01 (D23). |
| D7 | 2026-09-21 | AI | Slider digits rule; Plex Mono for hero numbers and slider values, Sans tabular for ribbon values; matplotlib keeps DejaVu Sans. |
| D8 | 2026-09-22 | AI | Shell rules: regime/preset in the top bar, plot title as card caption, view tabs, Overlay panel, Export popover built on click, More pills, inline Advanced, readout strip layout, CSS anchor injection. |
| D9 | 2026-09-23 | AI | ScrubField implementation: units parsed in Python only, prefix rules, round-trip display, JSON-string gestures, `scrub-` keys, AppTest fallback, label-hover help. |
| D10 | 2026-09-23 | AI | Portrait desktop: strip gap separators, top bar stays one line to 1439 px, caption wraps under 1200 px, spare vertical space is not filled. |
| D11 | 2026-10-21 | User | OD/SAS shows Transmission only for now; Overlay without popups; drag previews update immediately. Partly superseded: zoom panels by D17, precise-fitting popup by D20. |
| D12 | 2026-10-21 | User | The static User Guide keeps its decoration (gradients, callouts, numbered cards); the app keeps D2. |
| D13 | 2026-10-22 | User | SABES table: same console language, stricter schematic finish; `*` replaces repeated `(lumped)`; no line-width legend. Rules: `sabes-table.md`. |
| D14 | 2026-10-22 | User | Named DEFAULTS dropdown (`2026-10-13 experiment`, `Sim Gold Reference`), save to browser or file, import with validation; toggle name `Empirical gain calibration`. |
| D15 | 2026-10-22 | User | Conjugate gain always shown; the `Measured-data reference only` toggle is removed (parameter kept for compatibility). |
| D16 | 2026-10-30 | User | One Atom / Isotope / Transition line structure for all schemes; `Nat` becomes `Natural`. |
| D17 | 2026-11-04 | User | Conditions on the main screen with units; OD/SAS default view is model spectrum comparison; free range and readout-line gestures shared by all spectrum screens; pump/probe power by the Doppler group; no Apply button; reference curve solid when pump off, dashed when on; short dropdowns without typing search; the two OD/SAS zoom panels are Transmission and OD with the value of the actual frequency sample under the cursor (difference graph hidden); isotope fraction only in Custom, named `⁸⁵Rb fraction (Natural 0.7217)`; graph drags block text selection on axes and labels while inputs and tables stay copyable. |
| D18 | 2026-11-05 | User | One Atom popover for atom and cell conditions in every scheme; compact outside label; Magneto Signal selector removed (Magnetic field scan shows Rotation, Optical detuning scan shows Transmission; Show shot noise, scan sample counts and Vapor density move to Advanced), QWP angle and line comparison below the plot; FWM squeezing temperature always visible (2026-11-23). |
| D19 | 2026-11-16 | AI | SABES summary cards use the GABES readout strip; the table editor opens fields for the selected element and disables them when calibration is off. |
| D20 | 2026-11-20, revised 2026-11-24, 2026-11-25 | User | OD/SAS spectrum and CSV fitting share one screen: **Fit OD Data** between the frequency readout and Model details; opening a file fits pump-free OD, closing restores the pump; precise fitting in a popup with spectrum left, conditions and alignment (slider plus number) right. Generic measurement files open as arbitrary X axis and relative signal; selected-range **Fast fitting** replaces the old XY range fit in GABES and AutoOD precise fitting (2026-11-24); the collapsible panel for detector calibration and manual alignment is removed (2026-11-25). Single-beam OD conditions that AutoOD describes in more detail merge into the shared GABES model (2026-11-20). Port design: `GABES-archive:docs/ui_redesign/od_sas_experimental_csv_port.md`. |
| D21 | 2026-11-20 | User | Long-term AutoOD-style colours and tone-on-tone type with subtle gradients; canvases stay flat. Exact tokens, brightness steps and gradient surfaces wait for the user (checklist `gabes-ui-cards-gradients-after-csv`). D2 holds until then. |
| D22 | 2026-12-01 | User | Information hierarchy R1-R6, adopted with "규칙은 지금, 적용은 조율", R4 = 4 significant digits. Extends D4 and D7 without reversing them. Rules: `visual-system.md`. Shared-file application is coordinated with the OD lane through the hub. |
| D23 | 2026-12-01 | User | Design rules, decision digest and redesign status live in this skill; `docs/ui_redesign/` and `docs/SABES/` moved to GABES-archive; open plan items moved to `docs/checklist.json`; `gabes_ui/DESIGN.md` is a pointer. User: "스킬은 메모리 md를 가질 수 있으니, 리디자인 현황과 SABES 디자인 규칙도 한 스킬에서 관리하고 수정하면 좋을 것 같습니다." |
| D24 | 2026-12-08 | User | The PSR propagated RF velocity distribution defaults to Maxwell thermal. User: "PSR 스킴이 기본적으로 단일 속도군 모델을 씁니다. thermal을 쓰면 수 분 정도 걸리기 때문인데, 이미 다른 스킴에서 쓴 극점-잔류 속도 평균 방법을 PSR에 이식해서 thermal을 빠르게 만든 뒤 기본값으로 바꿔주세요." |
| D25 | 2026-12-08 | User | Remove the FWM solver tier control and use Fast by default. User: "확인하고, 만약 사실이라면 프론트엔드에서 해당 속도 티어 선택지를 아예 빼고 Fast를 디폴트로 해주세요." |
| D26 | 2026-12-09 | User (Claude handoff) | Retire fixed transit from the OD/SAS screen. Move saved controls to the current model with a notice and keep recorded comparison replay. |
| D27 | 2026-12-14 | User | Opt-in graph preview, independent of solver resolution. Trigger precision explicitly for final readouts and export. Leave browser physics off. User requested the recommended plan · “그럼 권장 기본 방침대로 0단계부터 V단계까지 전부 진행해주세요.” |
| D28 | 2026-12-14 | User | Group shared controls under Conditions, including Beam with power and size. “'Beam'에 대해 하나의 팝아웃 함수가 처리 가능하면 좋겠습니다.” “좋습니다. 이대로 병렬 작업 해서 쭉 진행해주세요.” ⟦AI⟧ Implemented with scheme declarations, a single editor per input and reversible visibility. This preserves D17 direct power inputs and existing radius/diameter conventions. |
| D29 | 2026-12-14 | User | New Generic diamond settings use three wavelengths and a read-only energy-conserving idler. Preserve explicit fourth wavelengths on replay. “다이아몬드 파장은 에너지 보존에 기반한 파장 축소 방식이 더 물리적으로 맞을 것 같은데, 왜 차이가 나는지 검침하고, 권장안을 말해주세요.” User selected “권장안대로 구현·검증 후 별도 로컬 커밋”. ⟦AI⟧ Only a replay exposes an action to calculate the idler from the three active wavelengths. |
| D30 | 2026-12-14 | User | “새로 적용된 프론트엔드에서 여전히 옛 Pump power 입력란이 잔존한 문제를 발견했습니다. 해결해주세요.” ⟦AI⟧ The screenshot marks both powers. This revises the D17/D28 placement for OD/SAS. Each Beam popover owns its power and radius. CSV hides Pump Beam and retains Probe Beam. |
| D31 | 2026-12-14 | User, conditional goal | “이건 지금 별도 그래프 생성 함수 curve_svg()를 쓰는 방식을 아예 퇴역하고, GABES 프론트엔드와 같은 통합 UI를 프리뷰 계산도 쓰도록 만들고, 프리뷰가 그냥 계산과 인간 눈 분해능 수준에서 거의 같다고 보일 정도가 되면 프리뷰를 디폴트로 보내는 걸 완수 과제로 삼고 진행하도록 하겠습니다.” ⟦AI⟧ Replace D27 opt-in after shared rendering and visual parity are verified. The current default stays precision during design. |
| D32 | 2026-12-14 | User | “세 원색에 슬레이트 블루 계열을 15-20% 섞어 채도를 살짝 눌러줍니다.” “눈이 느끼는 밝기를 ~0.5 선으로, 채도를 ~0.11 선으로 맞춰 어느 한 색만 튀지 않게 정리합니다.” “다크 테마는 아직 개발 안됐으니까 이 기회에 개발하는 걸로 하겠습니다” “페이지 내에는 색이 화려한 부분은 주요 맵이나 그래프로 제한하고, 나머지 부분의 색상은 매우 옅게 만들어서 시각이 원하는 곳에 위치하도록 만듭니다.” ⟦AI⟧ Resolves D21 colour direction. See visual-system.md for the implemented interpretation. Custom Atom and Beam art comes later. |
| D33 | 2026-12-14 | User | “좋습니다. 색상은 이대로 확정하고, 이번 색상 패치로 해결된 이전 디자인 리뷰 확인하고, 그걸 제외한 나머지도 적절히 해결해주세요.” ⟦AI⟧ D32 palette accepted. Address the remaining layout and data communication findings, with the previously proposed custom Atom and Beam marks. D31 precision gating remains separate. |
