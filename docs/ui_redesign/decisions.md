# 결정 기록

번복도 삭제 말고 새 항목으로 추가 (`D<n>`, 날짜, 대체 대상 명시).

## D1 · 레이아웃: 시안 B Instrument console — 2026-09-21
- **결정**: 상단 바(브랜드 · scheme 전환 · ⓘ About · regime/mode · Guide · SABES) + 좌측 control rail(sidebar) + plot 우선 메인
  (readout strip → plot 카드(탭·툴바) → More pills).
- **통과 조건**: Streamlit 유지 · 계산 경로 무수정 · 300 KB 넘는 JS 라이브러리 금지.
- **평가** (1–5점, 가중치 합 100 → 100점 환산):

| 후보 | 절제 20 | 조작 루프 20 | 도달 15 | 완성도 15 | 경량 10 | 위험 10 | 계약 5 | 반응형 5 | 점수 |
|---|---|---|---|---|---|---|---|---|---|
| **B Instrument console** | 5 | 5 | 5 | 5 | 4 | 3 | 4 | 4 | **92** |
| A Refined sidebar | 3 | 4 | 5 | 3 | 5 | 5 | 5 | 3 | 80 |
| C 3-pane workbench | 2 | 4 | 5 | 4 | 4 | 3 | 4 | 1 | 70 |
| D 노트북식 흐름 | 4 | 1 | 4 | 4 | 5 | 4 | 4 | 4 | 70 |
| E 전면 plot + floating HUD | 5 | 4 | 3 | 4 | 2 | 1 | 3 | 2 | 68 |
| F SPA 재작성 | 통과 조건 탈락 (Streamlit 이탈, scheme 계약 파기, 수개월) | | | | | | | | — |

- 기준 정의: 절제 = 첫 화면 정보량·중복; 조작 루프 = control과 plot 동시 가시; 도달 = 모든 정보 ≤1 조작;
  위험 = Streamlit 1.54 구현 난이도·testid CSS 의존; 계약 = scheme 계약 변경량.
- **B 대가**: 상단 바 CSS 배치, metric 표시 계약 소폭 추가(D5). **A**는 fallback (위험 최저, 절제 약함).

## D2 · 시각 언어: 정돈된 계측기, 밝은 테마 — 2026-09-21
- 글꼴: **IBM Plex Sans**(UI) + **IBM Plex Mono**(숫자, tabular). self-host woff2 (~150 KB, 캐시). 로고 BETA 배지가 이미 Plex 지정.
- 색: 중립 쿨 그레이 바탕 + 강조 1(#0284C7 채움 / #0369A1 텍스트) + 상태 2(주의 #92400E on #FEF3C7, 정상 #047857).
  muted 텍스트 #5B6B80 (흰 바탕 5.3:1, AA).
- 금지: 그라데이션 워시, 좌측 테두리 강조 카드, 그룹별 색 점, 크롬 이모지.
- 정적 안내서의 꾸밈은 사용자 결정 D12의 예외 적용.
- 대안: 다크 오실로스코프(→ P5 테마 옵션, matplotlib·export 흰 배경과 충돌), 에디토리얼 serif(숫자 판독성 낮음).

## D3 · 정밀 입력: ScrubField — 2026-09-21
- **결정**: 값 = spinbutton. 좌우 드래그 scrub(Shift ×0.1), 클릭/Enter 직접 입력(단위 변환), ↑↓·PgUp/PgDn·Home/End,
  범위 밖 → 경계 clamp + 알림, 기본값과 다르면 점(클릭 = 복원). 3 px track = 거친 조정. 제스처 1회 = rerun 1회;
  navigate-only(`recompute=False`) knob은 드래그 중 125 ms 간격 스트리밍.
- **구현 수단**: `st.components.v2` (1.54 확인: 인라인 HTML/CSS/JS, iframe 없음, 양방향 state, npm 빌드 불필요). 실패 시 `st.slider` fallback.
- **평가** (6기준 동일 가중, 30점): 슬라이더+number_input 병렬 18 · 정밀 모드 토글 21 · 값 클릭 popover 22 ·
  slider 키입력 hack 17 · **ScrubField 27**.
- 프로토타입: canvas `ScrubField 프로토타입` 보드.

## D4 · 정보 감량 규칙 — 2026-09-21
판별 질문: "knob 돌리는 동안 매 순간 봐야 하나?"
- **유지**: control, 핵심 metric, plot.
- **중복 병합**: 제목 = scheme 전환기 · Cluster = 전환 메뉴 구획명 · Default 버튼 = regime/mode segmented · plot 제목(파라미터 반복) = rail 값.
- **판정에 근거 부착**: status metric → 해당 값 옆 칩, 근거 metric(`evidence`)은 칩 hover 카드.
  예: SAS `resolution-limited` 칩 ← Samples/FWHM(≥6 필요), Scan-edge distance(≥1 FWHM), Half-height edges.
- **1 조작 뒤로**: caption·Reference → ⓘ · CSV 비교 → plot 툴바 "Overlay data" · export → 툴바 · 표/진단/무거운 스캔 → More pills ·
  Advanced → 각 그룹 안 인라인 공개 (많으면 서브그룹 접힘+개수).
- **라벨 대신 동작**: navigate-only = 드래그 중 실시간 반영 (배지 없음) · min/max = clamp 알림 · help = 라벨 hover.
- **삭제**: 장식(헤어라인·left-border·색 점·이모지) · "Use arrows" · iframe 고정 높이 공백 · "40.00" 꼬리 0
  (유효숫자는 보존: 86.94 유지).
- **부풀림 방지**: 새 요소는 기존 요소 ≥1 대체 또는 조건부만. 허용 예: 변경점(기본값이면 0개), 전체 metric 버튼(숨긴 metric 있을 때만).
- plot 제목: 앱 화면에선 숨김, PNG/JSON export엔 유지. 파생값 포함 제목(Rydberg Ω_c 등)은 metric으로 승격(P4).

## D5 · metric 표시 계약 추가 (예정, P4) — 2026-09-21
- `tier`: `hero` | `key` | `detail` (기존 `hero`·ribbon 호환: 미지정 = `key`).
- status metric(`kind="status"`): `attach_to` = 대상 metric label, `evidence` = 근거 label 목록.
  미지정 fallback: status 칩을 strip 끝에 표시.
- `delta`: 값 아래 muted 보조줄 (칩 아님).
- 순수 표시 메타데이터. 계산 무관. `gabes/schemes/*` 수정이라 계산 세션 커밋 후 진행.

## D6 · 개발 인프라 — 2026-09-21
- 문서 폴더 `docs/ui_redesign/` 단일 출처 (README 허브 · plan · decisions · log · audit).
  `docs/checklist.json`(과학 작업 레지스트리)엔 넣지 않음 — 구조·소유 세션 상이.
- 측정 `tools/ui_audit.py`: Edge/Chrome headless + DevTools(tornado websocket, 추가 패키지 0).
  5 scheme × (1440×900, 390×844) 지표 + 첫 화면 PNG. 단계마다 tag 추가, `--compare`로 비교.

## D7 · 숫자 표시 규칙 · 폰트 적용 범위 — 2026-09-21
- slider 자릿수 = max(step 자릿수, min(기본값 자릿수, step 자릿수 + 2)). 명시 `format` 우선, 정수 slider는 Streamlit 기본.
  예: step 1 → `40`; step 0.1·기본 86.94 → `86.94`; 계산된 기본 1326.2572434514343·step 1 → `1326.26`.
  이유: 손으로 정한 off-grid 기본값은 그대로 보이되, 계산값의 부동소수 꼬리는 막음.
- Plex Mono = hero 숫자·slider 값·눈금. ribbon 값은 Plex Sans tabular (좁은 칸에서 Mono가 줄바꿈 늘림).
- status 문자열(`resolution-limited` 등)은 Sans (숫자로 시작할 때만 Mono, `looks_numeric`).
- matplotlib 글꼴은 DejaVu Sans 유지 (woff2 불가). 재검토 P5.

## D8 · P2 셸 구현 규칙 — 2026-09-22
- **상단 바 regime**: `applies_defaults`인 첫 segmented param(FWM Mode, Λ·Rydberg·magneto Regime)을 상단 바로 이동.
  없으면(SAS) `recommended_defaults` 세트를 segmented로 — 현재 param이 한 세트와 정확히 같을 때만 그 세트 선택 표시
  (값 하나라도 바꾸면 선택 해제 = "지금 프리셋 상태 아님"을 정직하게 표시). 선택지 앞 이모지는 표시할 때 제거.
- **브랜드**: rail 상단 52 px 띠 + 상단 바 같은 높이·선 → 한 줄로 보임. 상단 바 복사본은 sidebar 접힘일 때만, 폰에선 숨김.
- **plot 제목**: 이미지에서 떼어 카드 머리의 muted 캡션으로 (ASCII→기호 복원: Ω<sub>c</sub>, µW, °C, η, →).
  D4의 "숨김" 대신 캡션 유지 — 스크린샷 출처 정보 + 파생값(Rydberg Ω_c, Λ buffer relax)이 아직 metric에 없음. P4 승격 후 재검토.
- **plot view**: carousel(3장 모두 PNG 인코딩) → 밑줄 탭 segmented, 선택된 그림만 렌더 (rerun당 savefig 3 → 1).
- **Overlay data**: 토글 → 우측 패널(2.6:1 열), plot 가림 없음. 토글 끄면 업로드 위젯이 렌더되지 않아 파일 재업로드 필요 — 수용.
- **Export**: popover. JSON 번들·CSV zip은 클릭 시 생성(`download_button` callable data, `on_click="ignore"`) → 일반 rerun에서 직렬화 0.
- **More**: `st.pills`, 기본 선택 없음. 표·진단 그림·무거운 스캔.
- **Advanced**: 버튼 "Show advanced · N". 켜면 각 그룹 안에 인라인, advanced 전용 그룹은 버튼 아래, 7개 이상이면 접힌 expander + 개수.
- **readout strip**: status → 칩 (문구로 톤: limited/required/unavailable… → 주의색), 나머지 hero(`partition_metrics`) +
  보조 4칸, 초과분 "+N more" popover = 전 metric + delta + help 표. `delta` → 보조줄.
- **CSS 주입**: `st.markdown(<style>…<span class=gabes-style-anchor>)` + `:has(.gabes-style-anchor){display:none}`.
  `st.html` style-only는 1.54에서 event container에 들어가지만 실제로 적용 안 됨(빈 element) — 사용 금지.
- **Streamlit 1.54 배치 사실**: key 준 container는 `stLayoutWrapper`로 감싸짐 → 폭·bleed·sticky는 wrapper에 (`max-width` 해제 필요).
  segmented 버튼 testid `stBaseButton-segmented_control(Active)`, pills `stBaseButton-pills(Active)`.

## D9 · P3 ScrubField 구현 규칙 — 2026-09-23
- **단위 해석은 Python 단독**: 브라우저는 사람이 친 문자열을 그대로 보내고 `gabes_ui/units.py`가 해석.
  JS에 파서 복제 없음 → 규칙 한 벌, 테스트 한 벌(`tests/test_ui_units.py` 41개).
- **접두사 분해 조건**: 남은 문자열의 머리가 알려진 기본 단위일 때만. 아니면 통째로 원자 단위.
  이래야 `dB`≠deci-B, `Torr`≠tera-orr, `cps`≠centi-ps. 홀로 쓴 `G`=가우스, `GHz`=기가.
  `°C`↔`K`는 오프셋 환산이라 접두사와 섞이면 거부(`mK` 거절). 10의 거듭제곱은 지수 정수로 계산
  (`10**(a-b)` 한 번) — 인자 두 개를 곱하고 나누면 0.5 mT가 500.00000000000006 µT가 됨.
- **표시 자릿수**: slider 포맷(D7)을 우선 쓰되, 타이핑한 값이 그 포맷으로 왕복되지 않으면
  왕복되는 최소 유효숫자로 전부 보여줌(`%.2f` 칸에 1.234567 입력 → `1.234567`). 정확 입력을 표시에서 반올림해 숨기지 않음.
- **제스처 전송 형식**: `setStateValue("value", JSON 문자열)`. 객체를 넘기면 1.54에서 Python까지 오지 않음(콜백 미발생).
  문자열 안에 일련번호 `n` 포함 — 같은 값을 두 번 보내도 "변화 없음"으로 먹히지 않게.
  종류: `v`(브라우저가 step에 맞춘 수), `t`(사람이 친 문자열), `r`(기본값 복원).
- **컴포넌트 key**: bidi component id에 `__` 금지(`BidiComponentInvalidIdError`). knob key(`scheme__param`)를
  `scrub-scheme-param`으로 접어서 사용. 값의 진실 원천은 여전히 `session_state[scheme__param]`(위젯 상태 아닌 평범한 항목)
  → preset·default 세트가 그대로 쓰고, 안 그려진 knob도 값 유지.
- **fallback**: `AppTest`는 컴포넌트 매니저를 MagicMock으로 갈아끼워 mount가 `TypeError` → 같은 key로 `st.slider`.
  프로세스당 한 번 판정하고 로그 1줄. 덕분에 fallback 경로가 `tests/test_fwm_excess_noise.py`에서 실제로 검증됨.
- **navigate-only knob 스트리밍**: 드래그 중 125 ms 간격 전송. 단 Streamlit이 실행 중인 rerun 뒤의 요청을 합치므로
  0.7 s 드래그(12회 전송)에서 실제 rerun은 1회 — 폭주하지 않음. "제스처 1회 = rerun 1회"는 결과적으로 유지.
- **help `?` 제거 범위**: ScrubField는 라벨 hover(`title` + `aria-describedby`). select·segmented는 라벨을
  직접 그리고(`gabes-knob-label`, hover) 위젯은 `label_visibility="collapsed"`. checkbox는 라벨이 클릭 영역이라 `?` 유지.
  `stTooltipIcon`은 help 붙은 *버튼*(About·SABES)도 감싸므로 glyph 수와 다름 → audit에 `help_icons`(버튼 제외) 추가.
- **Streamlit 여백 사실**: `stMarkdownContainer`에 `margin-bottom: -1rem`이 걸려 있어 rail의 16 px element gap을 상쇄함.
  직접 그린 라벨은 `margin-bottom: 0.25rem`로 4 px만 띄움.
- **모듈 분할**: `gabes_ui/controls.py`(rail 조립·`render_param`), `shell.py`(브랜드·regime/preset),
  `plotcard.py`(그림·CSV 오버레이·More·matplotlib 락). `streamlit_app.py` 1072 → 265줄 = 라우터 + 상단 바 조립 + 흐름.
  라우터(`SABES_QUERY_VALUE`)는 남김 — 아무것도 그리기 전에 돌아야 하고 `tests/test_sabes_page.py`가 순서를 검사.

## D10 · 세로(포트레이트) 데스크톱 대응 — 2026-09-23
1080×1920(모니터 회전) 기준. 폰(≤640)과 1440 사이가 비어 있었음.
- **readout strip 구분선**: `border-left` → `gap: 1px` + strip 배경색. 폭 무관 전역 적용.
  줄바꿈된 두 번째 행도 같은 선으로 나뉘고, 칸이 늘어나므로 행 끝에 빈 칸이 남지 않음. 1440 표시는 동일.
- **≤1439**: scheme 이름 칸이 먼저 줄어들어(`flex: 1 1 12rem`, 최소 9rem) 상단 바가 한 줄을 유지.
  regime 선택지가 많은 magneto(5개)는 그래도 두 줄 — 좁은 창에서는 정상 동작으로 수용.
  status 칩 칸도 늘어나게(`flex: 1 1 9rem`).
- **≤1200**: plot 머리(탭·캡션·도구)가 한 줄에 안 들어감 → 캡션이 자기 줄로 내려감(`order: 3`, 줄바꿈 허용).
- **캡션 넘침 버그**: Streamlit markdown 블록은 내용 폭을 가지므로 긴 캡션이 줄지 않고 도구 위로 겹쳐 그려짐.
  `.st-key-gabes_plothead [data-testid="stMarkdown"/"stMarkdownContainer"] { min-width: 0; max-width: 100% }`로 고정. 폭 무관.
- **≥1100 높이**: 블록 간격·plot 카드 상하 여백만 조금 키움(`clamp`).
- **남는 세로 공간은 채우지 않음**: 스펙트럼은 가로:세로 비가 고정이고 그림은 이미 열 폭을 꽉 채우므로
  높이를 더 줘도 커지지 않음. 카드를 늘려 그림을 가운데 두는 안은 1190 px짜리 빈 흰 상자가 되어 기각.
  세로 가운데 정렬은 sticky 상단 바와 본문이 560 px 떨어져 더 나쁨 → 기각.
  빈 공간은 Overlay 패널·More 표가 열리면 채워지는 작업 공간으로 둠(1080×1920에서 1140 → 462 px).
  더 채우려면 창 높이를 Python이 알아야 함(보고용 v2 컴포넌트 + rerun 1회) — 비용 있어 사용자 결정 대기.

## D11 · OD 단일 뷰·Overlay·즉시 미리보기 — 2026-10-21

직접 사용자 요청: OD/SAS는 임시로 Transmission만 표시. 팝업 없이 Overlay 개선.
드래그 중 즉시 미리보기 반영. 상태: 패치 반영.

### ⟦AI⟧ 구현 판단

- `SHOW_SAS_EXTRA_VIEWS=False`로 표시만 제한. 계산·로그 convention·내보내기 유지.
- 우측 패널 → 그래프 아래 접이식 Overlay settings. 업로드·교정·자동 Fit 유지.
  Precise alignment는 추가 접이식 영역. 자주 쓰는 X/Y 조정은 그래프 바로 아래 배치.
- Matplotlib 고정 배경 + SVG 이동 레이어. OD affine 변환, FWM TPD 커서·선택점을
  브라우저에서 갱신. 조작 종료 시 서버 동기화. 팝업·추가 plotting 의존성 없음.
- FWM canonical NF는 선형 NF 보간 후 dB 변환. 유효하지 않은 구간·스캔 밖은
  unavailable. 확정 지표·내보내기는 기존 Python 계산 사용.
- UI audit에 shadow root 탐색 추가. 이미지와 SVG에 동일 크기·높이 제한 적용.

## D12 · 안내서 꾸밈 유지 — 2026-10-21

직접 사용자 결정: 외부 피드백 문서의 D11에 해당하는 안내서의 꾸밈은 의도적으로 유지.
이 저장소의 기존 D11은 OD 미리보기 결정이므로, 안내서 예외는 D12로 연결한다.

- 정적 안내서의 그라데이션, 색 callout, 섹션 번호·카드 구성 유지 허용.
- 앱 본체 조작 화면은 기존 D2 적용.

### ⟦AI⟧ 이번 패치의 적용 범위

- 장식 유지와 별개로 중복 문구·틀린 조작 위치·현재 모델과 다른 설명 수정.
- 경고는 해석 범위에, 요약은 강조색에 배치. 작은 HTML 라벨과 대비 부족한 글자색 보완.
- 첨부 문서의 토큰·이모지 등 추가 규칙 초안 전체를 새로운 사용자 정책으로 채택한 것은 아님.

## D13 · SABES 광학 테이블 표현 — 2026-10-22

직접 사용자 요청: 기존 디자인 규약과 동일하게 적용하되 광학 테이블의 표현 완성도 기준 강화.
반복되는 `lumped`는 `*`로 대체. 선 굵기 설명은 제거하고 별표를 아직 구성하지 않은 모델의 표시로 설명.

### ⟦AI⟧ 구현 기준

- [SABES 디자인 규칙](../SABES/design_rules.md)에 glyph·광로 anchor·라벨 간격/잘림·대비·선택·좁은 화면 검수 기준 정리. 수치·검수 세부는 AI 구현 기준으로 구분.
- `*`는 부품 상세 모델 미완. 기존 투과율·기하·이상적 분기가 있어도 상세 부품 모델 완료를 뜻하지 않음. 기종 미상·클릭 가능 여부와 구분.
- 기존 광학 테이블 계획의 반복 `(lumped)`·선 굵기 범례 문구는 이 결정으로 대체. 계산·실측 기준면·광선 식별색 유지.

## D14 · 이름 붙인 DEFAULTS — 2026-10-22

직접 사용자 요청: 중복 lab reference 제거. DEFAULTS 드롭다운에 `2026-10-13 experiment`·`Sim Gold Reference` 배치.
현재 설정에 이름을 붙여 브라우저·로컬 저장, 로컬 가져오기 지원. 보정 토글명은 `Empirical gain calibration`.
이전 측정비교는 프론트엔드에서 제거하고 필요한 내부 분석만 보존.

### ⟦AI⟧ 구현 판단

- 동일 scheme 입력 전체를 저장·복원. 모드·숨김 provenance까지 포함, 파생 결과는 제외.
- 브라우저는 origin별 localStorage, 로컬은 버전·scheme 포함 JSON 다운로드. 파일시스템 직접 쓰기 권한 불필요.
- 불러온 파일은 이름·스키마·타입·유한값·범위 검증 후 한 번에 적용. 다른 scheme·알 수 없는 입력은 거절.
- 설정이 바뀌면 현재값과 일치하지 않는 프리셋 표시 해제. 같은 값의 사용자 기본값은 선택 이름 유지.
- 이전 비교는 [내부 분석](https://github.com/Shake2313/GABES-archive/blob/pre-split-2026-11-09/analysis/fwm_experiment_20261022/README.md)에 보관. 현재 물리 계산식 변경 없음.

## D15 · Conjugate gain 기본 표시 — 2026-10-22

직접 사용자 요청: `Measured-data reference only` 토글 제거. Gain calibration OFF에서도 conjugate gain 기본 표시.

### ⟦AI⟧ 구현 판단

- 이전 토글은 Advanced에서도 숨김. 저장 JSON·내부 분석 호환용 파라미터는 유지.
- 주 그래프에 probe·conjugate와 범례 상시 표시. 보정 OFF의 conjugate는 주황색 점선, ON은 기존 보정 곡선.
- 커서·선택점의 기존 line 순서 유지. Gain·NF 계산식 변경 없음.

## D16 · Atomic 표시 통일 — 2026-10-30

직접 사용자 요청: 스킴마다 다른 Atomic 표시를 OD/SAS의 Atom / Isotope / Transition line 구조로 통일. `Nat` → `Natural`.

### ⟦AI⟧ 구현 판단

- 스킴이 `ParamSpec.atom_menu` 행(원자, 동위원소, 저장값, 동반 파라미터)을 선언하고 `gabes_ui.controls`가 Atom·Isotope 두 선택기로 그림. SAS 전용 하드코딩 렌더러 제거, 프론트엔드는 물리 모름 유지.
- 저장 파라미터 계약 불변: SAS `species`+`rb_composition`, Λ `species`, Magneto `isotope`. 프리셋·저장 설정·export·계산 무변경.
- Isotope는 원자에 행이 2개 이상일 때만 표시(Cs·Generic은 숨김 = 기존 SAS 동작). 원자가 1개면 Atom 비활성 표시(Magneto `Rb`).
- 라벨 통일: Λ `Atom / isotope`·Magneto `Optical line` → `Atom`·`Transition line`. Isotope 옵션 `Natural`·`85`·`87`(SAS만 `Custom`).
- D4 감량: 행 증가(Λ·Magneto 각 1)는 기존 한 선택기 정보의 분리 표시. 새 정보 없음.
- 원자 선택기가 없는 Rydberg(⁸⁵Rb 고정)·FWM은 범위 밖. FWM은 다른 세션의 `fwm.py` 수정 진행 중.

<a id="d17"></a>
## D17 · 메인 화면에서 조건 입력과 스펙트럼 탐색 — 2026-11-04

직접 사용자 결정. OD/SAS의 기본 화면은 모델 스펙트럼 비교로 한다. 레거시 화면은 AutoOD처럼 실험 CSV를 모델과 정렬·보정·비교하는 용도로 둔다.

- 사이드바와 변수 슬라이더를 점진적으로 줄인다. 새 스킴을 적용하거나 기존 스킴을 개편할 때는 메인 화면의 **Conditions** 아래에 조건 팝오버를 배치한다. 값과 단위를 함께 표시하며, 빔의 펌프와 프로브 출력은 한 공간에서 수치로 입력한다.
- 도플러 그룹은 빠른 이동용이다. 전체 주파수에서 자유롭게 구간과 판독선을 움직일 수 있어야 한다. 구간 안에서 선을 옮기고, 구간을 옮기면 선이 함께 따라간다. 사용자 지정 구간에는 프리셋 선택 표시를 해제한다.
- 그래프에서 드래그하는 동안에는 브라우저에서 미리보기를 갱신하고, 조작을 마칠 때 선택을 한 번 확정한다. 이 제스처 처리 방식은 FWM과 다른 GABES 스펙트럼 화면에서 재사용한다.
- OD/SAS의 두 확대 패널은 투과율과 광학 깊이(OD)로 구성한다. 마우스가 가리키는 실제 주파수 표본의 값을 보여 준다. 차이 그래프는 현재 숨긴다.

2026-11-04 추가 사용자 결정. 빔 출력은 위 Conditions에서 빼고 도플러 그룹 옆의 Pump power·Probe power에 직접 입력한다.
조건 선택은 Apply 버튼 없이 즉시 반영하며, 수치는 Enter·포커스 이동 때 확정한다.
동위원소의 분율 입력은 Custom에서만 표시하고 이름은 ⁸⁵Rb fraction (Natural 0.7217)로 한다.
그래프 드래그에서는 축·라벨의 브라우저 텍스트 선택을 막고, 입력란과 표의 복사는 지원한다.

2026-11-04 추가 사용자 결정. 펌프가 꺼져 기준 곡선만 남으면 실선으로 표시한다.
펌프가 켜진 비교 화면에서는 기준 곡선을 점선으로 구별한다.
GABES 공용 드롭다운은 짧은 선택지에서 고르는 용도로 사용하며 타이핑 검색을 닫는다.
숫자 직접 입력과 방향키·Enter로 옵션을 고르는 동작은 유지한다.

### ⟦AI⟧ 3단계 G05–G08 적용

- Λ·Rydberg·Magneto·PSR도 메인 Conditions, 직접 수치 입력, 공용 구간·판독선 제스처를 사용한다. 기존 단일 조건 상세·부가 분석은 Single-condition details에서 연다.
- 각 스킴의 기존 계산과 판독을 비교 데이터로 연결한다. 프론트엔드는 물리식을 계산하지 않는다. 조건별 원래 격자를 보존하고, 판독표에는 각 곡선의 실제 표본 좌표를 표시한다. 범위 밖은 outside scan으로 구분한다.
- Λ는 결합광 세기별 투과·분산 및 EIT/AT/CPT 판독, Rydberg는 잔류폭·RF 조건과 입력 전기장/광학 피크 추정 비교, Magneto는 강도별 회전·투과와 두 종방향 영점, PSR은 가정별 잡음·RF 분석·16개 부준위 점유를 표시한다.
- 서로 다른 물리량은 단위가 명확한 패널로 분리한다. RF 로그 축과 부준위 상태명도 스킴이 선언한다. 미분해·격자 해상도 제한·모델 적용 범위는 수치와 함께 표시하고 JSON에 보존한다.
- 확대는 표본 해상도를 높이지 않는다. 조건 판독은 전체 스캔에서 얻은 값이고, 이동하는 검사 커서와 독립적임을 명시한다. CSV에는 화면 곡선의 원래 배열과 결측값을 기록한다.

<a id="d18"></a>
## D18 · 공통 Atom 팝오버와 Magneto 편광 비교 — 2026-11-05

직접 사용자 결정. 모든 스킴의 원자·셀 조건을 메인의 Atom 팝오버 하나로 모은다.

2026-11-23 후속 요청으로 FWM 스퀴징의 온도 입력을 항상 표시한다. ⟦AI⟧ 메인 Conditions의 Atom 버튼 옆에서 편집한다.

- Atom, Isotope, Transition line, Temperature, Cell length, Cell type 중 해당 스킴이 지원하는 입력만 표시한다. Temperature·Cell length는 숫자 직접 입력을 유지한다. 기존 Advanced의 같은 조건은 이곳으로 옮긴다.
- 바깥 표기는 `Atom · 85 Rb D1`, `Atom · Custom Rb D2 Buffer`처럼 짧게 한다. Custom 분율, Buffer gas 세부값, 온도·셀 길이는 팝오버 안에서 확인한다.
- Magneto의 Signal 선택은 제거하고, Magnetic field 스캔은 회전, Optical detuning 스캔은 투과율을 우선 표시한다. Show shot noise, 두 스캔 표본 수와 Vapor density는 Advanced로 옮긴다.
- Magneto의 QWP angle은 아래 비교 영역의 직접 입력으로 옮기고, 강도 비교를 편광각·전이선 비교로 바꾼다. 디자인 스킬과 PRA 81, 023416 (2010)의 Fig. 4–6을 참고하도록 요청했다.

### ⟦AI⟧ 구현 범위와 해석

- 편광각은 QWP 0·9·18·27·36·45°와 현재 입력을 기존 솔버로 계산한다. 투과율 곡선의 세로 분리는 표시용이며, 공통 척도와 각도 라벨을 붙인다. 겹쳐 보기로 전환할 수 있고 툴팁·표·내보내기에는 원래 값을 유지한다.
- 전이선 비교는 D1/D2의 전체 초미세구조 응답이며 개별 F→F′ 전이를 격리한 계산이 아니다. 기존 모델의 회전은 선형 입력에서만 지원하므로 비선형 편광의 회전을 임의 생성하지 않는다. 편광각에 따른 응답 비교는 투과율을 사용한다.
- 원문 확인 전에는 첨부 Fig. 4와 초록으로 정성적 표현을 참고했다. 2026-11-05 후속 요청에서 내장 브라우저의 기관 구독 접근으로 Fig. 4–6과 본문을 직접 확인했다. Fig. 4는 Ne 50 Torr 셀의 QWP 각도 비교, Fig. 5는 ⁸⁷Rb D1 내부의 네 F→F′ 전이 비교, Fig. 6은 순수 Rb 셀의 QWP 각도 비교다. 현재 D1/D2 비교를 Fig. 5의 구현으로 간주하지 않는다. 기존 물리 계산식과 Buffer cell 모델 범위는 유지하며 논문의 정량 재현을 주장하지 않는다.
- Shot noise를 끄면 감도 그래프·화면 판독도 숨긴다. 로그 축과 곡선 분리는 공용 그래프 모듈에서 처리하며 원래 수치 배열을 바꾸지 않는다.

<a id="d19"></a>
## D19 · SABES 화면의 공용 부품 — 2026-11-16

### ⟦AI⟧ 구현 결정

- 요약 카드 세 개는 GABES 읽기값 띠로 표시하고 SABES의 숫자·단위 문자열을 그대로 사용한다. 장치 범례와 모의 신호 안내는 SABES 스타일로 유지하고 색은 공용 테마 토큰에서 읽는다.
- 광학 테이블 편집기는 선택한 광학 소자에 따라 숫자 필드를 열고 닫는다. 세션 모델 값과 위젯 키를 분리하고 보정 모드가 꺼지면 해당 필드를 비활성화한다. 이 편집 흐름에는 현재의 숫자 입력을 사용한다.

<a id="d20"></a>
## D20 · OD/SAS 이론 계산과 펌프 없는 실험 OD 피팅 — 2026-11-20

사용자 결정. 왼쪽은 OD/SAS 이론 계산, 오른쪽은 실험 OD 피팅 전용으로 구성한다. 오른쪽에서는 펌프 변수를 숨기고 계산에서도 끈다. 왼쪽에서 입력한 펌프 값은 돌아왔을 때 복원한다. AutoOD가 더 상세하게 기술하는 단일 빔 OD 조건에서는 GABES 공용 모델로 통합한다.

⟦AI⟧ 두 보기의 영문 이름으로 **Simulate spectra**와 **Fit OD data**를 제안한다. 피팅 화면의 프로브 파워와 빔 크기는 계속 유효하다. 적용 범위·선폭 규약·기존 설정의 재현 기준은 [OD 피팅 이식안](od_sas_experimental_csv_port.md)에 기록한다.

<a id="d20-unified"></a>
### D20 개정 · OD/SAS 스펙트럼과 CSV 피팅 화면 통합 — 2026-11-24

사용자 결정. D20에서 나눴던 화면을 합친다. 선택 주파수 판독과 Model details 사이에 **Fit OD Data**를 둔다. 파일을 열면 같은 그래프에서 펌프 없는 OD를 피팅하고, 닫으면 원래 펌프 조건을 복원한다. 일반 측정 파일은 임의 X축·상대 신호로 연다. 정밀 피팅은 팝업에서 진행한다. GABES와 AutoOD 정밀 피팅의 기존 XY 범위 맞춤 자리에 선택 구간의 **Fast fitting**을 둔다.

⟦AI⟧ 비교 파일의 기록 모델·검출기 보정·주파수 기준 및 원본 측정 표본을 보존하는 D20 기준은 계속 적용한다. 전체 디자인 토큰은 D21 결정 대기다.

2026-11-25 사용자 결정. 정밀 피팅 창의 왼쪽에는 스펙트럼을, 오른쪽에는 스펙트럼 조건과 실험 곡선 정렬을 둔다. 검출기 보정과 수동 정렬을 묶었던 접이식 패널은 없앤다. 정렬에는 AutoOD처럼 슬라이더와 수치 입력을 함께 사용한다.

<a id="d21"></a>
## D21 · AutoOD 계열 시각 규약의 장기 방향과 보류 — 2026-11-20

사용자 결정. GABES 전반에 AutoOD 계열 색상과 톤온톤 타이포그래피를 적용할 계획이다. 제한된 기초 색상의 유사색 범위에서 미세한 그라데이션을 사용하고 페이지와 플롯의 캔버스는 단색으로 유지한다. 전역 디자인 토큰 변경(P0)은 보류한다.

사용자가 추후 정할 사항은 기초 색상과 강조색의 정확한 값, 제목·본문·보조 문구 사이의 명도 차, 그라데이션을 쓸 표면과 강도다. [제품 체크리스트](../checklist.json)의 `gabes-ui-cards-gradients-after-csv`에 결정 조건을 기록했다.

⟦AI⟧ 결정 전에는 D2의 현행 밝은 셸과 D20의 OD 카드 적용 범위를 기준으로 삼는다. 컴포넌트 경계의 색상 토큰, 포커스 링·플롯 색과 다크 테마 범위는 대표 화면에서 가독성을 검토할 때 함께 다룬다. 조작 도움말은 기존 라벨에서 키보드와 터치로도 열 수 있게 한다.

<a id="d22"></a>
## D22 · 정보 계층 규칙 R1–R6 채택 (Anti-AI-slop) — 2026-12-01

사용자 결정(Claude 채팅, 2026-12-01): 적용 시점은 **"규칙은 지금, 적용은 조율"**, R1은 **"제안대로 채택"**, R4는 **"유효숫자 4자리"**, R2·R3·R5·R6는 모두 채택. D4(감량 원칙)와 D7(숫자 표시 규칙)을 확장하며 번복하지 않는다. 색상·명도 토큰(D21)은 보류 상태를 유지한다.

- **R1 (상시 설명문 제거·조건부 경고 유지)**: 일반 상태의 상시 정의·설명 문장을 제거하고 툴팁·Advanced·Guide로 옮겨 한 번의 조작으로 접근 가능하게 한다. 판독 유효성, 외삽·보정 조건 변경, 미지원·누락 사유 등 조건부 경고는 메인 화면에 유지한다.
- **R2 (중복 라벨 금지)**: 이미 선택한 조건값이나 축 정보를 열 제목·축 제목에 반복하지 않는다.
- **R3 (강조 절제)**: 굵은 글씨는 섹션 제목과 핵심 수치에만 사용하며 기존 `theme.py` 토큰만 쓴다(색·명도 변경은 D21 보류 범위).
- **R4 (표시 유효숫자 4자리)**: 화면 표시 수치는 유효숫자 4자리로 통일하고 `−0`은 `0`으로 정규화한다. JSON/CSV 내보내기와 복사는 전체 정밀도를 유지한다. ⟦AI⟧ 격자 표본을 식별하는 좌표(`Sample` 열·`.mc-loc`·최적점 좌표)는 값이 아닌 식별자이므로 네이티브 격자 간격 `Δx_min`을 분해할 수 있는 `max(4, ceil(log10(|x|/Δx_min)) + 1)`자리까지 표시하고, `Sample` 열 숨김 여부는 반올림 전 원시 좌표로 판정한다.
- **R5 (조작·관측량과 참고 상수 분리)**: 핵심 조작·관측량과 참고값·셀 상수를 시각적으로 분리한다.
- **R6 (동일 물리량 수직 중복 금지)**: 같은 물리량을 세로로 중복 배치하지 않는다.

⟦AI⟧ 2단계(문서 확정)를 먼저 커밋하고, 3–4단계 코드 적용 시 공용 UI 파일(`conditions.py`, `plotcard.py`, `readout.py`, `od_measurement.py`, `od_profile_fit.py` 등)은 Codex OD와 허브 클레임 조율 후 착수한다. 계산 경로는 변경하지 않으며, `ui_audit` DOM 계약 변경 시 도구도 같은 커밋에서 갱신하고 라벨 변경 시 사용자 가이드(D12)를 동기화한다.
