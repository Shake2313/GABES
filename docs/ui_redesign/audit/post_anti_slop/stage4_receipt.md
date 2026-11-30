# ⟦AI⟧ 정보 계층 감사 4단계 영수증 (`post_anti_slop`, Stages 3a–3c)

> 체크리스트 `ui-anti-ai-slop-information-hierarchy` · [D22](../../decisions.md#d22) · 기준 `pre_anti_slop` (`3925303`, 2026-11-24) 대비 `post_anti_slop` (`ce244b3`, 2026-12-01).

## 적용 커밋 (공용 컴포넌트 + Rydberg R5, OD 전용 UI 미접촉)

- `8f4a602` (Stage 3a): `gabes_ui/format.py` (`display_number`, `normalize_zero`), `gabes_ui/readout.py` (`power_gain` 4유효숫자), `spectral_compare.js/css` (R1–R4, R6).
- `2e59d29` (Stage 3a fix): `formatCoord` / `gridMinStep` 원시 격자 좌표 분해능 보존, R1 보호 `sc-profile-note` 메인 화면 유지.
- `12430d5` (Stage 3b): `gabes.css` (`.g-cell-label` `400` `--g-muted`, `.g-cell-value` `600`, 전 단일조건 띠·SABES 카드 R3), `spectral_compare.js` (`cleanInputNumber` 입력 부동소수 꼬리 제거, 드래그 프리뷰 `formatCoord`), `readout.py` 구형 근사 이득 `display_number(..., 3)`, `tests/test_atom_conditions.py` `APPTEST_TIMEOUT = 15`.
- `ce244b3` (Stage 3c): `rydberg.py` (`mw_frequency_ghz` `advanced=True`), `rydberg_comparison.py` (셀·참고 상수 5종 `group="reference"`, 표시 전용 `center_display` `-0 MHz -> 0 MHz`), `spectral_compare.js/css` (`isRef` 가드로 순수 상수만 `<details class="sc-ref-group">` 분리).

## 전 스킴 전후 지표 (`ui_audit`: `pre_anti_slop` vs `post_anti_slop`)

| 스킴 | 데스크톱 plot top (px) | 데스크톱 1st screen | 모바일 plot top (px) | 1st screen 텍스트 잎 | 비고 |
|---|---:|---|---:|---:|---|
| `sas` (OD / SAS) | `376 -> 376` (`0`) | `True -> True` | `584 -> 536` (`-48`) | `29 -> 29` | OD `model_compare` R4는 Codex OD 마감 후 후속 |
| `lambda` (EIT / AT / CPT) | `836 -> 602` (`-234`) | `False -> True` | `1096 -> 861` (`-235`) | `27 -> 27` | R1·R2·R3·R4·R6 반영, 첫 화면 진입 달성 |
| `rydberg_eit` (EIT / AT) | `899 -> 623` (`-276`) | `False -> False` | `1223 -> 906` (`-317`) | `33 -> 31` | R1–R6 반영, 셀 상수·display-only 필 분리 |
| `magneto` | `648 -> 633` (`-15`) | `True -> True` | `1092 -> 1078` (`-14`) | `30 -> 30` | R1–R4 반영(미지원 사유 경고 유지) |
| `fwm` | `479 -> 479` (`0`) | `False -> False` | `633 -> 633` (`0`) | `41 -> 41` | R3(`.g-cell-label/value`)·R4(`power_gain`) 반영 |
| `psr` | `574 -> 560` (`-14`) | `True -> True` | `908 -> 893` (`-15`) | `32 -> 32` | R1–R4 반영(조건부 추정 안내 유지) |

- 초기 전송량: `1607 KB (46 req) -> 1605 KB (45 req)`.
- 원시 측정 파일: [summary.md](summary.md), [metrics.json](metrics.json). 로컬 PNG 캡처(`desktop_*.png`, `mobile_*.png`)는 저장소 크기 가드(`test_repo_size_guard.py`)에 따라 git 미추적 유지.

## R1–R6 적용 현황 및 잔여 항목

- **완료 (공용·비OD 스킴)**: R1(상시 설명문 툴팁/`<details>` 이동, 조건부 경고·Rydberg `sc-profile-note`·Magneto 미지원 사유 메인 유지), R2(단일 관측량·원시 좌표 동일 시 상수 열 숨김), R3(기존 `--g-muted` 토큰만으로 라벨 `400` / 값 `600` 계층 정정), R4(4유효숫자·`−0 -> 0`·입력창 부동소수 꼬리 제거·내보내기/복사 원본 정밀도 유지), R5(Rydberg 셀·참고 상수 5종 접힘 분리 + `mw_frequency_ghz` `Advanced` 이동), R6(`Map` 모드 상단 `Full range` 중복 개요 숨김).
- **잔여 (`in_progress` 유지 사유)**: OD/SAS `model_compare` R4 정리(`plotcard.py`, `od_measurement.py`, `model_compare.js` 등)는 Codex OD 작업공간 파일 해제 후 별도 착수 예정.

## 검증 범위

- Stage 3a: UI·SABES·spectral·readout 29개 파일 **529 passed** (`47.20 s`).
- Stage 3b: UI·SABES·spectral·atom_conditions·docs·repo-size **501 passed** (`36.05 s`, `APPTEST_TIMEOUT=15` 타임아웃 0건).
- Stage 3c: Rydberg·spectral·UI·atom_conditions·SABES **682 passed** + 가드 테스트 보강 후 `tests/test_spectral_workspace.py` **22 passed** (`4.48 s`), Rydberg EIT/AT 수치·raw 출력 bit-identical 확인.
- `ui_audit --tag post_anti_slop` (`ce244b3`) 데스크톱(1440×900)·모바일(390×844) 6개 스킴 전수 통과.
