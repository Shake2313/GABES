# 빔 전파 자료 DB

사용자 요청일 2026-12-29. SABES의 광선, 가우시안, 복소장을 한 모듈로 잇기 전 선행 조사. [TA DB](../tapered_amplifiers/README.md)와 같은 구조.

**[오프라인 열람본](index.html)** · **[오래 볼 메모](NOTES.md)** · [자료 CSV](papers.csv) · [조건·결과 CSV](experiments.csv) · [수치·출처 CSV](observations.csv) · [주요 결과 CSV](findings.csv) · [전체 JSON](database.json)

## ⟦AI⟧ 수록 범위

자료 23건. 실험 2, 이론·실험 5, 이론 13, 정리 3. 원문을 읽은 것은 12건.

| 묶음 | 자료 | 쓰임 |
|---|---|---|
| 틀과 장 | Kogelnik 1966, Collins 1970, Sziklas 1974·1975, Wu 2010, Guizar-Sicairos 2004, Self 1983 | 틀 q를 따라 움직이는 격자, 초점 공식 |
| 빔 품질 | Bélanger 1991, Starikov 1982 | M² 처리 |
| 비선형 렌즈 | Bridges 1993, Magni 1993, Weaire 1979, Van Stryland | 렌즈 근사의 한계, 장 계산이 필요한 자리 |
| 뜨거운 증기와 FWM | Boyer 2007, Kelly 2025, Thachil 2025, Danaci 2016, Skupin 2007, Azam 2021, Glorieux 2025 | 교차 위상 렌즈, 두 빔의 이동, 비국소 응답 |
| 오차와 자동 선택 | Sinkin 2003, Braack 2003 | 걸음 비교, 계산 오차와 모형 오차의 구분 |
| 자체 계산 | 고정밀 값 | 구현 대조값 |

## ⟦AI⟧ 수치 읽는 법

- 반경은 모두 1/e² 세기 반경. 부호는 exp(ikz − iωt), 양의 f가 모음.
- 설계 판단이 걸린 `online_extraction`과 `metadata_only` 항목은 원문 PDF로 다시 확인.
- 비공개 실험실 측정값은 싣지 않음.

[스키마](SCHEMA.md) · [검색·접근 기록](SEARCH.md) · [검수](REVIEW.md) · [검증 결과](validation.json)

## ⟦AI⟧ 재생성·검증

```powershell
python references/beam_transport/build_db.py
python references/beam_transport/build_db.py --check
python references/beam_transport/verify_db.py
```

원본은 `papers/*.json`과 `reference_values.json`. CSV·통합 JSON·HTML·manifest는 생성물.
