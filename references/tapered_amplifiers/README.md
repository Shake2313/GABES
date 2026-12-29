# TA 자료 DB

사용자 요청일 2026-12-29. SABES 펌프와 시드가 함께 지나는 테이퍼 증폭기(TA) 모듈을 만들기 전 선행 조사. [에탈론 DB](../etalon_optics/README.md), [EOM DB](../eom_modulators/README.md)와 같은 구조.

**[오프라인 열람본](index.html)** · **[오래 볼 메모](NOTES.md)** · [자료 CSV](papers.csv) · [조건·결과 CSV](experiments.csv) · [수치·출처 CSV](observations.csv) · [주요 결과 CSV](findings.csv) · [전체 JSON](database.json)

## ⟦AI⟧ 수록 범위

자료 24건. 실험 14, 이론·실험 3, 이론 5, 업체 문서 2.

| 묶음 | 자료 | 쓰임 |
|---|---|---|
| 원자 실험용 TA의 실측 | Voigt 2001, Nyman 2006, Kangara 2014, Szonert 2022, Cruz 2006 | 포화, ASE 비율과 밀도, 파이버 필터, 운전 주의 |
| 규격 | eagleyard, Coherent, SRS LDC500 | 전류, 파워, 편광, 전류 잡음 |
| 증폭기 잡음 | Popp 2019, Loh 2011, Shtaif 1996·1998, McCoy 2005, Öhman 2003, Kiethe 2017 | 잡음 지수, 비트 잡음, 포화 억제, 광자 통계 |
| 증폭 식 | Lévèque 2010, Agrawal & Olsson 1989 | 포화 이득 |
| TA로 펌프한 FWM | Wu 2019, Wu 2020, Vogl 2012, Monsa 2026 | 시드를 가르는 위치, 초과 잡음, 스퀴징 |
| 측정과 필터 | Daffurn 2021, Cohen 2018 | ASE 비율 측정, 필터 비교 |
| 자기 발진 | Gilowski 2007 | 되먹임의 위험 |
| 자체 계산 | 고정밀 값 | 구현 대조값 |

## ⟦AI⟧ 수치 읽는 법

- ASE 비율은 파이버 앞뒤를 구분. 선 가까이의 잡음에는 밀도를 씀.
- 검수 등급은 에탈론 DB와 같음. 설계 판단이 걸린 `online_extraction` 수치는 원문 PDF로 다시 확인.
- 비공개 실험실 측정값과 견적은 싣지 않음.

[스키마](SCHEMA.md) · [검색·접근 기록](SEARCH.md) · [검수](REVIEW.md) · [검증 결과](validation.json)

## ⟦AI⟧ 재생성·검증

```powershell
python references/tapered_amplifiers/build_db.py
python references/tapered_amplifiers/build_db.py --check
python references/tapered_amplifiers/verify_db.py
```

원본은 `papers/*.json`과 `reference_values.json`. CSV·통합 JSON·HTML·manifest는 생성물.
