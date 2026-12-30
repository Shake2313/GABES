# BPD 자료 DB

사용자 요청일 2026-12-30. SABES 세기차 검출에 쓰는 밸런스드 검출기(PDB450A, S3883으로 다이오드 교체) 모듈을 만들기 전 선행 조사. [TA DB](../tapered_amplifiers/README.md)와 같은 구조.

**[오프라인 열람본](index.html)** · **[오래 볼 메모](NOTES.md)** · [자료 CSV](papers.csv) · [조건·결과 CSV](experiments.csv) · [수치·출처 CSV](observations.csv) · [주요 결과 CSV](findings.csv) · [전체 JSON](database.json)

## ⟦AI⟧ 수록 범위

자료 26건. 실험 15, 이론·실험 3, 이론 2, 업체 문서 6.

| 묶음 | 자료 | 쓰임 |
|---|---|---|
| 검출기 규격 | Thorlabs PDB4xx 설명서, PDB450A 웹 표 | 이득별 대역, 잡음, 출력 한계, CMRR |
| 광다이오드 | Hamamatsu S3883, Si 광다이오드 기술 문서, OSI | 감도, 정전용량, 선형성, 직렬저항 |
| TIA 이론 | Masalov 2017, Ramus 2009 | 전달 함수, 입력 환산 잡음 A + B f² |
| 빼기와 CMRR | Hobbs 1997, Chi 2011, Kumar 2012, Jin 2015, Zhang 2018 | 크기·위상 불균형, 지연, 측정법 |
| 전기 잡음의 해석 | Appel 2007 | 등가 손실 |
| FWM 검출 | Jasperse 2011, McCormick 2007·2008, Glorieux 2010·2011, Qin 2014, Sim 2025, Niu 2023 | 팔별 효율, 다이오드 교체, 기준 측정 |
| 고효율 검출 | Vahlbruch 2016, Wilken 2025 | 여유, 면 반사, 바이어스 |
| 맥락 | Gray 1998, Williams 1996 | 설계 비교, 공간전하 |
| 자체 계산 | 대조값 | 구현 대조 |

## ⟦AI⟧ 수치 읽는 법

- PDB450A 규격은 원래 다이오드(Ø0.8 mm, 0.53 A/W) 기준.
- 검수 등급은 에탈론 DB와 같음. 설계 판단이 걸린 `online_extraction` 수치는 원문 PDF로 다시 확인.
- 비공개 실험실 측정값은 싣지 않음.

[스키마](SCHEMA.md) · [검색·접근 기록](SEARCH.md) · [검수](REVIEW.md) · [검증 결과](validation.json)

## ⟦AI⟧ 재생성·검증

```powershell
python references/balanced_detectors/build_db.py
python references/balanced_detectors/build_db.py --check
python references/balanced_detectors/verify_db.py
```

원본은 `papers/*.json`과 `reference_values.json`. CSV·통합 JSON·HTML·manifest는 생성물.
