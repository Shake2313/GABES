# EOM 자료 DB

사용자 요청일 2026-12-29. SABES 시드 경로의 EOM 모듈을 만들기 전 선행 조사. [에탈론 DB](../etalon_optics/README.md)와 같은 구조.

**[오프라인 열람본](index.html)** · **[오래 볼 메모](NOTES.md)** · [자료 CSV](papers.csv) · [조건·결과 CSV](experiments.csv) · [수치·출처 CSV](observations.csv) · [주요 결과 CSV](findings.csv) · [전체 JSON](database.json)

## ⟦AI⟧ 수록 범위

자료 29건. 업체 문서 7, 교과서 1, 재료 자료 1, 이론 3, 이론·실험 6, 리뷰 2, 실험 9.

| 묶음 | 자료 | 쓰임 |
|---|---|---|
| 업체 문서 | EOSPACE, Exail, Optilab, Jenoptik | Vπ, 삽입 손실, 편광, 광 입력 한계 |
| 신호원 | Keysight E8257D, SRS SG380 | 고조파, 위상 잡음, 레벨 정확도 |
| 시드를 EOM으로 만든 FWM 장치 | Sim 2025, Ma 2017, Ma 2018 | 캐리어 비와 스퀴징 |
| 780~795 nm 장치의 실측 | Valenzuela 2013, Deb 2012, Houtz 2009, Dammalapati 2025, Mondain 2020 | Vπ, 광굴절 손상, 차수별 비 |
| 이상에서 벗어나는 원인 | Du-Burck 2022, Gillot 2022, Kokeyama 2014, Whittaker 1985, Rogers 2010, Alibart 2016 | 편광, 잔류 세기 변조, 두 팔의 처프 |
| 측정법·상수·잡음 | Feugnet 2026, LiNbO₃ 상수, Rubiola 2009, Yuan 2020, Capmany 2010 | Vπ 측정, 편광별 지수 비, 잡음 정의 |
| 다른 방법 | 단측파대·톱니파 묶음 | 캐리어를 줄이는 대안의 한계 |
| 교과서·자체 계산 | Saleh & Teich 차례, 실습서, 고정밀 Bessel 값 | 기본식의 위치, 구현 대조값 |

## ⟦AI⟧ 수치 읽는 법

- 사이드밴드 비율은 파워 기준. Vπ는 시험 주파수와 함께 읽음.
- 검수 등급은 에탈론 DB와 같음. 설계 판단이 걸린 `online_extraction` 수치는 원문 PDF로 다시 확인.
- 비공개 실험실 측정값과 견적은 싣지 않음.

[스키마](SCHEMA.md) · [검색·접근 기록](SEARCH.md) · [검수](REVIEW.md) · [검증 결과](validation.json)

## ⟦AI⟧ 재생성·검증

```powershell
python references/eom_modulators/build_db.py
python references/eom_modulators/build_db.py --check
python references/eom_modulators/verify_db.py
```

원본은 `papers/*.json`과 `reference_values.json`. CSV·통합 JSON·HTML·manifest는 생성물.
