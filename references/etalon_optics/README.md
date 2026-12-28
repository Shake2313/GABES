# 에탈론 광학 자료 DB

사용자 요청일 2026-12-28. SABES 시드 경로의 에탈론 모듈을 만들기 전 선행 조사. [FWM DB](../fwm_experiments/README.md)·[PSR DB](../psr_experiments/README.md)·[Rydberg DB](../rydberg_experiments/README.md)와 같은 구조.

**[오프라인 열람본](index.html)** · **[오래 볼 메모](NOTES.md)** · [자료 CSV](papers.csv) · [조건·결과 CSV](experiments.csv) · [수치·출처 CSV](observations.csv) · [주요 결과 CSV](findings.csv) · [전체 JSON](database.json)

## ⟦AI⟧ 수록 범위

자료 25건. 업체 도구 1, 업체 문서 4, 교과서 1, 재료 자료 2, 이론 2, 이론·실험 2, 리뷰 4, 실험 9.

| 묶음 | 자료 | 쓰임 |
|---|---|---|
| 업체 도구·문서 | LightMachinery 설계 도구와 안내서, AMS 배포 도면, TecOptics·PMOptics, Corning 7980 | 실무 변수, 공차, 구현 대조값 |
| 기본 이론 | Ismail 2016, Sánchez-Soto 2016, Bailén 2019, Atherton 1981, 교과서 위치 | Airy 식, finesse 정의, 결함 finesse |
| 유한 빔·기울임 | Marques 2021, Eismann 2025, Leeb 1975, RP Photonics | 각도 스펙트럼, walk-off |
| 재료 | Malitson 1965, Leviton·Frey 2008 | n, n_g, dn/dT |
| 비슷한 장치 | Sim 2025, Wang 2022, Jutisz 2025, Namazi 2017, Palittapongarnpim 2012, Higgins 2020, Ahrlichs 2013, Rukdee 2020, Fox 1995 | 단 수별 억제, 온도 계수 측정값, 단 사이 반사, FM→AM |

## ⟦AI⟧ 수치 읽는 법

- 반사율과 투과율은 파워 기준. `peak_transmission`은 percent, `free_spectral_range`와 `fwhm`은 GHz.
- 온도 튜닝 부호는 주파수 기준. 음수는 온도를 올리면 피크 주파수가 내려간다는 뜻.
- dn/dT는 진공 기준(절대)과 질소 기준(상대)이 약 1×10⁻⁶ /K 다름. `basis` 확인.
- 검수 등급. `full_text_checked`는 화면 표시값을 직접 읽고 계산으로 대조. `online_extraction`은 온라인 원문을 추출 도구로 읽음. `metadata_only`는 서지나 초록만 확인. 설계 판단이 걸린 `online_extraction` 수치는 원문 PDF로 다시 확인.
- `calculator_readings.json`은 LightMachinery 도구의 표시값을 옮긴 자체 기록. 구현 시험의 대조값.
- 비공개 실험실 측정값과 견적은 싣지 않음.

[스키마](SCHEMA.md) · [검색·접근 기록](SEARCH.md) · [검수](REVIEW.md) · [검증 결과](validation.json)

## ⟦AI⟧ 재생성·검증

```powershell
python references/etalon_optics/build_db.py
python references/etalon_optics/build_db.py --check
python references/etalon_optics/verify_db.py
```

원본은 `papers/*.json`과 `calculator_readings.json`. CSV·통합 JSON·HTML·manifest는 생성물.
