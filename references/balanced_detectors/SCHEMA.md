# BPD 자료 DB 구조 · version 1

⟦AI⟧ 공통 구조는 [에탈론 DB 스키마](../etalon_optics/SCHEMA.md)와 같음. 아래는 다른 점만 기록.

- `experiments[].kind`는 `experiment`, `vendor_specification`, `theory_prediction`.
- 수치 검사 대상은 `transimpedance_gain`(양수 V/A), `bandwidth`(양수 MHz), `cmrr`(양수 dB), `capacitance`(양수 pF), `responsivity`(0 초과 1 이하 A/W).
- 규격서 값에는 조건(이득, 부하, 역전압, 파장)을 `conditions`나 `basis`에 적음.
- 로컬 원본은 자체 계산 `reference_values.json` 하나. 나머지는 `path=null`과 `access_method`, `access_note`.
