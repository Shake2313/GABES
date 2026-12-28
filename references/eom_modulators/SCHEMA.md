# EOM 자료 DB 구조 · version 1

⟦AI⟧ 공통 구조는 [에탈론 DB 스키마](../etalon_optics/SCHEMA.md)와 같음. 아래는 다른 점만 기록.

- `experiments[].kind`는 `experiment`, `vendor_specification`, `instrument_specification`, `material_property`.
- 수치 검사 대상은 `half_wave_voltage`(양수 V), `insertion_loss`(양수 dB), `line_power_share`(0 초과 100 이하 percent), `modulation_index`(양수, 무차원).
- `half_wave_voltage`는 시험 주파수를 조건이나 `basis`에 함께 기록. 세기 변조기는 두 팔 위상차 기준이 기본이고 논문이 다르게 쓰면 `basis`에 적음.
- 로컬 원본은 자체 계산 `reference_values.json` 하나. 나머지는 `path=null`과 `access_method`, `access_note`.
