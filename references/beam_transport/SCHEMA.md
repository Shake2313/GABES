# 빔 전파 자료 DB 구조 · version 1

⟦AI⟧ 공통 구조는 [에탈론 DB 스키마](../etalon_optics/SCHEMA.md)와 같음. 아래는 다른 점만 기록.

- `experiments[].kind`는 `experiment`, `theory_prediction`.
- 수치 검사 대상은 `beam_waist`, `focus_distance`, `transport_length`(양수 um, mm, m), `beam_quality_m2`(1 이상).
- 초록이나 서지만 확인한 자료의 항목은 `verification = metadata_only`.
- 로컬 원본은 자체 계산 `reference_values.json` 하나. 나머지는 `path=null`과 `access_method`, `access_note`.
