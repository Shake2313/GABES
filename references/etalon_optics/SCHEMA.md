# 에탈론 광학 자료 DB 구조 · version 1

⟦AI⟧ 공통 구조는 [Rydberg DB 스키마](../rydberg_experiments/SCHEMA.md)와 같음. 아래는 다른 점만 기록.

- `study_type`에 `vendor_tool`, `vendor_document`, `textbook`, `material_data` 추가. 업체 문서와 교과서를 논문과 구분.
- `verification`에 `online_extraction` 추가. 온라인 원문을 추출 도구로 읽었고 사람이 원문 쪽을 직접 대조하지 않은 항목.
- 원자와 무관한 자료의 `species`, `line`은 `not_applicable`.
- `experiments[].kind`는 `experiment`, `theory_prediction`, `vendor_calculator_reading`, `vendor_specification`, `instrument_specification`, `material_property`.
- 수치 검사 대상은 `peak_transmission`(0 초과 100 이하 percent), `free_spectral_range`·`fwhm`(양수 GHz), `net_finesse`(양수, 무차원). `net_finesse`와 `reflectivity_finesse`는 서로 다른 수량.
- 같은 이름의 수량이 한 기록에 여러 번 나올 수 있음. 재료나 단이 다르면 `basis`에 구분.
- 로컬 원문은 `calculator_readings.json` 하나. 나머지는 `path=null`과 `access_method`, `access_note`.
