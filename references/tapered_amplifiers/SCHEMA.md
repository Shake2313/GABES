# TA 자료 DB 구조 · version 1

⟦AI⟧ 공통 구조는 [에탈론 DB 스키마](../etalon_optics/SCHEMA.md)와 같음. 아래는 다른 점만 기록.

- `experiments[].kind`는 `experiment`, `vendor_specification`, `instrument_specification`, `theory_prediction`.
- 수치 검사 대상은 `seed_power`, `output_power`(양수 uW, mW, W), `ase_fraction`(0 초과 100 이하 percent), `ase_density`(양수 `nW per 6 MHz` 또는 `mW/nm`).
- ASE 수치에는 파이버 앞인지 뒤인지, 분광기 한계인지를 `basis`나 실험 이름에 적음.
- 로컬 원본은 자체 계산 `reference_values.json` 하나. 나머지는 `path=null`과 `access_method`, `access_note`.
