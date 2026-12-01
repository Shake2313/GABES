# ⟦AI⟧ SAS 피크로 스캔 주파수축 보정

SAS와 OD를 동시에 기록한 CSV에서 **한 연속 스캔 구간**의 시간축을 광주파수축으로 변환하는 실험 검증 도구. 검출기 신호는 원래 단위 그대로 출력. ⁸⁵Rb·⁸⁷Rb의 D1/D2 전이와 같은 바닥준위의 교차 피크 주파수는 GABES 원자 데이터 사용. 보정 주파수의 0은 선택한 D선의 ⁸⁵Rb 무게중심. SAS 기준광과 OD 프로브의 광주파수가 같은 측정에 적용.

## 실행

GABES 저장소 루트에서 실행. 입력은 CSV 파일 하나 이상 또는 CSV가 있는 폴더. 폴더 안의 CSV마다 피크 탐색과 보정을 따로 수행.

```powershell
python -m gabes_lab.tools.sas_frequency_calibration "<CSV 폴더>" --preset nov24
python -m gabes_lab.tools.sas_frequency_calibration "<새 CSV>" --config "<설정.json>"
```

기본 2차. `--degree 1`로 선형 비교. `--degree 3`은 피팅 기준점 5개 이상일 때 사용 가능. 그림 생략은 `--no-plot`. 같은 구간과 스캔 방향을 공유하는 파일에 한 설정 적용. 스캔 방향이 바뀌거나 모드 호핑을 지나면 파일을 해당 방향·구간 설정으로 각각 실행.

새 데이터 설정 예시. 아래 시간 창은 2026-11-24 측정 기준이므로 새 캡처에서는 SAS 파형을 보고 조정.

```json
{
  "line": "D1",
  "time_column": "x-axis",
  "time_unit": "s",
  "sas_column": "1",
  "signal_column": "3",
  "direction": "increasing",
  "branch_ms": [-47, -0.5],
  "export_ms": [-44, -0.5],
  "anchors": [
    {"isotope": "Rb85", "ground_f": 3, "excited_f": 3, "window_ms": [-47, -45]},
    {"isotope": "Rb85", "ground_f": 2, "excited_f": 2, "window_ms": [-7.6, -6.2]},
    {"isotope": "Rb85", "ground_f": 2, "excited_f": [2, 3], "window_ms": [-5.2, -4]},
    {"isotope": "Rb85", "ground_f": 2, "excited_f": 3, "window_ms": [-2.9, -1.6]}
  ]
}
```

- `branch_ms`에는 방향 반전 및 모드 홉이 없는 부분을 지정. `export_ms`는 원하는 OD 구간이며, 생략 시 해당 branch 사용. 최종 내보내기는 첫·마지막 **피팅 기준점 사이**로 제한.
- 시간 열의 단위는 `s` 또는 `ms`. 구간과 피크 좌표는 항상 ms. 하강 스캔은 `"direction": "decreasing"`.
- `window_ms`마다 고른 SAS 피크는 필터와 5점 포물선으로 중심 산출. 음의 피크는 `"polarity": "negative"`. 간격이 불규칙한 샘플이나 다른 피크 피팅에서 얻은 중심은 `window_ms` 대신 `time_ms` 입력. 그림에서 각 기준점의 배정 확인.
- 직접 전이는 기본 `fit`. 교차 피크는 두 `F′`를 배열로 입력하며 기본 `holdout`. 재현성이나 선형이 확인된 교차 피크를 기준에 포함하려면 `"role": "fit"` 명시. 독립 검증용 직접 전이는 `"role": "holdout"`. 가능한 경우 간격 큰 구간의 중간에 검증점 확보.

결과는 실행마다 `runs/sas_frequency/<실행>`. 파일별 폴더에 다음 출력.

| 파일 | 내용 |
|---|---|
| `od_input.csv` | 주파수축과 검출기 신호 2열. AutoOD에는 X 단위 `GHz`, 전압은 `Relative signal`로 입력. 기준 주파수는 ⁸⁵Rb D선 무게중심. |
| `axis.csv` | 같은 샘플의 시간, 주파수, SAS, OD 검출기 원신호. |
| `calibration.png` | SAS 파형과 피크 역할, 주파수 보정 및 구간별 선형 비교. |
| `calibration.json` | 기준점별 잔차, 검증점이 보간 범위 안인지, 최대 기준점 간격, 기울기 범위, 피팅 잔차 자유도, 한 점씩 뺀 예측 RMS(가능할 때), 구간별 선형과 최대 차이. |

`residual_mhz`는 보정 예측 − 전이 기준값. 기준점 제거 시 끝점 예측은 외삽이며, 내부 보간의 오차 막대로 해석할 수 없음. 구간별 선형과의 차이는 모델 민감도. AutoOD 상대 신호의 투과율 변환에는 별도 기준 전압이 필요할 수 있음.

## ECDL과 차수 선택

랩미팅 2026-08-14 슬라이드 3에 Littrow형 ECDL, 1차 회절 귀환, 0차 출력 표기. 정한솔 선배 제작 자료 슬라이드 7의 PC4QM은 회절격자 입사각 조절. Littrow 귀환의 중심은 `λ = 2d sin θ`. 외부 공진 조건은 `ν_q = qc/(2L_opt)`. 실측 주파수는 격자 회전, 공진기 광학 길이, 다이오드 모드의 동조 및 구동기 응답에 의존. 해당 슬라이드로 현재 스캔의 전압–변위 곡선과 회전축 치수를 정할 수 없음. [랩미팅](https://docs.google.com/presentation/d/1zjsHBdjhLhk8qGF58CL-oWxym4fn7HwZ/edit), [제작 자료](https://docs.google.com/presentation/d/13gDxTdBIdRg7jV95ntKaI8XI-KN9SvUU/edit), [ECDL 공진기와 격자 동조](https://arxiv.org/abs/2202.07762), [피에조 변위·히스테리시스](https://www.physikinstrumente.com/en/expertise/technology/piezo-technology/properties-piezo-actuators/displacement-behavior/).

3 GHz 스캔과 격자각 45°를 예로 들면, 각도가 피에조 전압에 선형일 때 Littrow 사인 항만으로 인한 기울기 변화는 약 0.0024%. 45°는 예시값. 11월 스캔의 두 기준 구간 평균 기울기는 약 68과 77 MHz/ms. 이 정도 차이를 설명할 때 구동 램프, 피에조와 마운트, 레이저 공진 조건을 함께 고려. SAS로 푸는 것은 개별 장치 상수가 아닌 해당 스캔의 유효 시간–주파수 관계.

| 모델 | 피팅점 수 | 해석 |
|---|---:|---|
| 1차 | ≥2 | 평균 기울기. 선형 가정의 비교 기준. |
| 2차 | ≥3 | 기본. 3점은 잔차 자유도 0. 내부 검증점과 기준점 분포로 평가. |
| 3차 | ≥5 | 후보. 동일 검증점에서 2차 대비 개선되는지 확인 후 사용. |

도구는 보간구간 전체에서 기울기 부호가 일정한 모델만 내보냄. SAS 기준점 사이에서 주파수가 매끄럽게 변한다는 가정 필요. 긴 공백에서는 ⁸⁷Rb를 포함한 **중간** 기준점 또는 FSR을 아는 에탈론 프린지가 주파수축 검증에 도움. [Steck ⁸⁵Rb](https://steck.us/alkalidata/rubidium85numbers.pdf), [Steck ⁸⁷Rb](https://steck.us/alkalidata/rubidium87numbers.pdf).
