# MetaDrive에서 Chapter8–10 실행

M1의 MetaDrive 0.4.3에서 교재의 실시간 시뮬레이터 예제 네 개를 실행한다. MetaDrive에서 경로와 물리, 카메라를 제공하고, 녹화 데이터와 모델 입출력에는 교재 형식을 사용한다.

| 교재 예제 | MetaDrive 명령 | 출력 및 동작 |
|---|---|---|
| 8장 수동 운전과 녹화 | `record8` | 좌·중앙·우 카메라와 조향·가속·제동이 담긴 JPEG 파일명 |
| 8장 학습 모델로 운전 | `drive8` | 전방 카메라로 DAVE-2 추론 후 차량에 실제 조향 입력 |
| 9장 동기 녹화 | `record9` | 같은 물리 스텝의 RGB, 클래스 ID PNG, 색상 라벨 PNG |
| 10장 경로 추종 | `pid10` | MetaDrive 경로의 웨이포인트를 따라 종·횡 PID 제어와 CSV 기록 |

기존 작업 폴더에는 Python 3.11 가상환경 두 개가 설치돼 있다. `.venv`는 기존 교재 학습에 사용하고 `.cache/metadrive-venv`는 시뮬레이션과 실시간 모델 연결에 사용한다. 새 작업 폴더에서는 [README_M1.md](../README_M1.md)의 두 환경을 만든다. 아래 명령은 모두 저장소 루트에서 실행한다.

## 8장 조향 데이터와 DAVE-2

```bash
sim=.cache/metadrive-venv/bin/python
export M1_DATA_ROOT="$PWD/artifacts/my-metadrive/recordings"
export M1_ARTIFACTS="$PWD/artifacts/my-metadrive/learning"

"$sim" -m m1.metadrive_chapters record8 --output "$M1_DATA_ROOT"
.venv/bin/python m1/Chapter8/02_prepare_dataset.py
.venv/bin/python m1/Chapter8/03_train_behavioral_cloning_generator.py
"$sim" -m m1.metadrive_chapters drive8 --output "$M1_DATA_ROOT" \
  --model "$M1_ARTIFACTS/Chapter8/behave.keras"
```

녹화 화면에서 `W/S`로 가속·제동하고 `A/D`로 조향한다. `R`로 녹화를 켜고 끄며 `Esc`로 종료한다. `record8 --auto --steps 150`을 사용하면 PID를 이용해 직접 운전하지 않고 녹화할 수 있다.

모델 주행에서는 `T`로 DAVE-2 조향을 전환하고 `W/S`로 속도를 제어한다. `drive8 --auto --steps 20 --speed 12`로 스크립트가 가속·제동을 담당하는 짧은 실행도 가능하다. `--model`을 생략하면 교재에 포함된 가중치를 사용한다. 시뮬레이터 간 조향 부호 차이는 어댑터에서 변환하고 200×133 리사이즈와 아래쪽 66행 크롭은 교재와 동일하게 적용한다. 새로 학습한 모델의 조향을 확인하려면 `--model`로 그 체크포인트를 지정한다. 짧은 데이터 수집과 학습은 연결 검증용이며 주행 성능을 평가하려면 다양한 경로에서 충분히 녹화해야 한다.

## 9장 시맨틱 분할

```bash
"$sim" -m m1.metadrive_chapters record9 --output "$M1_DATA_ROOT" \
  --split train --map SCS --steps 140
"$sim" -m m1.metadrive_chapters record9 --output "$M1_DATA_ROOT" \
  --split test --map SC --seed 1 --steps 60
.venv/bin/python m1/Chapter9/02_fc_densenet.py
.venv/bin/python m1/Chapter9/03_inference.py
```

두 카메라를 같은 위치에 두고 물리 스텝마다 함께 렌더링한다. M1에서 MetaDrive의 지형 셰이더가 도로 라벨을 반환하지 않아 시뮬레이터 지도에서 도로 면과 차선을 가져와 두 카메라에 동일한 3D 메시로 그린다. 분할 카메라는 해당 메시와 차량 등 장면의 태그를 읽는다. 색상은 교재의 13클래스로 변환하며, 원본 학습기가 읽는 PNG의 적색 채널에 클래스 ID를 담는다. 장면에 등장한 클래스만 녹화된다. 모든 녹화 파일은 `--output` 아래에 생성되며 기존 녹화 데이터 폴더를 덮어쓰지 않는다. [MetaDrive 센서 문서](https://metadrive-simulator.readthedocs.io/en/latest/sensors.html)

## 10장 종·횡 PID

```bash
"$sim" -m m1.metadrive_chapters pid10 --output "$M1_DATA_ROOT" \
  --steps 300 --offset 0.75 --speed 24 --traffic 0 --profile normal
```

교재의 최근 10개 오차를 사용하는 PID, 조향 변화량 제한, 최대 조향·가속·제동 제한을 적용했다. 입력은 MetaDrive 경로의 차선 중심 웨이포인트로 바뀌고, 제어 게인은 MetaDrive 차량 힘에 맞게 조정했다. `cautious`, `normal`, `aggressive`는 교재와 같은 최고 속도와 제한속도 여유를 사용한다. 요청한 속도는 코스 제한속도에 따라 낮아질 수 있다. `pid10.csv`에는 속도, 횡오차, 조향, 가속·제동이 남는다. 코스는 M1에서 실행한 MetaDrive 절차 생성 맵이다. [MetaDrive 액션 문서](https://metadrive-simulator.readthedocs.io/en/latest/action.html)

## 실제 순차 검증

```bash
.venv/bin/python -u scripts/validate_metadrive_chapters.py
```

[이 M1의 장별 실행 결과와 오류 로그](../reports/METADRIVE_TEST_RESULTS.md)를 확인할 수 있다. 검증 스크립트는 8–11장을 순서대로 실행하고 `artifacts/metadrive-validation/<실행 시각>/`에 개별 로그와 결과 JSON을 생성한다. `--chapters 9`처럼 특정 장만 다시 실행할 수도 있다. 학습은 몇 초 분량의 자동 녹화와 1 epoch로 검증한다. 11장에서는 차량을 자동 주행시켜 시뮬레이션 LiDAR 스캔을 정합하고 2D 지도를 생성한다. [Chapter11 실행 안내](CHAPTER11_M1.md)
