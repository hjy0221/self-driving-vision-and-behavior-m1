# 공용 MetaDrive 도로 실습

교재를 공부할 때는 [README_M1.md](../README_M1.md)의 순서로 장별 교재 입력과 M1 코드를 실행한다. 이 문서는 교재의 필터, 차선 검출, 모델, 제어기와 매퍼를 같은 시뮬레이터 입력으로 실행하는 추가 실습이다.

## 리셋 없이 연결된 3D 도로

저장소 루트에서 실행한다. 먼저 [MetaDrive 가상환경](../README_M1.md#설치)을 준비한다.

```bash
run="artifacts/book-circuit-$(date +%Y%m%d-%H%M%S)"
.cache/metadrive-venv/bin/python -m m1.metadrive_book \
  --loop --record-steps 480 --output "$run"
```

왕복 각 3차로의 15개 연결 구간으로 구성된 폐회로에 곡선과 연속 S자 구간이 있다. 교통 차량 30대가 물리 엔진에서 계속 이동한다. 장애물은 바리케이드, 콘, 경고 표지 등 총 214개이며, 이 중 40개는 공사 차로에 배치했다. 주행 차량은 열려 있는 차로에서 앞차와의 간격을 반영해 속도를 조절한다. 같은 시뮬레이터에서 계속 회전하며, 종료하려면 창을 닫거나 터미널에서 Ctrl+C를 누른다.

첫 녹화의 `recording.json`이 생성되면 다른 터미널에서 아래 실습을 진행할 수 있다. 영상, RGB·시맨틱 카메라 쌍, RGB에서 자른 표지 이미지, 조향·가속·제동, 수평 LiDAR를 포함한다. 이후 차량이 계속 주행하는 동안에는 `live.json`의 진행 거리와 바퀴 수만 갱신한다.

## 교재 알고리즘에 녹화 입력 연결

4장·6장·7장의 모델은 교재 예제에서 학습한 체크포인트를 사용한다. 현재 작업 폴더에서 기존 기본 학습 결과는 `artifacts/` 아래에 있다. 새 작업 폴더에서는 먼저 4–7장 모델을 생성한다.

```bash
.venv/bin/python scripts/validate_m1.py --chapters 4 6 7 --profile quick
.venv/bin/python scripts/validate_book_circuit.py "$run" \
  --models artifacts --output "${run}-labs"
```

| 장 | 같은 녹화에서 하는 실습 |
|---|---|
| 1 | 전방 RGB에 교재의 뒤집기, 블러, 밝기·대비, 감마 적용 |
| 2 | 조향·페달 로그를 PySerial의 로컬 루프백으로 송수신 |
| 3 | 전방 카메라에 맞춘 원근 입력으로 교재의 Scharr, 슬라이딩 윈도, 차선 다항식 실행 |
| 4 | MNIST로 학습한 LeNet으로 도로 숫자 표지 28×28 이미지 추론 |
| 5 | 전방 RGB에 교재의 회전·이동·밝기·반전 등 증강 적용 |
| 6 | MNIST로 학습한 개선 CNN으로 표지 추론 및 첫 합성곱 특징맵 저장 |
| 7 | 교재의 SSD·Inception 파이프라인으로 주행 화면에 객체 검출 결과 저장 |
| 8 | 세 카메라의 조향 라벨을 전처리하고, DAVE-2를 짧게 학습해 녹화 영상에서 조향 추론 |
| 9 | 같은 시각의 RGB와 시맨틱 라벨로 FC-DenseNet을 짧게 학습하고 별도 녹화 프레임에서 추론 |
| 10 | 실제 PID 주행 로그로 횡오차와 조향 변화 제한을 확인 |
| 11 | 같은 주행의 LiDAR 정합, 2D 지도 생성, 시뮬레이터 궤적으로 오차 측정 |

원본 데이터로 성능을 재현할 때는 교재의 학습 경로를 사용한다. 4·6장 표지 실험은 다른 입력 도메인에서의 추론 실습이며, 8·9장 학습 검증은 1 epoch다. 11장 지도는 고정 표지물의 반사점을 사용한 2D 지도다. [Chapter11 안내](CHAPTER11_M1.md)

[Apple M1 실행 결과와 장별 로그](../reports/BOOK_CIRCUIT_TEST_RESULTS.md)
