# Chapter11 · M1 LiDAR 매핑

## Mac에서 시뮬레이션 LiDAR로 지도 만들기

저장소 루트에서 실행한다. 새 Mac에서는 [README_M1.md의 MetaDrive 환경](../README_M1.md#설치)을 먼저 설치한다.

```bash
.cache/metadrive-venv/bin/python -m m1.Chapter11.metadrive_mapping
open artifacts/Chapter11/metadrive/map.png
```

MetaDrive 차량이 장애물이 놓인 직선 코스를 PID로 주행한다. 수평 LiDAR가 2스텝마다 수집한 반사점으로 연속 스캔을 ICP로 정합하고 5cm 해상도의 2D 점유 셀 지도를 저장한다. 시뮬레이터가 기록한 차량 위치는 정합 이후 궤적 오차 계산과 그림의 비교선에 사용한다. 시뮬레이터는 창 없이 실행된다. 지도 PNG, 차량 좌표계의 원시 스캔과 지도가 담긴 NPZ, 검증 지표 JSON을 `artifacts/Chapter11/metadrive/`에 저장한다. 출력 위치는 `--output`으로 지정할 수 있다. [MetaDrive LiDAR 문서](https://metadrive-simulator.readthedocs.io/en/latest/sensors.html)

MetaDrive 3D 창에서 주행을 보려면 `--render`를 사용한다. 청록색 광선은 현재 스캔의 반사점 일부를 보여주며, 오른쪽 위 지도에는 전체 스캔을 정합한 결과와 추정 궤적이 갱신된다. 주행 후 `artifacts/Chapter11/metadrive_3d/`에 영상과 화면 캡처를 저장한다.

```bash
.cache/metadrive-venv/bin/python -m m1.Chapter11.metadrive_mapping --render
```

```bash
.venv/bin/python scripts/validate_metadrive_chapters.py --chapters 11
```

Apple M1의 Python 3.11.18에서 차량 물리 120스텝, 이동 거리 27.89m, 스캔 61개, 궤적 RMSE 0.059m를 확인했다. 실행 범위는 시뮬레이션의 연속 스캔을 이용한 2D 정합이다. [실행 로그와 검증 결과](../reports/METADRIVE_TEST_RESULTS.md)

## 여러 도로를 순환하는 3D 시연

```bash
.cache/metadrive-venv/bin/python -m m1.Chapter11.metadrive_tour \
  --loop --output "artifacts/Chapter11/tour-$(date +%Y%m%d-%H%M%S)"
```

한 창에서 사거리, 회전교차로, T자 교차로와 차로 합류, 연속 곡선 코스를 순서대로 주행한다. 마지막 코스가 끝나면 사거리로 돌아간다. 창을 닫거나 실행한 터미널에서 Ctrl+C를 누르면 종료한다. 첫 바퀴의 코스별 영상과 지도, 검증 지표를 저장하고 이후에는 주행 상태와 마지막으로 완료한 바퀴의 지표만 갱신한다. `--headless`로 한 바퀴를 창 없이 검증할 수 있다.

사거리, T자 교차로·합류, 연속 곡선에는 MetaDrive 교통 차량이 있다. 회전교차로는 교통량을 0으로 설정했다. 매핑에는 시뮬레이터가 분류한 고정 표지물의 LiDAR 반사점만 사용하며 차량은 동적 장애물 분류의 검증 대상에 포함하지 않는다. 연속 스캔의 ICP 추정치로 지도를 만들고 시뮬레이터 위치로 오차를 평가한다. 코스별 판정은 목적지 도착, 충돌·이탈 여부, 실제 회전과 도로 구간 수, 점유 셀 수와 주행 거리 대비 궤적 RMSE를 확인한다.

## Python 3.11 오프라인 매핑

```bash
.venv/bin/python m1/Chapter11/02_offline_mapping.py
```

기본 실행은 **합성 스캔 20개**다. nearest-neighbor 대응점·SVD 강체 ICP를 실행해 연속 프레임 변환과 궤적을 구하고 점유 지도를 작성한다. 실제로 궤적 RMSE와 출력의 유한값을 검사한다. `artifacts/Chapter11/offline_mapping.json`, `offline_map.npz`, `offline_occupancy.png`를 생성한다. 검증 범위는 연속 스캔을 정합한 2D 지도다.

실제 **디코딩된 PointCloud2** ROS1 bag이 있으면 ROS 설치 없이 replay할 수 있다.

```bash
.venv/bin/python m1/Chapter11/02_offline_mapping.py \
  --bag /path/to/decoded_points.bag --topic /os_cloud_node/points --max-scans 100
```

위 경로는 생성한 ROS1 PointCloud2 데이터로 검증했다. FLOAT32 x/y/z, row padding, endian을 처리하고 z가 −1~2m인 점을 XY로 투영한다. 실제 센서 녹화 재생은 미검증이다.
