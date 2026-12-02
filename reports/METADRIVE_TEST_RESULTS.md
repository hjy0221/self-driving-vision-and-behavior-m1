# MetaDrive 이식 실행 결과

Apple M1 ARM64에서 Python 3.11.18 및 MetaDrive 0.4.3으로 확인했다. 8·9장은 아래 통합 실행에서 순서대로 검증했다. 10장은 곡선 주행을 더 길게 검증하기 위해 최종 300스텝으로 따로 재실행했다.

| 검증 항목 | 결과 | 확인 내용 | 로그 |
|---|---|---|---|
| 8장 세 카메라 녹화 | PASS | 32스텝, JPEG 96개, 서로 다른 센서 시점 확인 | [원문](metadrive/ch08-09/08_record.log) |
| 8장 교재 전처리 | PASS | 조향 보정과 반전으로 200×66 이미지 192개 | [원문](metadrive/ch08-09/08_prepare.log) |
| 8장 DAVE-2 학습 | PASS | 새 녹화 자료로 축소 학습 1 epoch, 체크포인트 생성 | [원문](metadrive/ch08-09/08_train.log) |
| 8장 실시간 모델 조향 | PASS | 새 체크포인트 예측 20회 적용, 차량 약 3.62m 이동 | [원문](metadrive/ch08-09/08_drive.log) |
| 9장 학습 장면 녹화 | PASS | 동기 RGB·라벨 12쌍, 미매핑 픽셀 0개 | [원문](metadrive/ch08-09/09_record_train.log) |
| 9장 별도 맵에서 테스트 녹화 | PASS | 동기 RGB·라벨 12쌍, 미매핑 픽셀 0개 | [원문](metadrive/ch08-09/09_record_test.log) |
| 9장 FC-DenseNet 학습 | PASS | 새 녹화 자료로 축소 학습 1 epoch, 체크포인트 생성 | [원문](metadrive/ch08-09/09_train.log) |
| 9장 추론 | PASS | 별도 맵의 테스트 이미지 4개에서 예측 및 비교 이미지 저장 | [원문](metadrive/ch08-09/09_inference.log) |
| 10장 PID 3D 주행 | PASS | 300스텝, 163.58m 변위, 진행 방향 43.23° 변화, 횡오차 0.75m→0.35m | [원문](metadrive/ch10/10_pid.log) |
| 11장 시뮬레이션 LiDAR 매핑 | PASS | 120스텝, 27.89m 주행, 스캔 61개, 반사점 51,273개, 궤적 RMSE 0.059m, 점유 셀 4,177개 | [원문](metadrive/ch11/11_mapping.log) |

8·9장 [결과 JSON](metadrive/ch08-09/results.json)과 10장 [최종 결과 JSON](metadrive/ch10/results.json)에서 명령별 결과를 확인할 수 있다. 최종 10장 명령의 목표 속도는 17km/h였고 측정 속도는 약 17.00km/h였다.

11장은 M1에서 `scripts/validate_metadrive_chapters.py --chapters 11`로 실행했다. NPZ의 각 스캔 구간과 점유 셀 수, 궤적 RMSE를 다시 계산하고 지도 PNG를 OpenCV로 읽었다. 공유 ICP 코드로 합성 스캔 20개 실습과 생성형 ROS1 PointCloud2 읽기 검사도 재실행했다. [11장 결과 JSON](metadrive/ch11/results.json) · [합성 스캔 로그](metadrive/ch11/offline_regression.log) · [PointCloud2 검사 로그](metadrive/ch11/bag_regression.log)

11장 `--render` 실행에서도 M1의 MetaDrive 창에서 120스텝을 주행했다. 영상에서 스캔에 대응하는 61개 프레임을 모두 읽고 3D 화면과 지도 패널이 각각 갱신됨을 확인했다. 이 실행에서 점유 셀 4,172개와 궤적 RMSE 0.059m를 기록했다. [3D 창 실행 로그](metadrive/ch11/11_render.log)

별도 순환 시연에서는 사거리, 회전교차로, T자 교차로 및 합류, 연속 곡선의 첫 바퀴를 3D 창에서 마치고 두 번째 바퀴가 시작되는 것을 확인했다. 코스별 리셋 없이 연결된 공용 도로와 11장까지의 실습 검증은 별도 표에 기록했다. [코스별 결과 JSON](metadrive/ch11-tour/results.json) · [3D 순환 로그](metadrive/ch11-tour/first-3d-cycle.log) · [공용 도로 실습 결과](BOOK_CIRCUIT_TEST_RESULTS.md)

추가로 Panda3D 내부 키 이벤트를 사용해 3D 환경의 입력 연결을 확인했다. `R`로 녹화를 켠 실행에서 `W` 가속으로 움직이며 36장을 저장했다. `T`로 모델 조향을 켠 실행은 교재 번들 가중치의 예측을 11스텝에 적용했다. [녹화 키 로그](metadrive/keyboard/record8.log) · [모델 전환 키 로그](metadrive/keyboard/drive8.log)

초기에는 MetaDrive 기본 지형 렌더링이 도로 클래스 ID를 제공하지 않아 9장 녹화 검사가 실패했다. 시뮬레이터 지도 폴리곤을 RGB와 분할 카메라에 공통으로 렌더링해 복구했다. 10장의 초기 검사는 커브의 17km/h 목표를 고정 24km/h와 비교했고, 220스텝 시도도 뒤쪽 곡선에서 충분한 방향 변화가 있는지 확인하지 못했다. 실패 기록은 각 실행 폴더에 남아 있다. [초기 결과](metadrive/initial/results.json) · [220스텝 결과](metadrive/pid-220/results.json)

검증은 소량 녹화와 1 epoch 학습을 포함한다. 전체 학습 수렴과 장거리 자율주행 성능은 측정하지 않았다.
