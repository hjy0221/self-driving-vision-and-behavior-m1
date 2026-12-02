# Apple M1 실행 범위

검증 장비는 Apple M1 MacBook이며, Python 3.11과 TensorFlow Metal을 사용했다. M1 전용으로 정리한 뒤 1–11장의 quick 순차 실행 23건이 모두 통과했다. [장별 종료 코드와 로그](TEST_RESULTS.md) · [장치 및 GPU 행렬 연산 결과](environment.json)

| 장 | 검증한 실습과 입력 규모 |
|---|---|
| 1 | 정적 이미지 처리, HOG 파라미터 9조합, 교재 보정 사진의 코너 추출과 카메라 보정 |
| 2 | 시리얼 에뮬레이터의 bytes 입출력, 빈 버퍼, 닫힌 포트 처리 |
| 3 | 정적 이미지, quick 동영상 30프레임, 노트북 8개 코드 셀. 별도 full 실행에서 동영상 885프레임 처리 |
| 4 | 전체 MNIST 60,000개로 5 epochs 학습. 최고 val_accuracy 0.9804. 추가 CNN은 forward 검증 |
| 5 | 회전·이동·밝기·반전 증강과 번들 모델 추론. 전체 MNIST test 10,000개 정확도 0.9887 |
| 6 | MNIST 256/64개, 1 epoch 학습·체크포인트·시각화 및 추가 모델 12개 forward |
| 7 | SSD 추론, 신호등 4클래스 16개로 1 epoch 전이학습, 도로 이미지 추론 |
| 8 | 교재 이미지 4,090개 전처리, 32개로 DAVE-2 1 epoch 학습, 살리언시, 조향 추론 및 MetaDrive 주행 |
| 9 | 160×160 입력 8개로 FC-DenseNet 1 epoch 학습, 4개 이미지 추론과 MetaDrive 동기 녹화 |
| 10 | 로컬 자전거 모델 800스텝의 PID와 MetaDrive 곡선 주행 |
| 11 | 합성 20스캔, 생성한 ROS1 PointCloud2의 endian/row padding 처리, MetaDrive LiDAR 2D 매핑 |

8–11장의 3D 시뮬레이터 결과는 [MetaDrive 실행 기록](METADRIVE_TEST_RESULTS.md)에 있다. 한 회로의 센서와 제어 기록으로 진행한 1–11장 검사는 [공용 도로 실행 기록](BOOK_CIRCUIT_TEST_RESULTS.md)에 있다.

학습 1 epoch는 모델과 데이터 경로의 실행을 확인하는 범위다. 전체 150/250 epochs 학습, 실제 Arduino/UART 연결, 실제 LiDAR 녹화 재생은 미검증이다. 7장의 SSD 후처리와 OpenCV는 CPU를 사용한다. [집계 JSON](final_summary.json) · [실습 출력 검사](output_checks.json)
