# Apple M1 교재 실행 및 공용 도로 검증

Apple M1 ARM64, Python 3.11.18, TensorFlow 2.16.2, Keras 3.3.3, OpenCV 4.10과 MetaDrive 0.4.3으로 2026년 12월 2일에 실행했다.

## 교재 순서로 재실행

```bash
.venv/bin/python scripts/validate_m1.py --profile quick --artifacts artifacts/book-regression
```

1–11장의 Python 실습 23건이 통과했다. MetaDrive 3D 주행과 Python 매핑도 별도로 실행했다. 축소 학습의 검증 범위는 1 epoch다. [교재 실행표와 로그](TEST_RESULTS.md) · [MetaDrive 실행표](METADRIVE_TEST_RESULTS.md)

## 연결 도로의 실제 동작

30대의 교통 차량과 장애물 214개를 배치한 MetaDrive 폐회로에서 창 없는 검증과 3D 창 실행 각각 최소 두 바퀴를 완료했다. 창 없는 실행에서 2,100스텝과 약 1,123.94m를 기록했다. 실행 중 월드 리셋, 교통 차량 교체, 차량 충돌, 공사 장애물 접촉 및 도로 이탈 검사를 통과했다. 두 바퀴 기준 최대 횡오차는 0.475m였다. [물리 실행 로그](metadrive/book-circuit/headless-two-laps.log) · [3D 창 실행 로그](metadrive/book-circuit/onscreen-two-laps.log)

3D 창에서 RGB 60세트, 대응하는 시맨틱 라벨 60개, 표지 RGB 크롭 50개와 LiDAR 스캔 480개를 저장했다. 처음 480스텝의 3D 영상은 120개 프레임으로 디코딩했다. [녹화 결과 JSON](metadrive/book-circuit/recording.json)

## 같은 녹화로 실행한 장별 보조 실습

| 장 | 결과 | 관찰한 출력 |
|---|---|---|
| 1 | PASS | 전방 카메라 이미지에 교재 필터를 적용한 이미지 4장 |
| 2 | PASS | 실제 조향·페달 로그에서 직렬 루프백 메시지 20개 왕복 |
| 3 | PASS | 교재 차선 처리 영상 30프레임 및 정합 결과 이미지 4장 |
| 4 | PASS | MNIST 기반 LeNet으로 숫자 표지 28개 추론, 표지 정확도 14.3% |
| 5 | PASS | 전방 이미지 증강 모자이크 |
| 6 | PASS | 개선 CNN의 표지 28개 추론과 첫 합성곱 특징맵, 표지 정확도 10.7% |
| 7 | PASS | SSD 객체 검출 결과 이미지 3장 저장 |
| 8 | PASS | 3카메라 전처리, DAVE-2 1 epoch 학습, 16개 오프라인 조향 추론 |
| 9 | PASS | 학습용 RGB/라벨 45쌍 중 축소 입력으로 FC-DenseNet 1 epoch 학습, 테스트 영상 4장 추론 |
| 10 | PASS | 회로 6개 구간과 271.01m에서 제어 480스텝, 최대 횡오차 0.467m |
| 11 | PASS | 스캔 480개로 2D 지도 생성, 271.01m에서 궤적 RMSE 5.94m |

4·6장의 PASS는 처음 보는 입력에 대한 모델 실행과 출력 확인을 뜻한다. 원본 학습 데이터는 MNIST/CIFAR-10 경로를 사용한다. 공용 도로에서 8장 초기 전처리는 녹화 파일명에 붙은 추가 접미사로 실패했다. 녹화 파일명 생성을 기존 MetaDrive 실습과 공유하고, 첫 녹화는 원본 파일을 유지하면서 호환 파일명으로 연결해 다시 실행했다. [초기 8장 오류](metadrive/book-circuit/chapter08-initial.log) · [재실행 8장](metadrive/book-circuit/chapter08.log) · [장별 최종 JSON](metadrive/book-circuit/results.json)
