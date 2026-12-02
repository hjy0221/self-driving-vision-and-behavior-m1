# Apple M1 MacBook 실습 환경

검증 장비는 Apple M1, 통합 메모리 8 GB, macOS 27.2.1이다. ARM64 Python 3.11.18, TensorFlow 2.16.2, Keras 3.3.3, Metal 플러그인 1.2.0, OpenCV 4.10 및 MetaDrive 0.4.3을 사용했다. TensorFlow 행렬 연산의 `/GPU:0` 실행을 확인했다. [환경 기록](reports/environment.json)

## 설치

저장소 루트에서 실행한다. 현재 Mac에 설치된 `.venv`와 `.cache/metadrive-venv`는 바로 사용할 수 있다. 환경을 새로 만들 때 아래 명령을 사용한다.

```bash
brew install python@3.11
/opt/homebrew/bin/python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python m1/info.py --require-metal

/opt/homebrew/bin/python3.11 -m venv .cache/metadrive-venv
.cache/metadrive-venv/bin/python -m pip install -r requirements-metadrive.txt
.cache/metadrive-venv/bin/python -m metadrive.pull_asset
```

`requirements-m1.lock.txt`에는 실습 환경의 패키지 버전을 기록했다. 첫 실행 때 MNIST, Inception V3, SSD 가중치를 내려받을 수 있다. TensorFlow 학습은 Metal을 사용하고, OpenCV 및 SSD의 후처리는 CPU에서 실행한다.

## 교재 순서로 실행

```bash
.venv/bin/python scripts/validate_m1.py --profile quick
.venv/bin/python scripts/validate_metadrive_chapters.py
```

첫 명령은 1–11장의 Python 실습을 장 번호 순으로 실행한다. 두 번째 명령은 8–11장의 로컬 3D 주행·녹화·LiDAR 경로를 검증한다. GUI 창과 Jupyter 커널을 사용할 수 있는 로그인 세션에서 실행한다.

| 장 | M1 실습 |
|---|---|
| 1–3 | OpenCV 이미지·보행자·카메라 보정, 시리얼 에뮬레이터, 차선 검출 및 노트북 |
| 4–7 | LeNet, 증강, CNN 학습·시각화, SSD 및 신호등 분류 |
| 8–9 | MetaDrive의 세 카메라 조향 녹화·DAVE-2, 동기 시맨틱 녹화·FC-DenseNet |
| 10 | MetaDrive 경로 추종과 로컬 자전거 모델의 종·횡 PID |
| 11 | MetaDrive 또는 합성 LiDAR의 2D ICP 정합·점유 지도, 디코딩된 PointCloud2 재생 |

```bash
# 예제 하나
.venv/bin/python scripts/validate_m1.py --chapters 3 --only 01_lane_detection.py
# 원본 교재 규모의 로컬 학습 설정
.venv/bin/python scripts/validate_m1.py --profile full --timeout 86400
# 11장 지도 생성을 3D 창에서 보기
.cache/metadrive-venv/bin/python -m m1.Chapter11.metadrive_mapping --render
```

`quick`은 축소 입력을 사용한다. M1 전용으로 정리한 뒤 1–11장 순차 검증 23건이 모두 통과했다. 6–9장 학습은 1 epoch 검증이며 4장의 전체 MNIST 5 epochs는 별도 실행했다. [Python 실행 기록](reports/TEST_RESULTS.md) · [검증 범위](reports/VALIDATION_NOTES.md) · [MetaDrive 실행 기록](reports/METADRIVE_TEST_RESULTS.md)

## 코드, 자료 및 출력

실행 코드는 `m1/ChapterN/`에 있다. 루트의 `ChapterN/`에는 예제 입력이나 실행 안내가 있다. [README의 장별 목록](README.md#장별-코드와-자료)에서 두 경로를 열 수 있다. 새 입력을 사용할 때는 `M1_DATA_ROOT/ChapterN/` 구조를 만들고 별도의 `M1_ARTIFACTS` 디렉터리를 지정한다. 학습 체크포인트, 시뮬레이션 영상과 지도는 기본적으로 Git에서 제외된 로컬 `artifacts/`에 저장한다.

- [Chapter8–10 MetaDrive 실습](docs/METADRIVE_M1.md)
- [Chapter11 LiDAR 실습](docs/CHAPTER11_M1.md)
- [교통과 공사 장애물이 있는 연속 도로 실습](docs/BOOK_CIRCUIT_M1.md) · [1–11장 연속 도로 실행 기록](reports/BOOK_CIRCUIT_TEST_RESULTS.md)
