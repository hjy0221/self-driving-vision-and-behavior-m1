# Apple M1 의존성 검증

2026년 12월 2일에 Apple M1, 통합 메모리 8 GB, macOS 27.2.1에서 실행했다.

- ARM64 CPython 3.11.18을 `.runtime/`에 설치하고 `.venv/`를 구성했다. 실습 환경의 버전은 [패키지 목록](../requirements-m1.lock.txt)에 기록했다.
- TensorFlow 2.16.2, Keras 3.3.3, Metal 1.2.0을 사용했다. `m1/info.py --require-metal`로 M1에서 행렬 연산이 `/GPU:0`에 배치됨을 확인했다. [장치 기록](environment.json)
- OpenCV 4.10.0.84의 HOG 인자를 `groupThreshold`로 바꾸고 9개 조합을 실행했다.
- SSD ResNet50 FPN TF2 SavedModel을 내려받고 CPU 추론을 실행했다. [장별 실행 기록](TEST_RESULTS.md)
- Apple OpenGL에서 렌더 버퍼의 다중 샘플링을 비활성화하고 MetaDrive 0.4.3의 RGB·시맨틱 카메라와 실제 3D 창을 확인했다. [MetaDrive 실행 기록](METADRIVE_TEST_RESULTS.md)
