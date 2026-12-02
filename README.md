# 자율주행차량의 비전과 행동 · Apple M1

이 저장소는 Apple M1 MacBook에서 교재의 1–11장을 실습하는 Python 3.11 포팅이다. 이미지·학습 실습은 OpenCV와 TensorFlow Metal을, 로컬 주행·녹화·LiDAR는 MetaDrive를 사용한다.

- [M1 설치와 장별 실행 방법](README_M1.md)
- [MetaDrive 주행·녹화 실습](docs/METADRIVE_M1.md) · [11장 LiDAR 지도](docs/CHAPTER11_M1.md)
- [교재 순차 실행 기록](reports/TEST_RESULTS.md) · [공용 도로 실행 기록](reports/BOOK_CIRCUIT_TEST_RESULTS.md)

## 장별 코드와 자료

| 장 | M1 실습 | 실행 코드 | 자료 또는 실행 안내 |
|---|---|---|---|
| 1장 | 이미지 처리·보행자 검출·카메라 보정 | [코드](m1/Chapter1/) | [Chapter1](Chapter1/) |
| 2장 | 시리얼 통신 에뮬레이터 | [코드](m1/Chapter2/) | [Chapter2](Chapter2/) |
| 3장 | 차선 검출과 노트북 | [코드](m1/Chapter3/) | [Chapter3](Chapter3/) |
| 4장 | MNIST LeNet 학습 | [코드](m1/Chapter4/) | [Chapter4](Chapter4/) |
| 5장 | 영상 증강과 MNIST 추론 | [코드](m1/Chapter5/) | [Chapter5](Chapter5/) |
| 6장 | CNN 개선과 특징맵 시각화 | [코드](m1/Chapter6/) | [Chapter6](Chapter6/) |
| 7장 | 객체 검출과 신호등 분류 | [코드](m1/Chapter7/) | [Chapter7](Chapter7/) |
| 8장 | 카메라 녹화와 DAVE-2 조향 | [코드](m1/Chapter8/) | [Chapter8](Chapter8/) |
| 9장 | 동기 녹화와 시맨틱 분할 | [코드](m1/Chapter9/) | [Chapter9](Chapter9/) |
| 10장 | 종·횡 PID 경로 추종 | [코드](m1/Chapter10/) | [Chapter10](Chapter10/) |
| 11장 | LiDAR 스캔 정합과 2D 지도 | [코드](m1/Chapter11/) | [Chapter11](Chapter11/) |

Packt의 [Hands-On Vision and Behavior for Self-Driving Cars](https://github.com/PacktPublishing/Hands-On-Vision-and-Behavior-for-Self-Driving-Cars) 예제를 기반으로 한다. [라이선스](LICENSE)
