# 10장 · PID 경로 추종

[M1 환경](../README_M1.md#설치)을 준비한 뒤 저장소 루트에서 실행한다. 첫 명령은 자전거 모델의 오프라인 제어를 실행하고, 두 번째 명령은 MetaDrive에서 차량이 곡선을 따라가는 모습을 보여준다.

```bash
.venv/bin/python m1/Chapter10/02_offline_pid.py
.cache/metadrive-venv/bin/python -m m1.metadrive_chapters pid10 \
  --steps 300 --offset 0.75 --speed 24 --traffic 0
```

[실습 코드](../m1/Chapter10/) · [MetaDrive 실행 안내](../docs/METADRIVE_M1.md) · [M1 실행 기록](../reports/METADRIVE_TEST_RESULTS.md)
