# 11장 · LiDAR 2D 매핑

[M1 환경](../README_M1.md#설치)을 준비한 뒤 저장소 루트에서 실행한다. 첫 명령은 합성 스캔 20개를 정합한다. 두 번째 명령은 MetaDrive에서 주행하며 LiDAR 지도와 궤적을 그린다.

```bash
.venv/bin/python m1/Chapter11/02_offline_mapping.py
.cache/metadrive-venv/bin/python -m m1.Chapter11.metadrive_mapping --render
```

[실습 코드](../m1/Chapter11/) · [지도 생성과 출력 안내](../docs/CHAPTER11_M1.md) · [M1 실행 기록](../reports/METADRIVE_TEST_RESULTS.md)
