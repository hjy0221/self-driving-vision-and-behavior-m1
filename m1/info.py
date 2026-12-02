import json
import platform
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from m1.runtime import configure_tensorflow, ROOT
tf = configure_tensorflow()
import keras
import cv2
devices = tf.config.list_physical_devices("GPU")
target = "/GPU:0" if devices else "/CPU:0"
with tf.device(target):
    value = tf.ones((64, 64)) @ tf.ones((64, 64))
assert float(value[0, 0]) == 64
result = dict(python=sys.version, machine=platform.machine(), platform=platform.platform(),
              tensorflow=tf.__version__, keras=keras.__version__, opencv=cv2.__version__,
              gpus=[str(x) for x in devices], matmul_device=value.device)
print(json.dumps(result, indent=2))
(ROOT / "artifacts").mkdir(exist_ok=True)
(ROOT / "artifacts/environment.json").write_text(json.dumps(result, indent=2))
if "--require-metal" in sys.argv:
    assert devices and "GPU:0" in value.device, "Metal GPU was not available"
