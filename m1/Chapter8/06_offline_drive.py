"""Run the steering network on recorded frames."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from m1.runtime import setup, configure_tensorflow, limit_files
setup(__file__)
configure_tensorflow()
from m1.models import load_book_model
from behavioral import expand_name
import cv2
import numpy as np
import json

model = load_book_model('Chapter8','behave')
files = limit_files(list(Path('dataset_out').rglob('*.jpg')), 16)
predictions = []
for start in range(0, len(files), 32):
    batch = files[start:start + 32]
    images = np.stack([cv2.imread(str(p)) for p in batch]).astype('float32')
    predictions.append(model(images, training=False).numpy().reshape(-1))
steer = np.concatenate(predictions)
assert len(steer)==len(files) and np.isfinite(steer).all()
assert np.max(np.abs(steer))<=1.0001
labels = np.array([expand_name(str(f))[2] for f in files])
results={'mode':'offline inference on recorded images','samples':len(files),
         'mse':float(np.mean((labels-steer)**2)), 'predictions':steer.tolist()}
Path('offline_steering.json').write_text(json.dumps(results,indent=2))
print(json.dumps(results,indent=2))
