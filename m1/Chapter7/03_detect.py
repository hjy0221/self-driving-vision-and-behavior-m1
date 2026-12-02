# Apple M1 port of the book example.
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from m1.runtime import setup, QUICK, epochs as run_epochs, subset, limit_files, configure_tensorflow
setup(__file__)
configure_tensorflow()
import object_detection
import keras
from keras.applications.inception_v3 import InceptionV3, preprocess_input
import cv2
import numpy as np
from keras.applications import imagenet_utils
from keras.utils import img_to_array
from keras.utils import load_img

model_inception = InceptionV3(weights='imagenet', include_top=True, input_shape=(299,299,3))
img = cv2.resize(preprocess_input(cv2.cvtColor(cv2.imread("test.jpg"), cv2.COLOR_BGR2RGB).astype(np.float32)), (299, 299))
out_inception = model_inception.predict(np.array([img]), verbose=0)
out_inception = imagenet_utils.decode_predictions(out_inception)
print("Prediction for test.jpg: ", out_inception[0][0][1], out_inception[0][0][2], "%")
model_inception.summary()


files = limit_files(object_detection.find_files('images/*.jpg'), 2)
model_ssd = object_detection.load_ssd_coco()
model_traffic_lights = keras.models.load_model("traffic.keras")
print("Input:", model_ssd.structured_input_signature)
print("Output: ", model_ssd.structured_outputs)

for file in files:
    (img, out, file_name) = object_detection.detect_image(model_ssd, file, True, model_traffic_lights)
    print(file, out)
