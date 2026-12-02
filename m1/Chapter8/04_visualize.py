"""DAVE-2 activations and input-gradient saliency, without keras-vis."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from m1.runtime import setup, configure_tensorflow
setup(__file__)
configure_tensorflow()
from m1.models import load_book_model
from m1.saliency import saliency
import cv2
import keras
import matplotlib.pyplot as plt
import numpy as np

model = load_book_model('Chapter8', 'behave')
image = cv2.imread('visual/00003048_LEFT_0.25_0.050000_0.000000_ORIG.jpg')
if image is None:
    raise FileNotFoundError('visual saliency input')
image = cv2.resize(image, (200, 66))
conv = [layer for layer in model.layers if isinstance(layer, keras.layers.Conv2D)]
dense = [layer for layer in model.layers if isinstance(layer, keras.layers.Dense)]
for layer in conv + [dense[0], dense[-1]]:
    if layer in conv:
        activation_model = keras.Model(model.inputs, layer.output)
        activation = activation_model(image[None].astype('float32'), training=False).numpy()[0]
        assert np.isfinite(activation).all()
        plt.figure(figsize=(16, 3))
        plt.imshow(np.concatenate([activation[..., i] for i in range(activation.shape[-1])],axis=1))
        plt.savefig(f'out_images/{layer.name}_activation.png');plt.close()
    heat = saliency(model, image, layer.name)
    assert heat.shape == image.shape[:2]
    plt.figure()
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.imshow(heat, alpha=0.6, cmap='hot')
    plt.savefig(f'out_images/{layer.name}_saliency.png');plt.close()
    print('Saliency:', layer.name, heat.shape, float(heat.max()))
