"""Eager GradientTape saliency replacing unmaintained keras-vis."""
import numpy as np
import tensorflow as tf
import keras


def saliency(model, image, layer_name):
    intermediate = keras.Model(model.inputs, model.get_layer(layer_name).output)
    x = tf.convert_to_tensor(image[None], dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(x)
        activation = intermediate(x, training=False)
        objective = tf.reduce_max(activation)
    gradient = tape.gradient(objective, x)
    if gradient is None:
        raise RuntimeError("No gradient from the selected layer to the image")
    heatmap = tf.reduce_max(tf.abs(gradient[0]), axis=-1).numpy()
    if not np.isfinite(heatmap).all():
        raise ValueError("Non-finite saliency")
    return heatmap / max(float(heatmap.max()), 1e-12)
