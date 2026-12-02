"""Read book-supplied HDF5 weights without executing old Lambda bytecode."""
import json
from pathlib import Path
import h5py
import keras
from m1.runtime import ROOT


def load_book_model(chapter, name):
    current = Path(name + ".keras")
    if current.exists():
        return keras.models.load_model(current, compile=False)
    path = ROOT / chapter / (name + ".h5")
    with h5py.File(path) as source:
        config = json.loads(source.attrs["model_config"])
    layers = config["config"]["layers"]
    tensors = {}
    sequence = []
    model_input = None
    for item in layers:
        cls, cfg = item["class_name"], dict(item["config"])
        shape = cfg.pop("batch_input_shape", None)
        if cls == "InputLayer":
            tensor = keras.Input(batch_shape=shape, name=cfg["name"], dtype=cfg.get("dtype", "float32"))
            tensors[cfg["name"]] = tensor
            model_input = tensor
            continue
        if model_input is None:
            model_input = keras.Input(shape=shape[1:])
        if cls == "Lambda":
            # The sole Lambda in the supplied DAVE-2 model is x/127.5 - 1.
            if chapter != "Chapter8" or cfg["name"] != "lambda_1":
                raise ValueError("Unrecognized legacy Lambda; refusing bytecode deserialization")
            layer = keras.layers.Rescaling(1 / 127.5, offset=-1, name=cfg["name"])
        else:
            for key in ("renorm", "renorm_clipping", "renorm_momentum", "fused", "virtual_batch_size", "adjustment"):
                cfg.pop(key, None)
            if cls == 'SpatialDropout2D':
                # Keras 3.3 constructor no longer accepts these legacy base kwargs.
                for key in ('trainable', 'dtype', 'noise_shape'):
                    cfg.pop(key, None)
            layer = getattr(keras.layers, cls).from_config(cfg)
        if config["class_name"] == "Sequential":
            tensor = layer(sequence[-1] if sequence else model_input)
            sequence.append(tensor)
        else:
            inbound = item["inbound_nodes"][0]
            inputs = [tensors[node[0]] for node in inbound]
            tensor = layer(inputs if len(inputs) > 1 else inputs[0])
        tensors[cfg["name"]] = tensor
    model = keras.Model(model_input, tensor, name=name)
    model.load_weights(path)
    print(f"Loaded upstream weights: {path}")
    return model


def activation_model(model, name):
    return keras.Model(model.inputs, model.get_layer(name).output)
