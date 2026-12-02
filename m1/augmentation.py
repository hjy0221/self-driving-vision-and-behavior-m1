"""Replacement for removed ImageDataGenerator using explicit OpenCV transforms.

Retains the book's rotation, shear, shift, zoom, flip and brightness experiments.
The interpolation and random sampling are not bit-identical to legacy Keras.
"""
import cv2
import numpy as np


class ArrayAugmenter:
    def __init__(self, **options):
        self.options = options
        self.rng = np.random.default_rng(42)

    def transform(self, image):
        o, r = self.options, self.rng
        h, w = image.shape[:2]
        def shift(value, length):
            if isinstance(value, (list, tuple)):
                return float(r.choice(value))
            return float(r.uniform(-value, value)) * (length if abs(value) < 1 else 1)
        zoom = o.get("zoom_range", [1, 1])
        if isinstance(zoom, (float, int)):
            zoom = [1 - zoom, 1 + zoom]
        # Independent x/y zoom and shear around the image center.
        zx, zy = r.uniform(*zoom, size=2)
        angle = np.deg2rad(r.uniform(-o.get("rotation_range", 0), o.get("rotation_range", 0)))
        shear = np.deg2rad(r.uniform(-o.get("shear_range", 0), o.get("shear_range", 0)))
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        affine = rotation @ np.array([[zx, np.tan(shear) * zy], [0, zy]])
        center = np.array([(w - 1) / 2, (h - 1) / 2])
        delta = np.array([shift(o.get("width_shift_range", 0), w), shift(o.get("height_shift_range", 0), h)])
        matrix = np.column_stack([affine, center - affine @ center + delta]).astype(np.float32)
        result = cv2.warpAffine(image.astype(np.float32), matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if image.ndim == 3 and result.ndim == 2:
            result = result[..., None]
        if o.get("horizontal_flip") and r.random() < 0.5:
            result = result[:, ::-1]
        if o.get("vertical_flip") and r.random() < 0.5:
            result = result[::-1]
        if "brightness_range" in o:
            result = np.clip(result * r.uniform(*o["brightness_range"]), 0, 255)
        return np.ascontiguousarray(result, dtype=np.float32)

    def flow(self, images, labels=None, batch_size=32, class_weight=None):
        if not len(images):
            raise ValueError("Cannot augment an empty dataset")
        while True:
            order = self.rng.permutation(len(images))
            for start in range(0, len(images), batch_size):
                ids = order[start:start + batch_size]
                batch = np.stack([self.transform(images[i]) for i in ids])
                if labels is None:
                    yield batch
                else:
                    targets = np.asarray(labels)[ids]
                    if class_weight is None:
                        yield batch, targets
                    else:
                        weights = np.array([class_weight[int(i)] for i in np.argmax(targets, axis=-1)], dtype=np.float32)
                        yield batch, targets, weights
