# Apple M1 port of the book example.
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from m1.runtime import setup, QUICK, epochs as run_epochs, subset, limit_files, configure_tensorflow
setup(__file__)
import cv2
import numpy as np
from m1.augmentation import ArrayAugmenter

x = np.array([cv2.resize(cv2.imread("test.jpg"), (120, 180))])

datagen = ArrayAugmenter(horizontal_flip=True)
print(x.shape)
x_augmented = next(datagen.flow(x))
print(x_augmented.shape)


def augment(images, num_samples, augmenters):
    rows = []

    for aug in augmenters:
        row = []
        iter = aug.flow(images)
        for i in range(num_samples):
          row.append(next(iter)[0].astype('uint8'))

        rows.append(cv2.hconcat(row))

    cv2.imshow("Augmented", cv2.vconcat(rows))
    cv2.waitKey(0)

augment(x, 4, [ArrayAugmenter(brightness_range=[0.1, 1.5]), ArrayAugmenter(rotation_range=60), ArrayAugmenter(width_shift_range=[-50, -25, 25, 50]), ArrayAugmenter(height_shift_range=[-75, -35, 35, 75])])
augment(x, 4, [ArrayAugmenter(shear_range=60), ArrayAugmenter(zoom_range=[0.5, 2]), ArrayAugmenter(horizontal_flip=True), ArrayAugmenter(vertical_flip=True)])
augment(x, 4, [ArrayAugmenter(brightness_range=[0.1, 1.5], rotation_range=60, width_shift_range=[-50, -25, 25, 50], horizontal_flip=True)])
#cv2.imshow("Augmented", cv2.hconcat([x[0], x_augmented[0].astype('uint8')]))
#cv2.waitKey(0)
