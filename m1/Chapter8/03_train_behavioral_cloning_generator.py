# Apple M1 port of the book example.
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from m1.runtime import setup, QUICK, epochs as run_epochs, subset, limit_files, configure_tensorflow
setup(__file__)
configure_tensorflow()
import cv2
from keras.layers import Dense, Flatten, Dropout, GlobalAveragePooling2D, GlobalMaxPooling2D, BatchNormalization, Lambda, Conv2D, SpatialDropout2D, GaussianNoise, Activation, MaxPooling2D
from keras.models import Model, Sequential
from keras.callbacks import ModelCheckpoint, EarlyStopping
from keras.optimizers import Adam, Adadelta
from keras.losses import categorical_crossentropy, mean_squared_error
import sys
import glob
import keras
import numpy as np
import time
import tensorflow as tf
from m1.augmentation import ArrayAugmenter
from behavioral import expand_name, double_shuffle, shuffle

sys.path.append('../')

from m1.utils import show_history_regression


def find_files(pattern):
    files = []
    for file_name in glob.iglob(pattern, recursive=True):
        files.append(file_name)

    return files

shape = (66, 200)
num_channels = 3
files = find_files("dataset_out/**/*.jpg")
#files.extend(find_files("dataset_out/recover/*"))

def extract_image(file_name):
    return cv2.imread(file_name)

def extract_label(file_name):
    (seq, camera, steer, throttle, brake, img_type) = expand_name(file_name)

    return steer


files = limit_files(files)

idx_split = int(len(files) * 0.8)
val_size = len(files) - idx_split
def generator(ids, fn_image, fn_label, batch_size=32):
    num_samples = len(ids)
    while 1: # Loop forever so the generator never terminates
        samples_ids = shuffle(ids)  # New epoch

        for offset in range(0, num_samples, batch_size):
            batch_samples_ids = samples_ids[offset:offset + batch_size]
            batch_samples = [fn_image(x) for x in batch_samples_ids]
            batch_labels = [fn_label(x) for x in batch_samples_ids]

            yield np.array(batch_samples), np.array(batch_labels)

batch_size = 32

files = shuffle(files)

train_gen = generator(files[0:idx_split], extract_image, extract_label, batch_size)
valid_gen = generator(files[idx_split:], extract_image, extract_label, batch_size)

def Dave2():
    model = Sequential()
    model.add(keras.Input(shape=(66, 200, 3)))
    model.add(keras.layers.Rescaling(1/127.5, offset=-1))

    model.add(Conv2D(24, (5, 5), strides=(2, 2), activation='elu'))
    model.add(Conv2D(36, (5, 5), strides=(2, 2), activation='relu'))
    model.add(Conv2D(48, (5, 5), strides=(2, 2), activation='relu'))

    model.add(Conv2D(64, (3, 3), activation='relu'))
    model.add(Conv2D(64, (3, 3), activation='relu'))

    model.add(Flatten())
    model.add(Dense(1164, activation='relu'))
    model.add(Dense(100, activation='relu'))
    model.add(Dense(50, activation='relu'))
    model.add(Dense(10, activation='relu'))
    model.add(Dense(1, activation='tanh'))

    return model

checkpoint = ModelCheckpoint("behave.keras", monitor='val_loss', mode='min', verbose=1, save_best_only=True)
early_stopping = EarlyStopping(min_delta=0.00005, patience=15, verbose=1)

model = Dave2()

model.summary()

model.compile(jit_compile=False, loss=mean_squared_error, optimizer=Adam(), metrics=[keras.metrics.CosineSimilarity(name='cosine_similarity')])
start = time.time()
history_object = model.fit(train_gen, epochs=run_epochs(250), steps_per_epoch=int(np.ceil(idx_split/batch_size)), validation_data=valid_gen, validation_steps=int(np.ceil(val_size/batch_size)), shuffle=False, callbacks=[checkpoint, early_stopping], verbose=2)
end = time.time()

show_history_regression(history_object)
model = keras.models.load_model("behave.keras")

print('Saving validation')
print("Training time: ", (end-start))
