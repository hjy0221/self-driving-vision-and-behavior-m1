"""Explicit, reproducible input/output and device configuration."""
import os
import sys
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUICK = os.environ.get("M1_QUICK", "0") == "1"
HEADLESS = os.environ.get("M1_HEADLESS", "1") == "1"


def setup(script):
    chapter = Path(script).resolve().parent.name
    work = Path(os.environ.get("M1_ARTIFACTS", str(ROOT / "artifacts"))).expanduser().resolve() / chapter
    work.mkdir(parents=True, exist_ok=True)
    inputs = {
        "Chapter1": ["test.jpg", "ped.jpg", "in_calibration", "test_calibration"],
        "Chapter3": ["test_images_sd", "video-sd.mp4"],
        "Chapter5": ["test.jpg"],
        "Chapter7": ["test.jpg", "images", "traffic_dataset", "traffic_input_full"],
        "Chapter8": ["dataset_in", "visual"],
        "Chapter9": ["dataset", "dataset_test"],
    }
    for name in inputs.get(chapter, []):
        src = Path(os.environ.get("M1_DATA_ROOT", str(ROOT))).resolve() / chapter / name
        dst = work / name
        if dst.is_symlink() and dst.resolve() != src.resolve():
            raise RuntimeError(f"Input root changed for {dst}; select a fresh M1_ARTIFACTS directory")
        if src.exists() and not dst.exists():
            dst.symlink_to(src, target_is_directory=src.is_dir())
    for name in ["out_images", "out_hog", "out_calibration", "out_calibrated", "traffic_input_cropped"]:
        (work / name).mkdir(exist_ok=True)
    os.chdir(work)
    os.environ.setdefault("KERAS_BACKEND", "tensorflow")
    os.environ.setdefault("KERAS_HOME", str(ROOT / ".cache" / "keras"))
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")
    if HEADLESS:
        os.environ["MPLBACKEND"] = "Agg"
    random.seed(42)
    import numpy as np
    np.random.seed(42)
    # OpenCV GUI calls are replaced only for the explicitly selected headless mode.
    import cv2
    if HEADLESS:
        original_imwrite = cv2.imwrite
        def display(name, image):
            safe = "".join(c if c.isalnum() else "_" for c in name)
            original_imwrite(str(work / "out_images" / (safe + ".png")), image)
        cv2.imshow = display
        cv2.waitKey = lambda delay=0: -1
        cv2.destroyAllWindows = lambda: None
        import matplotlib.pyplot as plt
        counter = [0]
        def save_plot(*args, **kwargs):
            counter[0] += 1
            plt.savefig(work / "out_images" / f"plot_{counter[0]:03d}.png")
        plt.show = save_plot
        plt.waitforbuttonpress = save_plot
    print(f"M1 execution: {chapter}, quick={QUICK}, headless={HEADLESS}, outputs={work}", flush=True)


def configure_tensorflow():
    import tensorflow as tf
    tf.keras.utils.set_random_seed(42)
    if os.environ.get("M1_DEVICE", "auto") == "cpu":
        tf.config.set_visible_devices([], "GPU")
    tf.config.set_soft_device_placement(True)
    # Metal uses unified memory: CUDA memory-growth settings do not apply.
    print("TensorFlow", tf.__version__, "GPU:", tf.config.list_physical_devices("GPU"), flush=True)
    return tf


def subset(x_train, y_train, x_test, y_test):
    if QUICK:
        return x_train[:256], y_train[:256], x_test[:64], y_test[:64]
    return x_train, y_train, x_test, y_test


def epochs(default):
    return int(os.environ.get("M1_EPOCHS", "1" if QUICK else str(default)))


def limit_files(files, maximum=32):
    files = sorted(files)
    if not files:
        raise FileNotFoundError("No input files found; see README_M1.md for required datasets")
    return files[:maximum] if QUICK else files
