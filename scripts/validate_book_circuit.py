"""Validate chapter-specific exercises on one recorded MetaDrive circuit."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def source(env, chapter, script, log):
    command = [sys.executable, "-u", str(ROOT / f"m1/Chapter{chapter}/{script}")]
    print("COMMAND", command, file=log, flush=True)
    subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=360)


def serial_trace(recording, output):
    import serial

    rows = np.genfromtxt(recording / "drive.csv", delimiter=",", names=True)
    transcript = []
    with serial.serial_for_url("loop://", baudrate=9600, timeout=1) as port:
        for row in rows[::25]:
            message = f"{int(row['step'])},{row['steer']:.5f},{row['pedal']:.5f}\n".encode("ascii")
            assert port.write(message) == len(message)
            received = port.readline()
            assert received == message
            transcript.append(received.decode("ascii"))
    assert len(transcript) > 8
    (output / "serial.txt").write_text("".join(transcript))
    return {"verified_serial_messages": len(transcript)}


def digit_exercise(recording, models, output, chapter):
    from m1.runtime import configure_tensorflow

    configure_tensorflow()
    import keras

    files = sorted((recording / "data/signs/digit").glob("*/*.png"))
    if len(files) < 4:
        raise ValueError("The circuit recording has fewer than four digit crops")
    files = files[::max(1, len(files) // 40)]
    labels, images = [], []
    for file in files:
        gray = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
        mask = np.uint8(gray > 175) * 255
        x, y, width, height = cv2.boundingRect(mask)
        if not (width and height):
            continue
        scale = 20 / max(width, height)
        resized = cv2.resize(mask[y:y+height, x:x+width], (
            max(1, round(width * scale)), max(1, round(height * scale)),
        ), interpolation=cv2.INTER_AREA)
        digit = np.zeros((28, 28), np.float32)
        top, left = (28 - resized.shape[0]) // 2, (28 - resized.shape[1]) // 2
        digit[top:top+resized.shape[0], left:left+resized.shape[1]] = resized
        images.append(digit)
        labels.append(int(file.parent.name))

    model = keras.models.load_model(models / f"Chapter{chapter}/mnist.keras", compile=False)
    batch = np.asarray(images)[..., None]
    if chapter == 6:
        batch /= 255
    predictions = model(batch, training=False).numpy()
    assert predictions.shape == (len(images), 10) and np.isfinite(predictions).all()
    guessed = np.argmax(predictions, axis=1)
    result = {"camera_crops": len(images), "expected": labels, "predicted": guessed.tolist(),
              "accuracy_on_simulator_digits": float(np.mean(guessed == labels))}
    if chapter == 6:
        conv = next(layer for layer in model.layers if isinstance(layer, keras.layers.Conv2D))
        activations = keras.Model(model.inputs, conv.output)(batch[:1], training=False).numpy()[0]
        assert np.isfinite(activations).all()
        mosaic = np.concatenate([activations[..., n] for n in range(min(12, activations.shape[-1]))], axis=1)
        image = cv2.normalize(mosaic, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        assert cv2.imwrite(str(output / "first_layer.png"), image)
    (output / "digit_predictions.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def measured_pid(recording, output):
    rows = np.genfromtxt(recording / "drive.csv", delimiter=",", names=True)
    positions = np.column_stack((rows["x"], rows["y"]))
    distance = float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum())
    result = {
        "recorded_control_steps": len(rows), "distance_m": distance,
        "max_lateral_error_m": float(np.max(np.abs(rows["lateral_m"]))),
        "max_steering_change": float(np.max(np.abs(np.diff(rows["steer"])))),
        "road_segments": len(np.unique(rows["road"])),
    }
    assert distance > 180 and result["road_segments"] >= 5
    assert result["max_lateral_error_m"] < 0.8 and result["max_steering_change"] < 0.10001
    (output / "pid.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def mapping(recording, output):
    from m1.Chapter11.mapping import reconstruct
    from m1.Chapter11.metadrive_mapping import plot_map

    with np.load(recording / "lidar.npz") as data:
        scans = np.split(data["points"], data["offsets"][1:-1])
        truth = data["ground_truth"]
    occupancy, origin, estimate = reconstruct(scans, warm_start=True)
    rmse = float(np.sqrt(np.mean(np.sum((estimate - truth) ** 2, axis=1))))
    travel = float(np.linalg.norm(np.diff(truth, axis=0), axis=1).sum())
    occupied = int(np.count_nonzero(occupancy))
    assert occupied > 1000 and travel > 180 and rmse / travel < 0.03
    plot_map(output / "lidar_map.png", occupancy, origin, estimate, truth)
    return {"scans": len(scans), "traveled_m": travel, "trajectory_rmse_m": rmse, "occupied_cells": occupied}


def validate(chapter, recording, output, models, env, log):
    work = output / f"Chapter{chapter}"
    work.mkdir(exist_ok=True)
    if chapter == 1:
        source(env, 1, "01_images.py", log)
        files = list((work / "out_images").glob("*.jpg"))
        assert len(files) >= 4 and all(cv2.imread(str(f)) is not None for f in files)
        return {"filtered_images": len(files)}
    if chapter == 2:
        return serial_trace(recording, work)
    if chapter == 3:
        geometry = json.dumps([[215, 598], [450, 350], [565, 350], [804, 598]])
        source(env | {"M1_LANE_TRAPEZOID": geometry}, 3, "01_lane_detection.py", log)
        cap = cv2.VideoCapture(str(work / "video-sd-out.mp4"))
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        assert cap.read()[0] and frames == 30
        cap.release()
        overlays = list((work / "out_images").rglob("lanes_orig*.jpg"))
        assert len(overlays) > 0 and all(cv2.imread(str(file)) is not None for file in overlays)
        return {"rendered_lane_frames": frames, "saved_lane_detections": len(overlays),
                "camera_calibration": "circuit trapezoid"}
    if chapter in (4, 6):
        return digit_exercise(recording, models, work, chapter)
    if chapter == 5:
        source(env, 5, "01_data_augmentation.py", log)
        assert cv2.imread(str(work / "out_images/Augmented.png")) is not None
        return {"augmentation_mosaic": "out_images/Augmented.png"}
    if chapter == 7:
        data = recording / "data/Chapter7"
        if not (data / "test.jpg").exists():
            (work / "test.jpg").write_bytes(sorted((data / "images").glob("*.jpg"))[0].read_bytes())
        (work / "traffic.keras").symlink_to(models / "Chapter7/traffic.keras")
        source(env, 7, "03_detect.py", log)
        frames = list((work / "out_images").glob("frame*.jpg"))
        assert len(frames) >= 2
        return {"ssd_annotated_frames": len(frames), "accuracy_evaluation": False}
    if chapter == 8:
        raw_frames = sorted((recording / "data/Chapter8/dataset_in").glob("*_RAW.jpg"))
        if raw_frames:
            compatibility = work / "dataset_in"
            compatibility.mkdir()
            for frame in raw_frames:
                (compatibility / (frame.stem.removesuffix("_RAW") + ".jpg")).symlink_to(frame)
        for script in ("02_prepare_dataset.py", "03_train_behavioral_cloning_generator.py", "06_offline_drive.py"):
            source(env, 8, script, log)
        result = json.loads((work / "offline_steering.json").read_text())
        assert result["samples"] > 0 and (work / "behave.keras").is_file()
        return {"epochs": 1, "steering_predictions": result["samples"], "mse": result["mse"]}
    if chapter == 9:
        labels = sorted((recording / "data/Chapter9/dataset/seg_raw").glob("*.png"))
        assert len(labels) >= 8
        counts = np.bincount(np.concatenate([cv2.imread(str(p))[..., 2].ravel() for p in labels]), minlength=13)
        assert len(counts) == 13 and np.all(counts[[6, 7, 10]] > 0)
        for script in ("02_fc_densenet.py", "03_inference.py"):
            source(env, 9, script, log)
        frames = list((work / "dataset_out").glob("*.png"))
        assert len(frames) == 4 and (work / "fc_densenet.keras").is_file()
        return {"epochs": 1, "paired_training_frames": len(labels), "inference_frames": len(frames),
                "road_line_road_vehicle_pixels": counts[[6, 7, 10]].tolist()}
    if chapter == 10:
        return measured_pid(recording, work)
    return mapping(recording, work)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--models", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chapters", nargs="+", type=int, choices=range(1, 12), default=range(1, 12))
    args = parser.parse_args()
    recording, output, models = (p.expanduser().resolve() for p in (args.recording, args.output, args.models))
    if not (recording / "recording.json").is_file():
        parser.error("The circuit must finish the bounded recording before validation")
    output.mkdir(parents=True, exist_ok=False)
    env = dict(
        os.environ, M1_DATA_ROOT=str(recording / "data"), M1_ARTIFACTS=str(output),
        M1_HEADLESS="1", M1_QUICK="1", M1_EPOCHS="1", M1_DEVICE="auto",
        KERAS_HOME=str(ROOT / ".cache/keras"), MPLCONFIGDIR=str(ROOT / ".cache/matplotlib"),
        MPLBACKEND="Agg",
    )
    os.environ.update({key: env[key] for key in ("KERAS_HOME", "MPLCONFIGDIR", "MPLBACKEND")})
    results = []
    for chapter in sorted(set(args.chapters)):
        log_name = f"chapter{chapter:02d}.log"
        with (output / log_name).open("w") as log:
            try:
                detail = validate(chapter, recording, output, models, env, log)
                result = {"chapter": chapter, "status": "PASS", "detail": detail}
            except (OSError, ValueError, AssertionError, RuntimeError, subprocess.SubprocessError) as error:
                result = {"chapter": chapter, "status": "FAIL", "error": str(error) or type(error).__name__}
            print(json.dumps(result), file=log)
        result["log"] = log_name
        results.append(result)
        (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(result), flush=True)
    return int(any(row["status"] != "PASS" for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
