"""Run the actual 3D simulator and the book's data/model pipelines in order."""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import subprocess

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim-python", type=Path, default=ROOT / ".cache/metadrive-venv/bin/python")
    parser.add_argument("--book-python", type=Path, default=ROOT / ".venv/bin/python")
    parser.add_argument("--chapters", type=int, nargs="+", choices=(8, 9, 10, 11), default=(8, 9, 10, 11))
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/metadrive-validation" /
                        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    data, work = output / "recordings", output / "learning"
    sim = [str(args.sim_python.absolute()), "-u", "-m", "m1.metadrive_chapters"]
    book = [str(args.book_python.absolute()), "-u"]
    env = dict(os.environ, M1_DATA_ROOT=str(data), M1_ARTIFACTS=str(work), M1_QUICK="1",
               M1_EPOCHS="1", M1_HEADLESS="1", M1_DEVICE="auto")
    results = []

    def run(name, command, validation):
        logfile = output / f"{name}.log"
        with logfile.open("w") as log:
            print("COMMAND", command, file=log, flush=True)
            print(f"Running {name}", flush=True)
            try:
                subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                               check=True, timeout=300)
                detail = validation()
                status = "PASS"
            except (OSError, ValueError, AssertionError, subprocess.SubprocessError) as error:
                status, detail = "FAIL", str(error)
                print("FAIL", detail, file=log)
        results.append({"name": name, "status": status, "detail": detail, "log": logfile.name})
        (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
        print(f"{status} {name}: {detail}", flush=True)
        return status == "PASS"

    def summary(name):
        return json.loads((data / f"{name}.json").read_text())

    def verify_record8():
        metrics = summary("record8")
        images = sorted((data / "Chapter8/dataset_in").glob("*.jpg"))
        assert metrics["steps"] == 32 and len(images) == 96 and metrics["samples_saved"] == 96
        first = [cv2.imread(str(path)) for path in images[:3]]
        assert all(image is not None and image.shape == (180, 320, 3) for image in first)
        assert len({image.tobytes() for image in first}) == 3, "Camera views are identical"
        assert metrics["displacement_m"] > 2
        return metrics

    def verify_drive8():
        metrics = summary("drive8")
        assert metrics["steps"] == metrics["model_steering_steps"] == 20
        assert metrics["displacement_m"] > 1, metrics
        actions = np.loadtxt(data / "drive8.csv", delimiter=",", skiprows=1)[:, 6]
        assert np.any(np.abs(actions) > 0.001), "All applied steering predictions are zero"
        return metrics

    def verify_record9(split):
        metrics = summary("record9_" + split)
        folder = data / "Chapter9" / ("dataset" if split == "train" else "dataset_test")
        labels = sorted(folder.glob("**/seg_raw_*.png"))
        images = sorted(folder.glob("**/rgb_*.png"))
        assert len(labels) == len(images) == metrics["samples_saved"] == 12
        assert [item.stem.removeprefix("seg_raw_") for item in labels] == [
            item.stem.removeprefix("rgb_") for item in images]
        label = cv2.imread(str(labels[0]))
        assert label is not None and label.shape == (160, 160, 3) and not np.any(label[..., :2])
        assert np.max(label[..., 2]) <= 12
        assert metrics["semantic_pixel_counts"].get("7", 0) > 1000, metrics
        assert metrics["semantic_pixel_counts"].get("6", 0) > 1000, metrics
        # The default ego camera looks along its lane. Background in the
        # close, central portion indicates missing pavement geometry.
        assert np.mean(np.isin(label[135:155, 70:90, 2], [6, 7])) > 0.9
        assert metrics["unknown_semantic_pixels"] < 0.05 * len(labels) * 160 * 160, metrics
        return metrics

    def verify_pid():
        metrics = summary("pid10")
        drive = np.loadtxt(data / "pid10.csv", delimiter=",", skiprows=1)
        assert metrics["steps"] == 300 and metrics["displacement_m"] > 100, metrics
        assert abs(metrics["final_speed_kmh"] - metrics["final_target_kmh"]) < 3, metrics
        assert abs(metrics["final_lane_error_m"]) < 0.4, metrics
        assert abs(metrics["initial_lane_error_m"]) > 0.4, metrics
        assert max(abs(np.diff(drive[:, 6]))) <= 0.100001
        straight_motion = drive[120, 2:4] - drive[100, 2:4]
        final_motion = drive[-1, 2:4] - drive[-21, 2:4]
        headings = np.unwrap(np.arctan2([straight_motion[1], final_motion[1]],
                                        [straight_motion[0], final_motion[0]]))
        turn = float(abs(headings[1] - headings[0]))
        assert turn > 0.25, f"Expected travel through a curve, measured {turn:.3f} radians"
        metrics["course_heading_change_deg"] = float(np.degrees(turn))
        return metrics

    def file_exists(path):
        assert path.is_file() and path.stat().st_size > 0, path
        return str(path.relative_to(output))

    mapping = work / "Chapter11/metadrive"

    def verify_mapping():
        metrics = json.loads((mapping / "metrics.json").read_text())
        assert metrics["simulation_steps"] == 120 and metrics["scans"] == 61
        with np.load(mapping / "map.npz") as result:
            offsets = result["scan_offsets"]
            assert len(offsets) == metrics["scans"] + 1
            assert offsets[0] == 0 and np.min(np.diff(offsets)) >= 10
            assert offsets[-1] == len(result["scan_points"]) == metrics["laser_returns"]
            assert np.count_nonzero(result["occupancy"]) == metrics["occupied_cells"]
            errors = result["trajectory"] - result["ground_truth"]
            assert errors.shape == (metrics["scans"], 2)
            rmse = float(np.sqrt(np.mean(np.sum(errors ** 2, axis=1))))
            assert np.isclose(rmse, metrics["trajectory_rmse_m"]) and rmse < 1
        assert cv2.imread(str(mapping / "map.png")) is not None
        return metrics

    def verify_prepared():
        files = list((work / "Chapter8/dataset_out").glob("*.jpg"))
        assert len(files) == 192
        assert cv2.imread(str(files[0])).shape == (66, 200, 3)
        return {"prepared_images": len(files)}

    def verify_seg_inference():
        files = list((work / "Chapter9/dataset_out").glob("*.png"))
        assert len(files) == 4
        return {"inference_images": len(files)}

    output_args = ["--output", str(data)]
    model = work / "Chapter8/behave.keras"
    if 8 in args.chapters and run("08_record", sim + ["record8", "--auto", "--steps", "32", "--offset", "0.65",
                               "--traffic", "0.05", *output_args], verify_record8):
        if run("08_prepare", book + ["m1/Chapter8/02_prepare_dataset.py"], verify_prepared):
            if run("08_train", book + ["m1/Chapter8/03_train_behavioral_cloning_generator.py"],
                   lambda: file_exists(model)):
                run("08_drive", sim + ["drive8", "--auto", "--steps", "20", "--speed", "12",
                                       "--traffic", "0", "--model", str(model), *output_args], verify_drive8)
    if 9 in args.chapters:
        train_ok = run("09_record_train", sim + ["record9", "--steps", "12", "--split", "train",
                       "--traffic", "0.12", *output_args], lambda: verify_record9("train"))
        test_ok = run("09_record_test", sim + ["record9", "--steps", "12", "--split", "test",
                      "--map", "SC", "--seed", "1", "--traffic", "0.12",
                      *output_args], lambda: verify_record9("test"))
        if train_ok and run("09_train", book + ["m1/Chapter9/02_fc_densenet.py"],
                            lambda: file_exists(work / "Chapter9/fc_densenet.keras")) and test_ok:
            run("09_inference", book + ["m1/Chapter9/03_inference.py"], verify_seg_inference)
    if 10 in args.chapters:
        run("10_pid", sim + ["pid10", "--steps", "300", "--offset", "0.75", "--traffic", "0",
                             "--speed", "24", *output_args], verify_pid)
    if 11 in args.chapters:
        run("11_mapping", [sim[0], "-u", "-m", "m1.Chapter11.metadrive_mapping"], verify_mapping)
    print(f"Report: {output / 'results.json'}", flush=True)
    expected = sum({8: 4, 9: 4, 10: 1, 11: 1}[chapter] for chapter in set(args.chapters))
    return int(len(results) != expected or any(row["status"] != "PASS" for row in results))

if __name__ == "__main__":
    raise SystemExit(main())
