"""MetaDrive adapters for the four live simulator examples in Chapters 8–10."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from metadrive import MetaDriveEnv
from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive.component.sensors.semantic_camera import SemanticCamera
from metadrive.constants import DEFAULT_SENSOR_HPR, DEFAULT_SENSOR_OFFSET, Semantics
from metadrive.engine.core.manual_controller import KeyboardController
from panda3d.core import ColorAttrib, Filename, FrameBufferProperties, RenderState

from m1.Chapter8.behavioral import recording_name
from m1.Chapter9.segmentation import palette
from m1.Chapter10.metadrive_pid import PROFILES, RoutePID, reference
from m1.metadrive_roads import render_roads
from m1.run_metadrive import configure_apple_silicon_rendering
from m1.runtime import ROOT, configure_tensorflow


CAMERA_NAMES = ("MAIN", "LEFT", "RIGHT")
# The book's steering labels are positive for right. MetaDrive uses positive for left.
SEMANTIC_CLASSES = {
    "UNLABELED": 0, "PEDESTRIAN": 4, "FENCE": 2, "LANE_LINE": 6,
    "CROSSWALK": 6, "ROAD": 7, "SIDEWALK": 8, "CAR": 10,
    "TRUCK": 10, "BUS": 10, "BIKE": 10, "TRAFFIC_SIGN": 12,
    "TERRAIN": 3, "SKY": 0, "TRAFFIC_LIGHT": 3,
}
PALETTE_BGR = np.asarray(palette, dtype=np.uint8)[:, ::-1]


class MacSemanticCamera(SemanticCamera):
    def _create_buffer(self, width, height, frame_buffer_property):
        properties = FrameBufferProperties(frame_buffer_property)
        # Exact label colors also require no multisampling at object boundaries.
        properties.set_multisamples(0)
        super()._create_buffer(width, height, properties)

    def _setup_effect(self):
        super()._setup_effect()
        ground_color = tuple(channel / 255 for channel in Semantics.TERRAIN.color) + (1,)
        self.get_cam().node().setTagState("BOOK_GROUND", RenderState.make(ColorAttrib.makeFlat(ground_color), 2))


def create_env(args):
    configure_apple_silicon_rendering()
    sensors = {"MAIN": (RGBCamera, 320, 180)}
    if args.command == "record8":
        sensors.update({name: (RGBCamera, 320, 180) for name in CAMERA_NAMES[1:]})
    if args.command == "record9":
        sensors = {"MAIN": (RGBCamera, 160, 160), "semantic": (MacSemanticCamera, 160, 160)}
    return MetaDriveEnv({
        "map": args.map, "start_seed": args.seed, "num_scenarios": 1,
        "random_spawn_lane_index": False, "random_agent_model": False,
        "traffic_density": args.traffic, "use_render": True,
        "image_observation": True, "image_on_cuda": False, "norm_pixel": False,
        "window_size": (960, 600), "show_logo": False, "show_interface": False,
        "show_terrain": False, "multi_thread_render": False,
        "vehicle_config": {"image_source": "MAIN", "spawn_lateral": args.offset},
        "sensors": sensors,
    })


def attach_cameras(env, names):
    for name in names:
        lateral = {"LEFT": -0.65, "RIGHT": 0.65}.get(name, 0.0)
        pose = (lateral, *DEFAULT_SENSOR_OFFSET[1:])
        env.engine.get_sensor(name).track(env.agent.origin, pose, DEFAULT_SENSOR_HPR)


def camera_frame(env, name):
    return env.engine.get_sensor(name).get_rgb_array_cpu().copy()


def save_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write {path}")


def fresh_directory(path):
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Recording already exists at {path}; choose a new --output")
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_steering_model(path):
    configure_tensorflow()
    if path:
        import keras
        return keras.models.load_model(path, compile=False)
    from m1.models import load_book_model
    return load_book_model("Chapter8", "behave")


def model_steer(model, bgr):
    batch = cv2.resize(bgr, (200, 133))[None, 67:, :, :]
    value = float(model(batch, training=False).numpy().item())
    if not np.isfinite(value):
        raise ValueError("DAVE-2 predicted non-finite steering")
    return -float(np.clip(value, -1, 1))


def remap_semantics(bgr):
    # Panda3D readback is BGR. Pack discrete colors for an exact lookup.
    codes = bgr.astype(np.uint32) @ np.array([1, 256, 65536], dtype=np.uint32)
    labels = np.full(codes.shape, 3, dtype=np.uint8)
    recognized = np.zeros(codes.shape, dtype=bool)
    for name, label in SEMANTIC_CLASSES.items():
        r, g, b = getattr(Semantics, name).color
        mask = codes == b + 256 * g + 65536 * r
        labels[mask] = label
        recognized |= mask
    raw = np.zeros_like(bgr)
    raw[..., 2] = labels
    return raw, PALETTE_BGR[labels], int((~recognized).sum())


def save_segmentation(output, split, number, rgb, raw, colored):
    suffix = f"{number:08d}.png"
    if split == "train":
        save_image(output / "rgb" / f"rgb_{suffix}", rgb)
        save_image(output / "seg_raw" / f"seg_raw_{suffix}", raw)
        save_image(output / "seg" / f"seg_{suffix}", colored)
    else:
        save_image(output / f"rgb_{suffix}", rgb)
        save_image(output / f"seg_raw_{suffix}", raw)
        save_image(output / f"seg_{suffix}", colored)


def toggle(state, key):
    state[key] = not state[key]
    print(f"{key}: {'on' if state[key] else 'off'}", flush=True)


def run(env, args, output, model):
    env.reset(seed=args.seed)
    render_roads(env)
    names = CAMERA_NAMES if args.command == "record8" else ("MAIN",)
    if args.command == "record9":
        names += ("semantic",)
    attach_cameras(env, names)
    env.engine.graphicsEngine.renderFrame()

    dt = env.config["physics_world_step_size"] * env.config["decision_repeat"]
    controller = RoutePID(dt, args.profile)
    automated = args.auto or args.command in ("record9", "pid10")
    keys = None if automated else KeyboardController(pygame_control=False)
    state = {"recording": args.auto, "model steering": args.auto}
    # Resetting mid-capture would discard the synchronized camera mount points.
    env.engine.ignore("[")
    env.engine.ignore("]")
    env.engine.ignore("r")
    if keys:
        if args.command == "record8":
            env.engine.accept("r", toggle, [state, "recording"])
            print("WASD to drive. R toggles recording. Esc finishes the recording.", flush=True)
        else:
            env.engine.accept("t", toggle, [state, "model steering"])
            print("WASD to drive. T toggles DAVE-2 steering. W/S still set the speed.", flush=True)
    env.engine.accept("escape", lambda: state.update(stop=True))

    start = np.array(env.agent.position)
    labels_seen = Counter()
    unknown_pixels = 0
    saved = 0
    applied_predictions = 0
    rows = []
    final_reason = "window closed"
    while env.engine.win.getProperties().getOpen() and not state.get("stop"):
        number = len(rows)
        if args.steps and number >= args.steps:
            final_reason = "step limit"
            break
        point, _, limit = reference(env.agent)
        if keys:
            action = keys.process_input(env.agent)
        else:
            target_speed = controller.target_speed(args.speed, limit)
            action = controller.step(env.agent, target_speed, point)
        if model is not None and state["model steering"]:
            action[0] = model_steer(model, camera_frame(env, "MAIN"))
            applied_predictions += 1
        _, _, terminated, truncated, info = env.step(action)
        # All camera buffers are rendered together at the new physics pose.
        if args.command in ("record8", "record9") and (state["recording"] or args.command == "record9"):
            env.engine.graphicsEngine.renderFrame()
        if args.command == "record8" and state["recording"]:
            for name in names:
                save_image(output / recording_name(number, name, action), camera_frame(env, name))
                saved += 1
        elif args.command == "record9":
            native = camera_frame(env, "semantic")
            if number == 0:
                save_image(args.output / f"record9_{args.split}_native_palette.png", native)
            raw, colored, unknown = remap_semantics(native)
            save_segmentation(output, args.split, number, camera_frame(env, "MAIN"), raw, colored)
            ids, counts = np.unique(raw[..., 2], return_counts=True)
            labels_seen.update(dict(zip(map(int, ids), map(int, counts))))
            unknown_pixels += unknown
            saved += 1
        _, lateral, _ = reference(env.agent)
        x, y = env.agent.position
        rows.append((number + 1, (number + 1) * dt, x, y, env.agent.speed_km_h, lateral, *action))
        if terminated or truncated:
            final_reason = next((key for key in ("arrive_dest", "crash_vehicle", "crash_object", "out_of_road")
                                 if info.get(key)), "episode ended")
            break

    if not rows:
        raise RuntimeError("The simulator closed before the first step")
    if not np.isfinite(rows).all():
        raise RuntimeError("Vehicle telemetry contains non-finite values")
    result = {
        "mode": args.command, "map": args.map, "seed": args.seed,
        "steps": len(rows), "reason": final_reason, "samples_saved": saved,
        "model_steering_steps": applied_predictions,
        "displacement_m": float(np.linalg.norm(np.array(env.agent.position) - start)),
        "final_speed_kmh": float(env.agent.speed_km_h),
        "initial_lane_error_m": float(rows[0][5]), "final_lane_error_m": float(rows[-1][5]),
    }
    if args.command == "record9":
        result.update(semantic_pixel_counts=dict(labels_seen), unknown_semantic_pixels=unknown_pixels)
    if automated:
        result["final_target_kmh"] = target_speed
    args.output.mkdir(parents=True, exist_ok=True)
    name = f"{args.command}_{args.split}" if args.command == "record9" else args.command
    with (args.output / f"{name}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("step", "seconds", "x_m", "y_m", "speed_kmh", "lane_error_m", "steer_left", "throttle_brake"))
        writer.writerows(rows)
    window = env.engine.win
    if window and window.getProperties().getOpen():
        window.getScreenshot().write(Filename.fromOsSpecific(str(args.output / f"{name}.png")))
    (args.output / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("record8", "drive8", "record9", "pid10"))
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/metadrive-chapters")
    parser.add_argument("--auto", action="store_true", help="Scripted throttle and steering for Ch8 recording, or throttle only with DAVE-2")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--map", default="SCS", help="MetaDrive block sequence")
    parser.add_argument("--traffic", type=float, default=0.05)
    parser.add_argument("--offset", type=float, default=0.0, help="Initial lane offset in meters")
    parser.add_argument("--speed", type=float, default=24.0, help="Automatic target speed (km/h)")
    parser.add_argument("--profile", choices=PROFILES, default="normal")
    parser.add_argument("--split", choices=("train", "test"), default="train", help="Chapter 9 dataset split")
    parser.add_argument("--model", type=Path, help="Chapter 8 native .keras model; defaults to bundled book weights")
    args = parser.parse_args()
    if args.steps is None:
        if args.command == "pid10":
            args.steps = 300
        elif args.auto or args.command == "record9":
            args.steps = 180
    if (args.steps is not None and args.steps <= 0) or args.speed <= 0 or not 0 <= args.traffic <= 1:
        parser.error("Use positive steps/speed and traffic between 0 and 1")
    if args.model and args.command != "drive8":
        parser.error("--model applies to drive8")
    args.output = args.output.expanduser().resolve()
    output = args.output
    if args.command == "record8":
        output = fresh_directory(args.output / "Chapter8" / "dataset_in")
    if args.command == "record9":
        dataset = "dataset" if args.split == "train" else "dataset_test"
        output = fresh_directory(args.output / "Chapter9" / dataset)
    model = load_steering_model(args.model) if args.command == "drive8" else None
    env = create_env(args)
    try:
        run(env, args, output, model)
    finally:
        env.close()


if __name__ == "__main__":
    main()
