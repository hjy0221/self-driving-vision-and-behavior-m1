"""Keep one MetaDrive circuit running and collect chapter-compatible inputs."""

import argparse
import csv
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np

from m1.Chapter8.behavioral import recording_name
from m1.Chapter10.metadrive_pid import RoutePID, reference
from m1.runtime import ROOT


def create_world(render):
    from m1.metadrive_circuit import CircuitEnv, circuit_roads

    config = {
        "map": "S", "num_scenarios": 1, "start_seed": 0, "store_map": False,
        "use_render": render, "image_observation": render, "norm_pixel": False,
        "traffic_density": 0.20, "accident_prob": 0, "random_spawn_lane_index": False,
        "random_agent_model": False, "show_terrain": False, "show_fps": False,
        "show_interface": False, "show_logo": False, "camera_height": 7.0,
        "camera_dist": 12, "window_size": (960, 540),
        "vehicle_config": {"destination": circuit_roads()[4].end_node},
    }
    if render:
        from metadrive.component.sensors.rgb_camera import RGBCamera

        from m1.metadrive_chapters import MacSemanticCamera
        from m1.run_metadrive import configure_apple_silicon_rendering

        configure_apple_silicon_rendering()
        config["sensors"] = {
            "MAIN": (RGBCamera, 640, 360), "LEFT": (RGBCamera, 320, 180),
            "RIGHT": (RGBCamera, 320, 180), "semantic": (MacSemanticCamera, 640, 360),
        }
        config["vehicle_config"]["image_source"] = "MAIN"
    return CircuitEnv(config)


class CircuitRecording:
    """One bounded recording. The circuit can keep running after it closes."""

    def __init__(self, output, steps, screen, fps):
        from metadrive.constants import CollisionGroup

        self.output, self.steps = output, steps
        self.data = output / "data"
        self.screen = screen
        self.frames = 0
        self.sign_samples = 0
        self.semantic_frames = 0
        self.scans, self.positions = [], []
        self.angles = np.linspace(0, 2 * np.pi, 1080, endpoint=False)
        self.directions = np.column_stack((np.cos(self.angles), np.sin(self.angles)))
        self.static_mask = CollisionGroup.TrafficObject
        self.capture = cv2.VideoWriter(str(output / "drive.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (960, 540)) if screen else None
        (self.data / "Chapter3/test_images_sd").mkdir(parents=True)
        self.lanes = cv2.VideoWriter(
            str(self.data / "Chapter3/video-sd.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 15, (1024, 600),
        ) if screen else None
        if screen and not (self.capture.isOpened() and self.lanes.isOpened()):
            raise RuntimeError("Cannot initialize MP4 writers")

    def sample(self, env, step, action, signs):
        vehicle = env.agent
        if step <= min(self.steps, 480):
            lidar = env.engine.get_sensor("lidar")
            mask = lidar.mask
            lidar.mask = self.static_mask
            try:
                fractions, _ = lidar.perceive(
                    vehicle, env.engine.physics_world.dynamic_world, num_lasers=len(self.angles), distance=32,
                )
            finally:
                lidar.mask = mask
            fractions = np.asarray(fractions)
            hits = (fractions > 0) & (fractions < 1)
            if np.count_nonzero(hits) < 10:
                raise RuntimeError(f"Too few mapping returns at step {step}")
            self.scans.append(self.directions[hits] * fractions[hits, None] * 32)
            self.positions.append(np.asarray(vehicle.position).copy())

        if self.screen and step % 4 == 0:
            screenshot = env.engine.win.getScreenshot()
            pixels = np.frombuffer(screenshot.getRamImageAs("RGB"), np.uint8)
            rgb = pixels.reshape(screenshot.getYSize(), screenshot.getXSize(), 3)[::-1]
            frame = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (960, 540))
            self.capture.write(frame)
            if step == 120:
                cv2.imwrite(str(self.output / "drive.png"), frame)

        if not self.screen or step % 8:
            return
        from m1.metadrive_chapters import CAMERA_NAMES, camera_frame, remap_semantics, save_image, save_segmentation
        from m1.metadrive_circuit_scene import visible_signs

        engine = env.engine
        engine.graphicsEngine.renderFrame()
        center = camera_frame(env, "MAIN")
        if not np.ptp(center):
            raise RuntimeError("Front camera returned a uniform frame")
        if self.frames == 3:
            for chapter in (1, 5, 7):
                save_image(self.data / f"Chapter{chapter}/test.jpg", center)
        lane_frame = cv2.resize(center, (1024, 600))
        self.lanes.write(lane_frame)
        if self.frames in (0, 5, 10):
            save_image(self.data / f"Chapter3/test_images_sd/frame_{step:04d}.jpg", lane_frame)
        if self.frames in (8, 16, 24):
            save_image(self.data / f"Chapter7/images/frame_{step:04d}.jpg", center)
        for name in CAMERA_NAMES:
            bgr = center if name == "MAIN" else camera_frame(env, name)
            save_image(self.data / "Chapter8/dataset_in" / recording_name(step, name, action), bgr)
        native = cv2.resize(camera_frame(env, "semantic"), (160, 160), interpolation=cv2.INTER_NEAREST)
        raw, color, _ = remap_semantics(native)
        split = "train" if self.frames % 4 < 3 else "test"
        folder = self.data / "Chapter9" / ("dataset" if split == "train" else "dataset_test")
        save_segmentation(folder, split, step, cv2.resize(center, (160, 160)), raw, color)
        self.semantic_frames += 1
        camera = engine.get_sensor("MAIN").get_cam()
        for sign, crop in visible_signs(camera, engine.render, center, signs):
            # Reject crops from the back of a board or an occluding object.
            if sign.kind == "digit" and (crop.max(axis=2) > 210).mean() < 0.025:
                continue
            save_image(self.data / f"signs/{sign.kind}/{sign.label}/{step:06d}.png", crop)
            self.sign_samples += 1
        self.frames += 1

    def close(self):
        if self.screen:
            self.capture.release()
            self.lanes.release()
        if self.scans:
            np.savez_compressed(
                self.output / "lidar.npz", points=np.concatenate(self.scans),
                offsets=np.r_[0, np.cumsum([len(scan) for scan in self.scans])],
                ground_truth=np.asarray(self.positions) - self.positions[0],
            )
        return {"camera_samples": self.frames, "semantic_pairs": self.semantic_frames,
                "sign_crops": self.sign_samples, "lidar_scans": len(self.scans)}


def drive(args, output):
    from m1.metadrive_circuit import circuit_roads, update_route
    from m1.metadrive_circuit_scene import build_street

    roads = circuit_roads()
    env = create_world(not args.headless)
    recording = None
    try:
        env.reset(seed=0)
        counts, signs = build_street(env, not args.headless)
        vehicle = env.agent
        dt = env.config["physics_world_step_size"] * env.config["decision_repeat"]
        controller = RoutePID(dt)
        traffic = env.engine.traffic_manager
        if not args.headless:
            from direct.gui.OnscreenText import OnscreenText
            from panda3d.core import TextNode
            from m1.metadrive_chapters import attach_cameras
            from m1.metadrive_roads import render_roads

            render_roads(env)
            attach_cameras(env, ("MAIN", "LEFT", "RIGHT", "semantic"))
            display = OnscreenText(parent=env.engine.a2dTopRight, pos=(-.12, -.12), align=TextNode.A_right,
                                   scale=.065, fg=(1, 1, 1, 1), shadow=(0, 0, 0, 1), mayChange=True)
        steps, laps, last_road = 0, 0, 0
        travel = max_error = 0.0
        minimum_gap = float("inf")
        actor_ids = {v.id for v in traffic.traffic_vehicles}
        reset_count = 1
        captured = {}
        recording = CircuitRecording(output, args.record_steps, not args.headless, args.pace / (4 * dt))
        with (output / "drive.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("step", "lap", "road", "x", "y", "speed_kmh", "lateral_m", "steer", "pedal", "gap_m"))
            while args.loop or laps < args.laps:
                started = time.monotonic()
                road_index = update_route(vehicle, roads)
                if road_index == 0 and last_road == len(roads) - 1:
                    laps += 1
                    print(f"LAP {laps} completed without reset, distance {travel:.2f} m", flush=True)
                last_road = road_index
                point, lateral, limit = reference(vehicle, lookahead=6)
                gap = getattr(traffic, "ego_gap", 100)
                speed = controller.target_speed(min(21, max(0, gap - 10)), limit)
                action = controller.step(vehicle, speed, point)
                position = np.asarray(vehicle.position)
                _, _, done, truncated, info = env.step(action)
                steps += 1
                travel += float(np.linalg.norm(np.asarray(vehicle.position) - position))
                max_error = max(max_error, abs(lateral))
                minimum_gap = min(minimum_gap, gap)
                if done or truncated or info["crash"] or info["out_of_road"]:
                    raise RuntimeError(f"Circuit ended at step {steps}: crash={info['crash']} out_of_road={info['out_of_road']}")
                if actor_ids != {v.id for v in traffic.traffic_vehicles} or any(v.crash_vehicle or v.crash_object for v in traffic.traffic_vehicles):
                    raise RuntimeError(f"Traffic changed identity or collided at step {steps}")
                if steps <= args.record_steps:
                    writer.writerow((steps, laps, road_index, *vehicle.position, vehicle.speed_km_h, lateral, *action, gap))
                if not args.headless and steps % 4 == 0:
                    display.setText(f"SHARED BOOK CIRCUIT  |  LAP {laps + 1}\n{len(actor_ids)} traffic vehicles   {sum(counts.values())} obstacles")
                    env.engine.graphicsEngine.renderFrame()
                if recording:
                    recording.sample(env, steps, action, signs)
                    if steps >= args.record_steps:
                        captured = recording.close()
                        recording = None
                        stream.flush()
                        (output / "recording.json").write_text(json.dumps(captured, indent=2) + "\n")
                current = {"steps": steps, "laps": laps, "world_resets": reset_count - 1, "traffic_vehicles": len(actor_ids),
                           "obstacles": counts, "distance_m": travel, "max_lane_error_m": max_error, "min_gap_m": minimum_gap}
                if steps % 25 == 0 or laps >= args.laps and not args.loop:
                    temp = output / "live.tmp"
                    temp.write_text(json.dumps(current, indent=2) + "\n")
                    temp.replace(output / "live.json")
                if not args.headless:
                    delay = dt / args.pace - (time.monotonic() - started)
                    if delay > 0:
                        time.sleep(delay)
        print(json.dumps(current | captured, indent=2), flush=True)
    finally:
        if recording:
            recording.close()
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--laps", type=int, default=2)
    parser.add_argument("--record-steps", type=int, default=640)
    parser.add_argument("--pace", type=float, default=2)
    args = parser.parse_args()
    if args.laps < 1 or args.record_steps < 40 or not 0 < args.pace <= 3:
        parser.error("Use at least one lap, at least 40 recorded steps, and a pace of 0 to 3")
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
    os.environ["MPLBACKEND"] = "Agg"
    try:
        drive(args, output)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
