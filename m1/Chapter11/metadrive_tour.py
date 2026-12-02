"""Drive and map several MetaDrive road layouts in one simulator window."""

import argparse
from dataclasses import dataclass
from itertools import count
import json
import os
from pathlib import Path
import time

import numpy as np

from m1.Chapter10.metadrive_pid import RoutePID, reference
from m1.Chapter11.mapping import apply, icp, occupied_grid
from m1.Chapter11.metadrive_mapping import RESOLUTION_M, plot_map
from m1.runtime import ROOT


@dataclass(frozen=True)
class Course:
    seed: int
    map_blocks: str
    name: str
    traffic: float
    ground: tuple


COURSES = (
    Course(1, "XS", "Four-way intersection", 0.075, (0.53, 0.56, 0.58)),
    Course(2, "OS", "Roundabout", 0.0, (0.69, 0.60, 0.42)),
    Course(3, "TY", "T-junction and lane merge", 0.075, (0.45, 0.52, 0.58)),
    Course(0, "CCS", "Successive curves", 0.075, (0.40, 0.53, 0.34)),
)
BEAMS = 1080
RANGE_M = 32


def spawn_landmarks(env, seed):
    """Put stationary survey targets outside the map's lanes."""
    from metadrive.component.static_object.traffic_object import TrafficBarrier, TrafficCone

    rng = np.random.default_rng(seed + 17)
    network = env.current_map.road_network
    checkpoints = env.agent.navigation.checkpoints
    roads = [network.graph[a][b] for a, b in zip(checkpoints, checkpoints[1:])]
    positions, ids = [], []
    for road in roads:
        lane = road[min(env.agent.lane_index[-1], len(road) - 1)]
        for s in np.arange(1, lane.length, 3.8):
            for side in (-1, 1):
                for lateral in rng.permutation([5, 8, 11, 14, 17, 20]):
                    point = lane.position(s, side * (lateral + rng.uniform(-0.7, 0.7)))
                    _, distance = network.get_closest_lane_index(point)
                    if distance < 3.2:
                        continue
                    if positions and np.min(np.linalg.norm(np.asarray(positions) - point, axis=1)) < 2.6:
                        continue
                    obstacle = TrafficBarrier if rng.random() < 0.85 else TrafficCone
                    obj = env.engine.spawn_object(
                        obstacle, position=point, heading_theta=rng.uniform(-np.pi, np.pi), static=True,
                    )
                    positions.append(point)
                    ids.append(obj.id)
                    break
    return ids


def write_status(path, status):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(status, indent=2) + "\n")
    temporary.replace(path)


def run_course(env, course, output, cycle, render, pace, status_path):
    from metadrive.constants import CollisionGroup

    env.config["map_config"]["config"] = course.map_blocks
    env.config["traffic_density"] = course.traffic
    env.reset(seed=course.seed)
    vehicle = env.agent
    dt = env.config["physics_world_step_size"] * env.config["decision_repeat"]
    speed = 15
    route_length = vehicle.navigation.total_length
    max_steps = int(route_length * 1.15 / (speed / 3.6 * dt)) + 40
    start = np.asarray(vehicle.position)
    heading = vehicle.heading_theta
    controller = RoutePID(dt)
    lidar = env.engine.get_sensor("lidar")
    # The scene contains moving vehicles, but the tour maps the stationary
    # targets selected by the simulator collision mask.
    lidar.mask = CollisionGroup.TrafficObject
    world = env.engine.physics_world.dynamic_world
    angles = np.linspace(0, 2 * np.pi, BEAMS, endpoint=False)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    pose = relative = np.eye(3)
    previous = None
    scans, clouds, estimate, positions, headings = [], [], [], [], []
    observed_vehicles = set()
    occupied_roads = set()
    info = {}
    collision = False
    preview = road_mesh = None
    rendered_frames = 0
    landmarks = spawn_landmarks(env, course.seed)
    if output:
        output.mkdir(parents=True)

    print(f"START cycle={cycle} course={course.name} blocks={course.map_blocks} "
          f"route={route_length:.1f}m targets={len(landmarks)}", flush=True)
    try:
        if render:
            from m1.Chapter11.metadrive_preview import MappingPreview
            from m1.metadrive_roads import render_roads

            road_mesh = render_roads(env, course.ground)
            video = output / "drive.mp4" if output else None
            preview = MappingPreview(env.engine, video, pace / (2 * dt), course.name.upper())

        for step in range(max_steps + 1):
            started = time.monotonic()
            done = step == max_steps
            if step:
                point, _, limit = reference(vehicle, lookahead=5)
                _, _, terminated, truncated, info = env.step(
                    controller.step(vehicle, controller.target_speed(speed, limit), point),
                )
                collision |= info["crash"]
                done |= terminated or truncated
            observed_vehicles.update(v.id for v in env.engine.traffic_manager.traffic_vehicles)
            occupied_roads.add(vehicle.lane_index[:2])

            fractions, _ = lidar.perceive(vehicle, world, num_lasers=BEAMS, distance=RANGE_M)
            fractions = np.asarray(fractions)
            hit = (fractions > 0) & (fractions < 1)
            scan = directions[hit] * (RANGE_M * fractions[hit, None])
            if len(scan) < 10:
                raise ValueError(f"Only {len(scan)} LiDAR returns at step {step}")
            if previous is not None:
                relative = icp(scan, previous, initial=relative)
                pose = pose @ relative
            previous = scan
            scans.append(scan)
            clouds.append(apply(scan, pose))
            estimate.append(pose[:2, 2].copy())
            positions.append(np.asarray(vehicle.position))
            headings.append(vehicle.heading_theta)
            if preview:
                present = step % 2 == 0 or done
                preview.update(scan, vehicle, lidar.DEFAULT_HEIGHT, step, max_steps, pose=pose, present=present)
                rendered_frames += int(present)
            if step % 25 == 0 or done:
                write_status(status_path, {
                    "state": "driving", "cycle": cycle, "course": course.name,
                    "step": step, "scans": len(scans), "route_progress": float(info.get("route_completion", 0)),
                })
            if done:
                break
            if render:
                delay = dt / pace - (time.monotonic() - started)
                if delay > 0:
                    time.sleep(delay)
        if preview and output:
            preview.finish(rendered_frames)
    finally:
        if preview:
            preview.close()
        if road_mesh:
            road_mesh.removeNode()
        env.engine.clear_objects(landmarks, force_destroy=True)

    c, s = np.cos(heading), np.sin(heading)
    truth = (np.asarray(positions) - start) @ np.array([[c, -s], [s, c]])
    estimate = np.asarray(estimate)
    error = np.linalg.norm(estimate - truth, axis=1)
    occupancy, origin = occupied_grid(clouds, RESOLUTION_M)
    rmse = float(np.sqrt(np.mean(error ** 2)))
    travel = float(np.linalg.norm(np.diff(truth, axis=0), axis=1).sum())
    rmse_fraction = rmse / travel if travel else 1
    metrics = {
        "course": course.name, "blocks": course.map_blocks, "seed": course.seed,
        "cycle": cycle, "render_mode": "onscreen" if render else "headless",
        "steps": step, "scans": len(scans), "landmarks": len(landmarks),
        "traveled_m": travel,
        "heading_span_deg": float(np.degrees(np.ptp(np.unwrap(headings)))),
        "road_segments": len(occupied_roads), "traffic_vehicles": len(observed_vehicles),
        "occupied_cells": int(np.count_nonzero(occupancy)), "trajectory_rmse_m": rmse,
        "rmse_percent_of_distance": rmse_fraction * 100,
        "arrived": bool(info.get("arrive_dest")), "collision": bool(collision),
        "out_of_road": bool(info.get("out_of_road")), "video_frames": rendered_frames if output else 0,
    }
    passed = (
        metrics["arrived"] and not collision and not metrics["out_of_road"]
        and metrics["heading_span_deg"] > 35 and metrics["traveled_m"] > 90
        and metrics["road_segments"] >= 4 and metrics["occupied_cells"] > 1000 and rmse_fraction < 0.025
        and (not course.traffic or metrics["traffic_vehicles"] > 0)
    )
    metrics["status"] = "PASS" if passed else "FAIL"
    if output:
        np.savez_compressed(
            output / "map.npz", occupancy=occupancy, origin=origin, resolution=RESOLUTION_M,
            trajectory=estimate, ground_truth=truth, scan_points=np.concatenate(scans),
            scan_offsets=np.r_[0, np.cumsum([len(scan) for scan in scans])],
        )
        plot_map(output / "map.png", occupancy, origin, estimate, truth)
        write_status(output / "metrics.json", metrics)
    print(f"{metrics['status']} {json.dumps(metrics)}", flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--headless", action="store_true", help="Verify one tour without a 3D window")
    modes.add_argument("--loop", action="store_true", help="Cycle until the window is closed")
    parser.add_argument("--pace", type=float, default=1.0, help="Playback speed of the 3D window")
    parser.add_argument("--output", required=True, type=Path, help="A new directory for the first tour's artifacts")
    args = parser.parse_args()
    if not 0 < args.pace <= 3:
        parser.error("--pace must be greater than 0 and at most 3")
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    status = output / "live.json"
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
    os.environ["MPLBACKEND"] = "Agg"

    from metadrive import MetaDriveEnv

    render = not args.headless
    if render:
        from m1.run_metadrive import configure_apple_silicon_rendering

        configure_apple_silicon_rendering()
    env = MetaDriveEnv({
        "map": COURSES[0].map_blocks, "start_seed": 0, "num_scenarios": len(COURSES),
        "store_map": True, "traffic_density": COURSES[0].traffic, "accident_prob": 0,
        "use_render": render, "image_observation": False, "random_spawn_lane_index": False,
        "random_agent_model": False, "window_size": (1024, 576), "show_logo": False,
        "show_terrain": False, "show_interface": False, "show_fps": False,
        "camera_height": 8.5, "camera_dist": 14,
    })
    try:
        for cycle in count(1):
            results = []
            for course in COURSES:
                try:
                    results.append(run_course(
                        env, course, output / course.map_blocks if cycle == 1 else None,
                        cycle, render, args.pace, status,
                    ))
                except (RuntimeError, ValueError) as error:
                    row = {"status": "FAIL", "course": course.name, "cycle": cycle, "error": str(error)}
                    print(json.dumps(row), flush=True)
                    results.append(row)
                if cycle == 1:
                    write_status(output / "results.json", results)
            if not args.loop:
                return int(any(row["status"] != "PASS" for row in results))
            write_status(output / "last_cycle.json", results)
    except KeyboardInterrupt:
        return 0
    finally:
        env.close()
        write_status(status, {"state": "stopped"})


if __name__ == "__main__":
    raise SystemExit(main())
