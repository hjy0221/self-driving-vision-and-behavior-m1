"""Run Chapter 11's 2D mapping lab with a simulated LiDAR on macOS."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from m1.Chapter10.metadrive_pid import RoutePID, reference
from m1.Chapter11.mapping import reconstruct
from m1.runtime import ROOT


STEPS = 120
SCAN_INTERVAL = 2
BEAMS = 1440
RANGE_M = 24.0
SPEED_KM_H = 9.0
RESOLUTION_M = 0.05


def collect_scans(video_path=None):
    from metadrive import MetaDriveEnv
    from metadrive.component.static_object.traffic_object import TrafficBarrier

    rendering = video_path is not None
    if rendering:
        from m1.Chapter11.metadrive_preview import MappingPreview
        from m1.metadrive_roads import render_roads
        from m1.run_metadrive import configure_apple_silicon_rendering

        configure_apple_silicon_rendering()
    env = MetaDriveEnv({
        "map": "S", "start_seed": 0, "num_scenarios": 1, "traffic_density": 0,
        "accident_prob": 0, "use_render": rendering, "image_observation": False,
        "random_spawn_lane_index": False, "random_agent_model": False,
        "vehicle_config": {"spawn_lateral": 0.5},
        "window_size": (960, 540), "show_logo": False, "show_terrain": False,
        "show_interface": False, "show_fps": False, "camera_height": 8.5, "camera_dist": 14,
    })
    preview = None
    try:
        env.reset()
        vehicle = env.agent
        start_position = np.array(vehicle.position)
        start_heading = vehicle.heading_theta
        rng = np.random.default_rng(42)
        # The fixed straight course starts along +X. Put stationary barriers
        # alongside the driven lane at varied distances and orientations.
        for side in (-1, 1):
            for x in np.arange(-4.0, 50.0, 2.5):
                offset = [x + rng.uniform(-0.8, 0.8), side * rng.uniform(3.0, 7.5)]
                env.engine.spawn_object(
                    TrafficBarrier, position=start_position + offset,
                    heading_theta=rng.uniform(-np.pi, np.pi), static=True,
                )

        lidar = env.engine.get_sensor("lidar")
        world = env.engine.physics_world.dynamic_world
        angles = np.linspace(0, 2 * np.pi, BEAMS, endpoint=False)
        directions = np.column_stack((np.cos(angles), np.sin(angles)))
        dt = env.config["physics_world_step_size"] * env.config["decision_repeat"]
        controller = RoutePID(dt)
        scans, positions = [], []
        if rendering:
            render_roads(env)
            preview = MappingPreview(env.engine, video_path, 1 / (dt * SCAN_INTERVAL))
        for step in range(STEPS + 1):
            started = time.monotonic()
            if step:
                point, _, speed_limit = reference(vehicle)
                speed = controller.target_speed(SPEED_KM_H, speed_limit)
                _, _, terminated, truncated, _ = env.step(controller.step(vehicle, speed, point))
                if terminated or truncated:
                    raise RuntimeError(f"Simulation ended at step {step} of {STEPS}")
            if step % SCAN_INTERVAL == 0:
                fractions, _ = lidar.perceive(vehicle, world, num_lasers=BEAMS, distance=RANGE_M)
                fractions = np.asarray(fractions)
                hit = (fractions > 0) & (fractions < 1)
                if hit.sum() < 10:
                    raise ValueError(f"Too few LiDAR returns at simulation step {step}")
                scan = directions[hit] * (RANGE_M * fractions[hit, None])
                scans.append(scan)
                positions.append(np.array(vehicle.position))
                if preview:
                    preview.update(scan, vehicle, lidar.DEFAULT_HEIGHT, step, STEPS)
            if preview and step < STEPS:
                delay = dt - (time.monotonic() - started)
                if delay > 0:
                    time.sleep(delay)
        if preview:
            preview.finish(len(scans))
    finally:
        if preview:
            preview.close()
        env.close()

    c, s = np.cos(start_heading), np.sin(start_heading)
    truth = (np.asarray(positions) - start_position) @ np.array([[c, -s], [s, c]])
    return scans, truth


def plot_map(path, occupancy, origin, trajectory, truth):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    lower_x, lower_y = origin
    rows, columns = occupancy.shape
    extent = (lower_x, lower_x + columns * RESOLUTION_M, lower_y, lower_y + rows * RESOLUTION_M)
    ax.imshow(occupancy, origin="lower", extent=extent, cmap="Greys", interpolation="none")
    ax.plot(trajectory[:, 0], trajectory[:, 1], color="#006ac6", linewidth=3, label="ICP estimate")
    ax.plot(truth[:, 0], truth[:, 1], color="#ae4e0a", linestyle="--", label="Simulator ground truth")
    ax.set(title="Chapter 11 · MetaDrive LiDAR map", xlabel="Forward (m)", ylabel="Left (m)")
    ax.legend(loc="upper right")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Output directory under artifacts/Chapter11 by default")
    parser.add_argument("--render", action="store_true", help="Open the MetaDrive window and record it")
    args = parser.parse_args()
    artifact_root = Path(os.environ.get("M1_ARTIFACTS", ROOT / "artifacts"))
    default_output = artifact_root / "Chapter11" / ("metadrive_3d" if args.render else "metadrive")
    output = (args.output or default_output).expanduser().resolve()

    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
    os.environ["MPLBACKEND"] = "Agg"
    output.mkdir(parents=True, exist_ok=True)
    scans, truth = collect_scans(output / "metadrive_lidar.mp4" if args.render else None)
    occupancy, origin, trajectory = reconstruct(scans, RESOLUTION_M)
    travel = float(np.linalg.norm(np.diff(truth, axis=0), axis=1).sum())
    rmse = float(np.sqrt(np.mean(np.sum((trajectory - truth) ** 2, axis=1))))
    metrics = {
        "mode": "MetaDrive simulated 2D LiDAR and consecutive-scan ICP",
        "simulation_steps": STEPS,
        "scans": len(scans),
        "laser_returns": sum(map(len, scans)),
        "occupied_cells": int(np.count_nonzero(occupancy)),
        "traveled_m": travel,
        "trajectory_rmse_m": rmse,
    }
    if args.render:
        metrics["render_mode"] = "onscreen"
        metrics["rendered_scan_frames"] = len(scans)
    print(json.dumps(metrics, indent=2), flush=True)
    if travel < 15 or rmse >= 1 or metrics["occupied_cells"] <= 100:
        raise RuntimeError("Simulated run failed the movement, trajectory or occupancy verification")

    np.savez_compressed(
        output / "map.npz", occupancy=occupancy, origin=origin, resolution=RESOLUTION_M,
        trajectory=trajectory, scan_points=np.concatenate(scans),
        scan_offsets=np.r_[0, np.cumsum([len(scan) for scan in scans])],
        ground_truth=truth,
    )
    plot_map(output / "map.png", occupancy, origin, trajectory, truth)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Outputs: {output}", flush=True)


if __name__ == "__main__":
    main()
