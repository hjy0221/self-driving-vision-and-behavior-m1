"""Launch a local 3D driving simulator, or verify vehicle and camera motion."""

import argparse
import json
import platform
from pathlib import Path

import cv2
import numpy as np
from direct.filter.FilterManager import FilterManager
from metadrive import MetaDriveEnv
from metadrive.component.sensors.rgb_camera import RGBCamera
from panda3d.core import Filename, FrameBufferProperties, loadPrcFileData

ROOT = Path(__file__).resolve().parents[1]


def configure_apple_silicon_rendering():
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return
    # MetaDrive 0.4.3 requests 8x MSAA for the window and 16x for tone mapping.
    # Disable MSAA for both buffers in this process to use the M1 OpenGL renderer.
    loadPrcFileData("", "framebuffer-multisample 0\nmultisamples 0")
    render_scene = FilterManager.render_scene_into

    def render_without_msaa(self, *args, fbprops=None, **kwargs):
        if fbprops is not None:
            fbprops = FrameBufferProperties(fbprops)
            fbprops.set_multisamples(0)
        return render_scene(self, *args, fbprops=fbprops, **kwargs)

    FilterManager.render_scene_into = render_without_msaa


def verify(env, output):
    first, _ = env.reset(seed=0)
    start = np.array(env.agent.position)
    initial_frame = first["image"][..., -1].copy()
    for step in range(80):
        observation, _, terminated, truncated, _ = env.step([0.0, 0.32])
        if terminated or truncated:
            break
    frame = observation["image"][..., -1]
    distance = float(np.linalg.norm(np.array(env.agent.position) - start))
    if step != 79 or distance <= 1:
        raise RuntimeError(f"Drive incomplete after {step + 1} steps ({distance:.2f} m)")
    if frame.shape != (180, 320, 3) or not np.ptp(frame) or np.array_equal(frame, initial_frame):
        raise RuntimeError("The 320×180 front camera did not capture vehicle motion")

    output.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output / "rgb_camera.png"), frame):
        raise OSError("Could not save the front camera image")
    screenshot = Filename.fromOsSpecific(str(output / "driving_window.png"))
    if not env.engine.win.getScreenshot().write(screenshot):
        raise OSError("Could not save the simulator screenshot")
    result = {
        "simulator": "MetaDrive 0.4.3",
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "steps": step + 1,
        "distance_m": distance,
        "camera_shape": list(frame.shape),
        "camera_frames_changed": True,
    }
    (output / "run.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


def drive_manually(env):
    env.reset(seed=0)
    print("Click the 3D window. W/S accelerate and brake, A/D steer. Close the window to exit.", flush=True)
    while env.engine.win.getProperties().getOpen():
        _, _, terminated, truncated, _ = env.step([0.0, 0.0])
        if terminated or truncated:
            env.reset(seed=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Run an 80-step drive and save two images")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/metadrive")
    args = parser.parse_args()
    configure_apple_silicon_rendering()
    env = MetaDriveEnv({
        "map": "S",
        "num_scenarios": 1,
        "traffic_density": 0.1,
        "use_render": True,
        "manual_control": not args.verify,
        "controller": "keyboard",
        "window_size": (960, 600),
        "image_observation": True,
        "image_on_cuda": False,
        "norm_pixel": False,
        "random_agent_model": False,
        "show_terrain": False,
        "show_logo": False,
        "show_interface": False,
        "vehicle_config": {"image_source": "rgb_camera"},
        "sensors": {"rgb_camera": (RGBCamera, 320, 180)},
    })
    try:
        if args.verify:
            verify(env, args.output.resolve())
        else:
            try:
                drive_manually(env)
            except KeyboardInterrupt:
                pass
    finally:
        env.close()


if __name__ == "__main__":
    main()
