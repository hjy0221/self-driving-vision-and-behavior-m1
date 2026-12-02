"""Show LiDAR returns and scan registration in the MetaDrive window."""

import cv2
import numpy as np
from direct.gui.OnscreenImage import OnscreenImage
from panda3d.core import LineSegs, Texture

from m1.Chapter11.mapping import apply, icp


class MappingPreview:
    def __init__(self, engine, video_path, fps, title="CHAPTER 11  |  LIVE LIDAR MAP"):
        self.engine = engine
        self.video_path = video_path
        self.fps = fps
        self.title = title
        self.writer = None
        self.first_scene = None
        self.last_frame = None
        self.frame_count = 0
        self.pose = np.eye(3)
        self.previous = None
        self.points = []
        self.trajectory = []
        self.rays = None
        self.texture = Texture("live-mapping")
        self.texture.setup2dTexture(420, 250, Texture.T_unsigned_byte, Texture.F_rgb8)
        self.panel = OnscreenImage(
            image=self.texture, parent=engine.a2dTopRight,
            pos=(-0.71, 0, -0.43), scale=(0.67, 1, 0.39),
        )

    def update(self, scan, vehicle, height, step, steps, pose=None, present=True):
        if pose is not None:
            self.pose = pose
        elif self.previous is not None:
            self.pose = self.pose @ icp(scan, self.previous)
        self.previous = scan
        self.points.append(apply(scan, self.pose))
        self.trajectory.append(self.pose[:2, 2].copy())
        if not present:
            return
        self.draw_rays(scan, vehicle, height)
        self.draw_panel(step, steps)
        self.engine.graphicsEngine.renderFrame()
        if self.video_path is not None:
            self.capture_frame()

    def draw_rays(self, scan, vehicle, height):
        if self.rays is not None:
            self.rays.removeNode()
        x, y = vehicle.position
        c, s = np.cos(vehicle.heading_theta), np.sin(vehicle.heading_theta)
        endpoints = scan[::max(1, len(scan) // 36)] @ np.array([[c, s], [-s, c]]) + [x, y]
        lines = LineSegs("lidar-returns")
        lines.setThickness(1.8)
        lines.setColor(0.1, 0.94, 0.98, 1)
        for end_x, end_y in endpoints:
            lines.moveTo(x, y, height)
            lines.drawTo(float(end_x), float(end_y), height)
        self.rays = self.engine.render.attachNewNode(lines.create())
        self.rays.setLightOff(1)
        self.rays.setShaderOff(1)

    def draw_panel(self, step, steps):
        image = np.full((250, 420, 3), (248, 245, 240), dtype=np.uint8)
        ink = (62, 41, 24)
        blue = (201, 102, 18)
        cv2.rectangle(image, (0, 0), (419, 249), (211, 197, 182), 2)
        cv2.putText(image, self.title, (16, 29),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.63, ink, 2, cv2.LINE_AA)
        cv2.putText(image, f"Step {step:03d}/{steps}   Scan {len(self.points):02d}", (16, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.56, ink, 1, cv2.LINE_AA)
        cv2.rectangle(image, (15, 67), (404, 212), (255, 255, 255), -1)

        points = np.concatenate(self.points)
        lower = np.minimum(points.min(axis=0), [-4, -10])
        upper = np.maximum(points.max(axis=0), [43, 18])
        scale = min(374 / (upper[0] - lower[0]), 134 / (upper[1] - lower[1]))
        center = (lower + upper) / 2

        def pixels(xy):
            return np.rint((xy - center) * [scale, -scale] + [210, 140]).astype(np.int32)

        x, y = pixels(points).T
        inside = (x > 15) & (x < 404) & (y > 67) & (y < 212)
        image[y[inside], x[inside]] = ink
        path = pixels(np.asarray(self.trajectory))
        cv2.polylines(image, [path], False, blue, 2, cv2.LINE_AA)
        cv2.circle(image, tuple(path[-1]), 4, blue, -1, cv2.LINE_AA)
        cv2.putText(image, "Cyan: LiDAR rays   Blue: ICP trajectory", (16, 237),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, ink, 1, cv2.LINE_AA)
        self.texture.setRamImageAs(image[::-1].tobytes(), "BGR")

    def capture_frame(self):
        screenshot = self.engine.win.getScreenshot()
        if screenshot is None:
            raise RuntimeError("Could not capture the MetaDrive window")
        image = np.frombuffer(screenshot.getRamImageAs("RGB"), np.uint8)
        image = image.reshape(screenshot.getYSize(), screenshot.getXSize(), 3)[::-1]
        frame = cv2.resize(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), (960, 540))
        if self.writer is None:
            self.first_scene = frame[:, :480].copy()
            self.writer = cv2.VideoWriter(
                str(self.video_path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (960, 540),
            )
            if not self.writer.isOpened():
                raise OSError(f"Could not open video: {self.video_path}")
        self.writer.write(frame)
        self.last_frame = frame
        self.frame_count += 1

    def finish(self, expected_frames):
        if self.frame_count != expected_frames:
            raise RuntimeError("Each LiDAR scan must have a corresponding recording frame")
        if np.array_equal(self.first_scene, self.last_frame[:, :480]):
            raise RuntimeError("The simulator view did not change")
        for _ in range(round(self.fps * 2)):
            self.writer.write(self.last_frame)
        if not cv2.imwrite(str(self.video_path.with_suffix(".png")), self.last_frame):
            raise OSError("Could not save the MetaDrive screenshot")

    def close(self):
        if self.writer is not None:
            self.writer.release()
        if self.rays is not None:
            self.rays.removeNode()
        self.panel.destroy()
