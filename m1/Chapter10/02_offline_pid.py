"""Run longitudinal and lateral PID against a local bicycle model."""

import json
from math import atan2, cos, sin, tan
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from m1.Chapter10.metadrive_pid import PID
from m1.runtime import setup

setup(__file__)
import matplotlib.pyplot as plt
import numpy as np


class Plant:
    def __init__(self):
        self.x, self.y = 0.0, 4.0
        self.heading = self.speed = 0.0

    def advance(self, throttle, brake, steering, dt):
        self.speed = max(0.0, self.speed + dt * (3 * throttle - 6 * brake - 0.1 * self.speed))
        self.heading += self.speed / 2.7 * tan(0.6 * steering) * dt
        self.x += self.speed * cos(self.heading) * dt
        self.y += self.speed * sin(self.heading) * dt


plant = Plant()
dt = 0.05
speed_pid = PID(0.5, 0.01, 0.01, dt)
steering_pid = PID(1.5, 0.05, 0.0, dt)
steering = 0.0
rows = []
for step in range(800):
    acceleration = speed_pid.step(30.0 - plant.speed * 3.6)
    heading_error = atan2(-plant.y, 8.0) - plant.heading
    current = steering_pid.step(atan2(sin(heading_error), cos(heading_error)))
    steering = float(np.clip(np.clip(current, steering - 0.1, steering + 0.1), -0.8, 0.8))
    throttle = min(0.75, max(0.0, acceleration))
    brake = min(0.3, max(0.0, -acceleration))
    plant.advance(throttle, brake, steering, dt)
    rows.append((step * dt, plant.x, plant.y, plant.speed * 3.6, throttle, brake, steering))

result = np.asarray(rows)
assert np.isfinite(result).all()
assert abs(plant.y) < 0.25
assert abs(plant.speed * 3.6 - 30) < 3
assert np.all(np.abs(result[:, 6]) <= 0.8 + 1e-9)
assert np.all(np.abs(np.diff(result[:, 6])) <= 0.1 + 1e-9)
np.savetxt("offline_pid.csv", result, delimiter=",", header="time,x,y,speed_kmh,throttle,brake,steer")
metrics = {
    "mode": "offline bicycle plant with longitudinal and lateral PID",
    "steps": len(rows), "final_cross_track_m": plant.y, "final_speed_kmh": plant.speed * 3.6,
}
Path("offline_pid.json").write_text(json.dumps(metrics, indent=2) + "\n")
fig, axes = plt.subplots(2, 1)
axes[0].plot(result[:, 0], result[:, 2])
axes[0].set_ylabel("Cross-track (m)")
axes[1].plot(result[:, 0], result[:, 3])
axes[1].axhline(30, color="k", linestyle="--")
axes[1].set_ylabel("Speed (km/h)")
axes[1].set_xlabel("Time (s)")
fig.tight_layout()
fig.savefig("offline_pid.png")
plt.close(fig)
print(json.dumps(metrics, indent=2))
