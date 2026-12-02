"""Chapter 10's longitudinal and lateral PID for MetaDrive waypoints."""

from collections import deque
from math import atan2, cos, sin

import numpy as np


class PID:
    def __init__(self, kp, kd, ki, dt):
        self.kp, self.kd, self.ki, self.dt = kp, kd, ki, dt
        self.errors = deque(maxlen=10)

    def step(self, error):
        self.errors.append(error)
        derivative = integral = 0.0
        if len(self.errors) > 1:
            derivative = (error - self.errors[-2]) / self.dt
            integral = sum(self.errors) * self.dt
        return float(np.clip(self.kp * error + self.kd * derivative + self.ki * integral, -1, 1))


# Target speed caps and margins mirror the three behavior profiles in the book.
PROFILES = {"cautious": (40, 6), "normal": (50, 3), "aggressive": (70, 1)}


def reference(vehicle, lookahead=8.0):
    """Find a waypoint on the active route using the current and next segments."""
    navigation = vehicle.navigation
    lanes = navigation.current_ref_lanes
    lane = vehicle.lane
    if lane not in lanes:
        lane = min(lanes, key=lambda candidate: abs(candidate.local_coordinates(vehicle.position)[1]))
    longitudinal, lateral = lane.local_coordinates(vehicle.position)
    ahead = max(0.0, longitudinal) + lookahead
    next_lanes = navigation.next_ref_lanes
    if ahead > lane.length and next_lanes:
        next_lane = next_lanes[min(lanes.index(lane), len(next_lanes) - 1)]
        point = next_lane.position(min(ahead - lane.length, next_lane.length), 0)
    else:
        point = lane.position(min(ahead, lane.length), 0)
    return point, float(lateral), lane.speed_limit


class RoutePID:
    def __init__(self, dt, profile="normal"):
        # MetaDrive actuators have a different force scale. Tune the gains on the
        # simulator while keeping the book's rolling integral and steering limits.
        self.lateral = PID(1.45, 0.05, 0.02, dt)
        self.longitudinal = PID(0.10, 0.004, 0.025, dt)
        self.previous_steer = 0.0
        self.speed_cap, self.speed_margin = PROFILES[profile]

    def target_speed(self, requested, speed_limit):
        return float(min(requested, self.speed_cap, max(0, speed_limit - self.speed_margin)))

    def step(self, vehicle, target, point):
        x, y = np.asarray(point) - np.asarray(vehicle.position)
        forward_x, forward_y = cos(vehicle.heading_theta), sin(vehicle.heading_theta)
        # Both the MetaDrive XY plane and its steering API take positive as left.
        angle = atan2(forward_x * y - forward_y * x, forward_x * x + forward_y * y)
        steer = self.lateral.step(angle)
        steer = np.clip(steer, self.previous_steer - 0.1, self.previous_steer + 0.1)
        self.previous_steer = float(np.clip(steer, -0.8, 0.8))
        acceleration = self.longitudinal.step(target - vehicle.speed_km_h)
        return [self.previous_steer, float(np.clip(acceleration, -0.3, 0.75))]
