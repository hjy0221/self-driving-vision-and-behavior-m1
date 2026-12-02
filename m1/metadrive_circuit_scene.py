"""Roadwork, roadside signs and camera annotations on the shared circuit."""

from dataclasses import dataclass
from math import degrees

import cv2
from metadrive.component.static_object.traffic_object import TrafficBarrier, TrafficCone, TrafficWarning
from metadrive.constants import CameraTagStateKey, Semantics
import numpy as np
from panda3d.core import CardMaker, Point2, Point3, Texture

from m1.metadrive_circuit import circuit_roads


@dataclass
class Sign:
    node: object
    width: float
    height: float
    kind: str
    label: int


def sign_image(kind, label):
    image = np.full((160, 128, 3), (28, 28, 28), dtype=np.uint8)
    if kind == "digit":
        cv2.putText(image, str(label), (23, 120), cv2.FONT_HERSHEY_SIMPLEX, 3.5,
                    (255, 255, 255), 8, cv2.LINE_AA)
    else:
        locations = ((64, 121), (64, 79), (64, 37))
        colors = ((34, 235, 24), (0, 221, 250), (27, 28, 248))
        for index, position in enumerate(locations):
            cv2.circle(image, position, 15, colors[index] if label == index else (57, 57, 57), -1, cv2.LINE_AA)
    return image


def create_sign(engine, point, heading, kind, label):
    width, height = (1.5, 1.8) if kind == "digit" else (1.1, 1.5)
    card = CardMaker(f"{kind}-{label}")
    card.setFrame(-width / 2, width / 2, -height / 2, height / 2)
    node = engine.render.attachNewNode(card.generate())
    node.setPos(float(point[0]), float(point[1]), 1.5)
    node.setH(degrees(heading) - 90)
    node.setTwoSided(True)
    node.setShaderOff(1)
    node.setLightOff(1)
    node.setTag(CameraTagStateKey.Semantic, Semantics.TRAFFIC_SIGN.label)
    image = sign_image(kind, label)
    texture = Texture(f"{kind}-{label}")
    texture.setup2dTexture(image.shape[1], image.shape[0], Texture.T_unsigned_byte, Texture.F_rgb8)
    texture.setRamImageAs(image[::-1].tobytes(), "BGR")
    node.setTexture(texture)
    return Sign(node, width, height, kind, label)


def build_street(env, render):
    rng = np.random.default_rng(123)
    engine = env.engine
    network = env.current_map.road_network
    counts = {"barriers": 0, "cones": 0, "warnings": 0, "roadwork": 0}
    signs = []

    def place(kind, position, heading, category):
        engine.spawn_object(kind, position=position, heading_theta=heading, static=True)
        counts[category] += 1

    kinds = ((TrafficBarrier, "barriers"), (TrafficCone, "cones"), (TrafficWarning, "warnings"))
    for index, road in enumerate(circuit_roads()):
        for direction in (1, -1):
            outbound = road if direction == 1 else -road
            lane = outbound.get_lanes(network)[-1]
            for s in np.arange(3, lane.length - 2, 6):
                offset = rng.uniform(3.6, 10)
                obj, category = kinds[int(rng.choice(3, p=[0.63, 0.27, 0.10]))]
                place(obj, lane.position(s, offset), lane.heading_theta_at(s) + rng.uniform(-0.8, 0.8), category)
        lanes = road.get_lanes(network)
        if index in (1, 2, 5, 13):
            closed_lane = lanes[-1]
            for s in np.arange(12, min(45, closed_lane.length - 2), 3.5):
                kind = TrafficBarrier if int(s) % 5 == 2 else TrafficCone
                place(kind, closed_lane.position(s, 0), closed_lane.heading_theta_at(s), "roadwork")
        if render and lanes[0].length > 12:
            # A signed left shoulder on lane 0 keeps the signs visible in the
            # front camera. The boards are optical targets, above the road.
            for kind, label, fraction, offset in (
                ("digit", index % 10, .55, -2), ("signal", index % 4, .82, -2),
            ):
                s = lanes[0].length * fraction
                signs.append(create_sign(
                    engine, lanes[0].position(s, offset), lanes[0].heading_theta_at(s), kind, label,
                ))
    return counts, signs


def visible_signs(camera, render, frames, signs):
    height, width = frames.shape[:2]
    lens = camera.node().getLens()
    for sign in signs:
        pixels = []
        for x, z in (
            (-sign.width / 2, sign.height / 2), (sign.width / 2, sign.height / 2),
            (sign.width / 2, -sign.height / 2), (-sign.width / 2, -sign.height / 2),
        ):
            world = render.getRelativePoint(sign.node, Point3(x, 0, z))
            point = camera.getRelativePoint(render, world)
            projected = Point2()
            if point.y < 2 or not lens.project(point, projected):
                break
            pixels.append(((projected.x + 1) * width / 2, (1 - projected.y) * height / 2))
        if len(pixels) != 4:
            continue
        corners = np.asarray(pixels, np.float32)
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        if min(hi - lo) < 17 or (lo < 0).any() or (hi >= [width, height]).any():
            continue
        # Rectify the camera pixels using the sign's simulator-projected
        # corners. The pixels still come from the real RGB sensor.
        if corners[0, 0] > corners[1, 0]:
            corners = corners[[1, 0, 3, 2]]
        destination = np.float32([[0, 0], [95, 0], [95, 119], [0, 119]])
        transform = cv2.getPerspectiveTransform(corners, destination)
        crop = cv2.warpPerspective(frames, transform, (96, 120))
        yield sign, crop
