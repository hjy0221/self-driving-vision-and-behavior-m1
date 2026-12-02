"""Render MetaDrive's authoritative lane polygons in both sensor views."""

from collections import defaultdict

import numpy as np
from metadrive.constants import CameraTagStateKey, Semantics
from metadrive.type import MetaDriveType
from panda3d.core import (
    Geom, GeomNode, GeomTriangles, GeomVertexData, GeomVertexFormat,
    GeomVertexWriter,
)
from shapely import Polygon, constrained_delaunay_triangles, make_valid


def polygon_triangles(points):
    # Use the map boundary as a constraint, including at concave junctions.
    polygon = make_valid(Polygon(points))
    for triangle in constrained_delaunay_triangles(polygon).geoms:
        yield list(triangle.exterior.coords)[:3]


def line_quads(points, broken):
    for i, (start, end) in enumerate(zip(points, points[1:])):
        if broken and i % 4 >= 2:
            continue
        dx, dy = end - start
        length = np.hypot(dx, dy)
        if length > 0:
            offset = np.array([-dy, dx]) * (0.09 / length)
            yield start - offset, end - offset, end + offset
            yield start - offset, end + offset, start + offset


def attach_mesh(root, name, triangles, z, color, tag):
    if not triangles:
        return
    vertices = GeomVertexData(name, GeomVertexFormat.getV3(), Geom.UHStatic)
    writer = GeomVertexWriter(vertices, "vertex")
    primitive = GeomTriangles(Geom.UHStatic)
    for triangle in triangles:
        first = writer.getWriteRow()
        for x, y in triangle:
            writer.addData3(float(x), float(y), z)
        primitive.addVertices(first, first + 1, first + 2)
    geometry = Geom(vertices)
    geometry.addPrimitive(primitive)
    mesh = GeomNode(name)
    mesh.addGeom(geometry)
    node = root.attachNewNode(mesh)
    node.setTwoSided(True)
    node.setShaderOff(1)
    node.setLightOff(1)
    node.setColor(*color, 1)
    node.setTag(CameraTagStateKey.Semantic, tag)


def render_roads(env, ground_color=(0.48, 0.58, 0.40)):
    """Use direct geometry so the old terrain shader is optional on Apple OpenGL."""
    by_kind = defaultdict(list)
    for feature in env.current_map.get_map_features(1).values():
        kind = feature["type"]
        if MetaDriveType.is_lane(kind) and "polygon" in feature:
            points = np.asarray(feature["polygon"])[:, :2]
            if len(points) < 3:
                continue
            if np.array_equal(points[0], points[-1]):
                points = points[:-1]
            by_kind["road"].extend(polygon_triangles(points))
        elif MetaDriveType.is_road_line(kind) or MetaDriveType.is_road_boundary_line(kind):
            points = np.asarray(feature["polyline"])[:, :2]
            color = "yellow" if MetaDriveType.is_yellow_line(kind) else "white"
            by_kind[color].extend(line_quads(points, MetaDriveType.is_broken_line(kind)))
    if not by_kind["road"]:
        raise RuntimeError("MetaDrive did not provide any lane polygons")
    root = env.engine.render.attachNewNode("book-road-geometry")
    attach_mesh(root, "road", by_kind["road"], 0.08, (0.26, 0.27, 0.29), Semantics.ROAD.label)
    for color, value in (("yellow", (0.93, 0.73, 0.20)), ("white", (0.92, 0.92, 0.92))):
        attach_mesh(root, color, by_kind[color], 0.095, value, Semantics.LANE_LINE.label)
    # Match the flat physics terrain outside the drivable polygons.
    x, y = np.asarray(env.agent.position)
    ground = [(x - 650, y - 650), (x + 650, y - 650), (x + 650, y + 650), (x - 650, y + 650)]
    attach_mesh(root, "ground", list(polygon_triangles(ground)), 0.005, ground_color, "BOOK_GROUND")
    return root
