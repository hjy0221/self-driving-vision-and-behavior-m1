"""Planar scan matching and occupied-cell mapping shared by Chapter 11 labs."""

import numpy as np
from scipy.spatial import cKDTree


def apply(points, transform):
    return points @ transform[:2, :2].T + transform[:2, 2]


def icp(source, target, initial=None):
    transform = np.eye(3) if initial is None else initial
    tree = cKDTree(target)
    for _ in range(40):
        moved = apply(source, transform)
        distances, indices = tree.query(moved)
        keep = distances < 0.7
        if keep.sum() < 10:
            raise ValueError("Too few ICP correspondences")
        matched_source = moved[keep]
        matched_target = target[indices[keep]]
        source_center = matched_source.mean(axis=0)
        target_center = matched_target.mean(axis=0)
        u, _, vt = np.linalg.svd((matched_source - source_center).T @ (matched_target - target_center))
        rotation = vt.T @ u.T
        if np.linalg.det(rotation) < 0:
            vt[-1] *= -1
            rotation = vt.T @ u.T
        step = np.eye(3)
        step[:2, :2] = rotation
        step[:2, 2] = target_center - rotation @ source_center
        transform = step @ transform
        if np.linalg.norm(step - np.eye(3)) < 1e-7:
            break
    return transform


def reconstruct(scans, resolution=0.05, warm_start=False):
    pose = np.eye(3)
    relative = None
    trajectory = [pose[:2, 2].copy()]
    clouds = [scans[0]]
    for previous, current in zip(scans, scans[1:]):
        relative = icp(current, previous, initial=relative if warm_start else None)
        pose = pose @ relative
        if not np.isfinite(pose).all():
            raise ValueError("ICP returned a non-finite pose")
        trajectory.append(pose[:2, 2].copy())
        clouds.append(apply(current, pose))
    occupancy, origin = occupied_grid(clouds, resolution)
    return occupancy, origin, np.asarray(trajectory)


def occupied_grid(clouds, resolution):
    points = np.concatenate(clouds)
    origin = points.min(axis=0) - resolution
    cells = np.floor((points - origin) / resolution).astype(int)
    shape = cells.max(axis=0) + 1
    if np.prod(shape) > 100_000_000:
        raise ValueError("Map bounds too large; inspect scan registration")
    occupancy = np.zeros(tuple(shape[::-1]), np.uint8)
    occupancy[cells[:, 1], cells[:, 0]] = 255
    return occupancy, origin
