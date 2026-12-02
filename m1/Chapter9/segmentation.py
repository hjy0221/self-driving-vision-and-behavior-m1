import numpy as np

palette = [] # in rgb

palette.append([0, 0, 0])  # 0: None
palette.append([70, 70, 70])  # 1: Buildings
palette.append([190, 153, 153])  # 2: Fences
palette.append([192, 192, 192])  # 3: Other  (?)
palette.append([220, 20, 60])  # 4: Pedestrians
palette.append([153,153, 153])  # 5: Poles
palette.append([0, 255, 0])  # 6: RoadLines  ?
palette.append([128, 64, 128])  # 7: Roads
palette.append([244, 35,232])  # 8: Sidewalks
palette.append([107, 142, 35])  # 9: Vegetation
palette.append([0, 0, 142])  # 10: Vehicles
palette.append([102,102,156])  # 11: Walls
palette.append([220, 220, 0])  # 11: Traffic signs


def convert_to_segmentation_label(image, num_classes):
    ids = image[..., 2]
    if np.any(ids >= num_classes):
        raise ValueError(f"Labels must be in 0..{num_classes-1}")
    return np.eye(num_classes, dtype=np.uint8)[ids]


def convert_from_segmentation_label(label):
    ids = np.argmax(label, axis=-1).astype(np.uint8)
    if np.any(ids >= len(palette)):
        raise ValueError("Class outside the book's 13-class palette")
    raw = np.zeros((*ids.shape, 3), dtype=np.uint8)
    raw[..., 2] = ids
    color = np.asarray(palette, dtype=np.uint8)[ids][..., ::-1].copy()
    return raw, color
