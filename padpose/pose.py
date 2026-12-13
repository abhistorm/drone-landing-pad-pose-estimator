"""Turn detections into drone pose estimates (proposed method + baseline)."""
from __future__ import annotations

import numpy as np

from .detector import Detection, detect_baseline
from .geometry import Camera, Pose, pose_from_centre_and_yaw, yaw_from_heading_vector
from .scene import PadConfig


def white_area_fraction(pad: PadConfig) -> float:
    """Fraction of the pad disk covered by white rings + centre.

    Ring i spans [edges[i-1], edges[i]) and is white for even i (0-based,
    counting the centre disk as ring 0). The red arrow covers part of the
    white, which the baseline ignores -- one of its (honest) weaknesses.
    """
    edges = (0.0,) + pad.ring_edges
    white = 0.0
    for i in range(len(edges) - 1):
        if i % 2 == 0:
            white += edges[i + 1] ** 2 - edges[i] ** 2
    return white / pad.radius_m ** 2


def estimate_pose(detection: Detection, camera: Camera,
                  pad: PadConfig) -> Pose | None:
    """Proposed estimator: circle centre/radius + arrow heading -> pose."""
    if detection.heading_uv is None:
        return None
    du = detection.heading_uv[0] - detection.centre_uv[0]
    dv = detection.heading_uv[1] - detection.centre_uv[1]
    if np.hypot(du, dv) < 3.0:      # arrow too close to centre to trust
        return None
    yaw = yaw_from_heading_vector(du, dv)
    return pose_from_centre_and_yaw(detection.centre_uv, detection.radius_px,
                                    yaw, pad.radius_m, camera)


def estimate_pose_baseline(image: np.ndarray, camera: Camera,
                           pad: PadConfig) -> Pose | None:
    """Naive baseline: bright-pixel centroid, area-based altitude, yaw = 0."""
    result = detect_baseline(image)
    if result is None:
        return None
    centre, n_bright = result
    disk_area = n_bright / white_area_fraction(pad)
    radius_px = float(np.sqrt(disk_area / np.pi))
    return pose_from_centre_and_yaw(centre, radius_px, 0.0,
                                    pad.radius_m, camera)
