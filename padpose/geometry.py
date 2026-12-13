"""Pinhole camera geometry for a nadir (downward-looking) drone camera.

Conventions
-----------
* World frame: ``X`` east, ``Y`` north, ground plane ``z = 0``. The landing
  pad centre is the world origin.
* Drone pose: position ``(x, y)`` in metres, altitude ``h`` in metres and
  yaw ``psi`` in radians. ``psi`` is the angle of the camera's image-right
  axis measured counter-clockwise from world ``+X`` (seen from above).
* Image frame: ``u`` right, ``v`` down, principal point at the image centre,
  focal length ``f`` in pixels.

With ``right = (cos psi, sin psi)`` and ``down = (sin psi, -cos psi)`` a
ground point ``P`` seen by a drone at ``C = (x, y)`` projects to

    u = cx + f * dot(P - C, right) / h
    v = cy + f * dot(P - C, down)  / h

and the pad ``+X`` axis points along ``(cos psi, sin psi)`` in image
coordinates, which is what makes yaw recoverable from the heading arrow.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Camera:
    """Square pinhole camera."""

    width: int = 256
    height: int = 256
    focal_px: float = 200.0

    @property
    def cx(self) -> float:
        return (self.width - 1) / 2.0

    @property
    def cy(self) -> float:
        return (self.height - 1) / 2.0

    def pixel_grid(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (u, v) coordinate grids of shape (height, width)."""
        u = np.arange(self.width, dtype=np.float64)
        v = np.arange(self.height, dtype=np.float64)
        return np.meshgrid(u, v)


@dataclass(frozen=True)
class Pose:
    """Drone pose relative to the pad centre."""

    x: float          # metres east of pad centre
    y: float          # metres north of pad centre
    altitude: float   # metres above ground
    yaw: float        # radians, see module docstring

    @property
    def radial_offset(self) -> float:
        return float(np.hypot(self.x, self.y))


def wrap_angle(angle: float | np.ndarray):
    """Wrap angle(s) to (-pi, pi]."""
    return (np.asarray(angle, dtype=np.float64) + np.pi) % (2.0 * np.pi) - np.pi


def camera_axes(yaw: float) -> tuple[np.ndarray, np.ndarray]:
    """Image-right and image-down unit vectors expressed in world XY."""
    right = np.array([np.cos(yaw), np.sin(yaw)])
    down = np.array([np.sin(yaw), -np.cos(yaw)])
    return right, down


def project_point(point_xy, pose: Pose, camera: Camera) -> tuple[float, float]:
    """Project a ground-plane point (metres) to pixel coordinates (u, v)."""
    if pose.altitude <= 0:
        raise ValueError("altitude must be positive")
    right, down = camera_axes(pose.yaw)
    rel = np.asarray(point_xy, dtype=np.float64) - np.array([pose.x, pose.y])
    u = camera.cx + camera.focal_px * float(rel @ right) / pose.altitude
    v = camera.cy + camera.focal_px * float(rel @ down) / pose.altitude
    return float(u), float(v)


def ground_point(u: float, v: float, pose: Pose, camera: Camera) -> np.ndarray:
    """Back-project a pixel to the ground plane given the true pose."""
    right, down = camera_axes(pose.yaw)
    a = (u - camera.cx) / camera.focal_px
    b = (v - camera.cy) / camera.focal_px
    return np.array([pose.x, pose.y]) + pose.altitude * (a * right + b * down)


def pad_radius_px(pad_radius_m: float, altitude: float, camera: Camera) -> float:
    """Apparent radius (px) of a ground circle of radius ``pad_radius_m``."""
    if altitude <= 0:
        raise ValueError("altitude must be positive")
    return camera.focal_px * pad_radius_m / altitude


def altitude_from_radius_px(radius_px: float, pad_radius_m: float,
                            camera: Camera) -> float:
    """Invert :func:`pad_radius_px`."""
    if radius_px <= 0:
        raise ValueError("radius_px must be positive")
    return camera.focal_px * pad_radius_m / radius_px


def pose_from_centre_and_yaw(centre_uv, radius_px: float, yaw: float,
                             pad_radius_m: float, camera: Camera) -> Pose:
    """Recover the full pose from the pad centre pixel, its radius and yaw.

    The vector from the drone to the pad centre is
    ``h * (a * right + b * down)`` with ``a, b`` the normalised centre
    offset, so the drone position is the negative of that vector.
    """
    altitude = altitude_from_radius_px(radius_px, pad_radius_m, camera)
    right, down = camera_axes(yaw)
    a = (centre_uv[0] - camera.cx) / camera.focal_px
    b = (centre_uv[1] - camera.cy) / camera.focal_px
    drone_xy = -altitude * (a * right + b * down)
    return Pose(x=float(drone_xy[0]), y=float(drone_xy[1]),
                altitude=float(altitude), yaw=float(wrap_angle(yaw)))


def yaw_from_heading_vector(du: float, dv: float) -> float:
    """Yaw from the image-space direction of the pad ``+X`` (arrow) axis."""
    if du == 0.0 and dv == 0.0:
        raise ValueError("heading vector must be non-zero")
    return float(np.arctan2(dv, du))
