"""Synthetic scene rendering, from scratch with NumPy only.

Every pixel is back-projected through the pinhole model onto the ground
plane, and its colour is decided by where it lands in pad coordinates:

* concentric black/white rings (outer radius ``PadConfig.radius_m``),
* a red asymmetric heading arrow along pad ``+X`` (breaks the rotational
  symmetry so yaw is observable),
* four blue corner markers outside the disk,
* a mid-grey chequered ground texture everywhere else.

On top of the clean render we apply, in order: a linear lighting gradient,
an optional occluding rectangle (a grey obstacle / shadow block), a 3x3 box
blur and Gaussian sensor noise. All randomness comes from a caller-supplied
``numpy.random.Generator`` so scenes are fully reproducible.

These are SYNTHETIC images. They are a controlled test-bed for the geometry
and the detector, not a substitute for real camera footage.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import Camera, Pose, camera_axes


@dataclass(frozen=True)
class PadConfig:
    radius_m: float = 1.0           # outer ring radius
    ring_edges: tuple = (0.25, 0.45, 0.65, 0.85, 1.0)  # ring boundaries (m)
    corner_offset_m: float = 0.92   # blue corner markers at (+-c, +-c)
    corner_half_m: float = 0.13


@dataclass
class SceneParams:
    pose: Pose
    occlusion: float = 0.0       # target occluded fraction of the pad disk
    noise_sigma: float = 5.0     # Gaussian noise, grey levels
    blur: bool = True
    light_gx: float = 0.0        # lighting gradient, fraction across image
    light_gy: float = 0.0


# Colours (RGB). Background grey sits strictly between the black rings and
# the white rings so a two-sided threshold isolates the pad disk.
WHITE = np.array([235.0, 235.0, 235.0])
BLACK = np.array([22.0, 22.0, 22.0])
RED = np.array([225.0, 35.0, 30.0])      # heading arrow
BLUE = np.array([35.0, 85.0, 220.0])     # corner markers
GROUND_A = np.array([98.0, 98.0, 98.0])
GROUND_B = np.array([124.0, 124.0, 124.0])
OCCLUDER = np.array([112.0, 108.0, 100.0])


def sample_params(rng: np.random.Generator) -> SceneParams:
    """Draw a random pose + nuisance parameters.

    Altitude 2.5-9 m; horizontal offset up to 45% of altitude (so the pad is
    usually, but not always, fully in frame at low altitude); yaw uniform.
    Occlusion: 35% of scenes clean, the rest occluded by up to ~35% of the
    pad disk area.
    """
    altitude = float(rng.uniform(2.5, 9.0))
    offset = float(rng.uniform(0.0, 0.45)) * altitude
    angle = float(rng.uniform(-np.pi, np.pi))
    pose = Pose(x=offset * np.cos(angle), y=offset * np.sin(angle),
                altitude=altitude, yaw=float(rng.uniform(-np.pi, np.pi)))
    if rng.random() < 0.35:
        occlusion = 0.0
    else:
        occlusion = float(rng.uniform(0.05, 0.35))
    return SceneParams(
        pose=pose,
        occlusion=occlusion,
        noise_sigma=float(rng.uniform(2.0, 9.0)),
        blur=bool(rng.random() < 0.8),
        light_gx=float(rng.uniform(-0.22, 0.22)),
        light_gy=float(rng.uniform(-0.22, 0.22)),
    )


def _pad_pattern(X: np.ndarray, Y: np.ndarray, pad: PadConfig) -> np.ndarray:
    """Clean RGB image for ground coordinates X, Y (metres, pad frame)."""
    img = np.empty(X.shape + (3,), dtype=np.float64)
    # Chequered ground texture, 0.6 m tiles.
    checker = ((np.floor(X / 0.6) + np.floor(Y / 0.6)) % 2).astype(bool)
    img[checker] = GROUND_A
    img[~checker] = GROUND_B

    r = np.hypot(X, Y)
    edges = (0.0,) + pad.ring_edges
    for i in range(len(edges) - 1):
        ring = (r >= edges[i]) & (r < edges[i + 1])
        img[ring] = WHITE if i % 2 == 0 else BLACK

    # Blue corner markers (outside the disk, ignored by the detector mask).
    c, half = pad.corner_offset_m, pad.corner_half_m
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            m = (np.abs(X - sx * c) < half) & (np.abs(Y - sy * c) < half)
            img[m] = BLUE

    # Red heading arrow along +X: shaft + triangular head. Symmetric about
    # the X axis, so its centroid lies on +X and gives the heading.
    shaft = (X > 0.10) & (X < 0.58) & (np.abs(Y) < 0.085)
    head_half_width = 0.24 * (0.98 - X) / (0.98 - 0.52)
    head = (X >= 0.52) & (X < 0.98) & (np.abs(Y) < head_half_width)
    img[shaft | head] = RED
    return img


def _box_blur(img: np.ndarray) -> np.ndarray:
    """3x3 box blur with edge replication (pure NumPy)."""
    padded = np.pad(img, ((1, 1), (1, 1), (0, 0)), mode="edge")
    out = np.zeros_like(img)
    for du in range(3):
        for dv in range(3):
            out += padded[dv:dv + img.shape[0], du:du + img.shape[1]]
    return out / 9.0


def _apply_occlusion(img: np.ndarray, params: SceneParams, camera: Camera,
                     pad: PadConfig, rng: np.random.Generator) -> float:
    """Paint a grey rectangle over part of the pad. Returns the fraction of
    the pad disk area actually covered (measured on the clean mask)."""
    if params.occlusion <= 0:
        return 0.0
    from .geometry import project_point, pad_radius_px

    cu, cv = project_point((0.0, 0.0), params.pose, camera)
    r_px = pad_radius_px(pad.radius_m, params.pose.altitude, camera)
    # Rectangle sized so its area is roughly `occlusion` x disk area,
    # centred at a random point within the disk.
    side = np.sqrt(params.occlusion * np.pi) * r_px * float(rng.uniform(0.8, 1.25))
    w = side * float(rng.uniform(0.7, 1.5))
    hgt = side * side / w
    ou = cu + float(rng.uniform(-0.55, 0.55)) * r_px
    ov = cv + float(rng.uniform(-0.55, 0.55)) * r_px
    u0, u1 = int(max(0, ou - w / 2)), int(min(camera.width, ou + w / 2))
    v0, v1 = int(max(0, ov - hgt / 2)), int(min(camera.height, ov + hgt / 2))
    if u1 <= u0 or v1 <= v0:
        return 0.0
    # Measure covered fraction of the disk before painting.
    uu, vv = camera.pixel_grid()
    disk = (uu - cu) ** 2 + (vv - cv) ** 2 <= r_px ** 2
    covered = np.zeros_like(disk)
    covered[v0:v1, u0:u1] = True
    frac = float((disk & covered).sum() / max(disk.sum(), 1))
    img[v0:v1, u0:u1] = OCCLUDER
    return frac


def render_scene(params: SceneParams, camera: Camera, pad: PadConfig,
                 rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    """Render one synthetic downward-camera image.

    Returns ``(image_uint8_rgb, ground_truth)`` where ground truth carries
    the pose and the *measured* occluded fraction of the pad disk.
    """
    pose = params.pose
    u, v = camera.pixel_grid()
    a = (u - camera.cx) / camera.focal_px
    b = (v - camera.cy) / camera.focal_px
    right, down = camera_axes(pose.yaw)
    X = pose.x + pose.altitude * (a * right[0] + b * down[0])
    Y = pose.y + pose.altitude * (a * right[1] + b * down[1])

    img = _pad_pattern(X, Y, pad)

    # Lighting gradient (multiplicative, +/- ~11% at the edges).
    gain = (1.0 + params.light_gx * (u / camera.width - 0.5)
            + params.light_gy * (v / camera.height - 0.5))
    img = img * gain[..., None]

    occluded_frac = _apply_occlusion(img, params, camera, pad, rng)

    if params.blur:
        img = _box_blur(img)
    if params.noise_sigma > 0:
        img = img + rng.normal(0.0, params.noise_sigma, img.shape)

    image = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    truth = {
        "x": pose.x, "y": pose.y, "altitude": pose.altitude, "yaw": pose.yaw,
        "occlusion_target": params.occlusion,
        "occlusion_measured": occluded_frac,
        "noise_sigma": params.noise_sigma,
    }
    return image, truth
