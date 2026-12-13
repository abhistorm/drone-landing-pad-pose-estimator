"""Pad detection from a single downward image, pure NumPy.

Pipeline
--------
1. Two-sided threshold: the pad disk is made of near-white and near-black
   rings plus a red arrow, while the ground is mid-grey. A pixel belongs to
   the pad if all channels are bright, all are dark, or it is red-dominant.
   (Blue corner markers deliberately fall outside the mask.)
2. Outer boundary points of that mask (leftmost/rightmost per row,
   topmost/bottommost per column).
3. RANSAC circle fit over the boundary, then an algebraic (Kasa) refit on
   the inliers. This is what makes the estimate survive partial occlusion
   and the pad clipping the image edge: a centroid would be dragged toward
   the visible part, a circle fit is not.
4. Heading: centroid of red-dominant pixels relative to the fitted centre.

The naive baseline (bright-pixel centroid, no yaw) lives here too, so the
comparison in the experiment is apples-to-apples on the same images.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Detection:
    centre_uv: tuple[float, float]
    radius_px: float
    heading_uv: tuple[float, float] | None   # red-arrow centroid, if seen
    inlier_fraction: float
    n_boundary: int
    n_red: int


def pad_mask(image: np.ndarray) -> np.ndarray:
    """Boolean mask of pad-disk pixels (white rings, black rings, red arrow)."""
    img = image.astype(np.float64)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    bright = (r > 170) & (g > 170) & (b > 170)
    dark = (r < 70) & (g < 70) & (b < 70)
    red = red_mask(image)
    return bright | dark | red


def red_mask(image: np.ndarray) -> np.ndarray:
    img = image.astype(np.float64)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    return (r > 140) & (r - g > 70) & (r - b > 70)


def bright_mask(image: np.ndarray) -> np.ndarray:
    img = image.astype(np.float64)
    return (img[..., 0] > 170) & (img[..., 1] > 170) & (img[..., 2] > 170)


def mask_centroid(mask: np.ndarray) -> tuple[float, float] | None:
    """(u, v) centroid of a boolean mask, or None if empty."""
    vs, us = np.nonzero(mask)
    if len(us) == 0:
        return None
    return float(us.mean()), float(vs.mean())


def boundary_points(mask: np.ndarray) -> np.ndarray:
    """Outer boundary pixels as an (N, 2) array of (u, v)."""
    pts = []
    rows = np.nonzero(mask.any(axis=1))[0]
    for v in rows:
        us = np.nonzero(mask[v])[0]
        pts.append((us[0], v))
        pts.append((us[-1], v))
    cols = np.nonzero(mask.any(axis=0))[0]
    for u in cols:
        vs = np.nonzero(mask[:, u])[0]
        pts.append((u, vs[0]))
        pts.append((u, vs[-1]))
    if not pts:
        return np.empty((0, 2), dtype=np.float64)
    return np.unique(np.asarray(pts, dtype=np.float64), axis=0)


def circle_through_3pts(p1, p2, p3):
    """Circumcircle of three points -> (cu, cv, radius) or None if collinear."""
    d = 2.0 * (p1[0] * (p2[1] - p3[1]) + p2[0] * (p3[1] - p1[1])
               + p3[0] * (p1[1] - p2[1]))
    if abs(d) < 1e-9:
        return None
    sq1, sq2, sq3 = (p1 @ p1), (p2 @ p2), (p3 @ p3)
    cu = (sq1 * (p2[1] - p3[1]) + sq2 * (p3[1] - p1[1])
          + sq3 * (p1[1] - p2[1])) / d
    cv = (sq1 * (p3[0] - p2[0]) + sq2 * (p1[0] - p3[0])
          + sq3 * (p2[0] - p1[0])) / d
    return float(cu), float(cv), float(np.hypot(p1[0] - cu, p1[1] - cv))


def algebraic_circle_fit(pts: np.ndarray):
    """Kasa algebraic circle fit -> (cu, cv, radius) or None."""
    if len(pts) < 3:
        return None
    x, y = pts[:, 0], pts[:, 1]
    A = np.column_stack([2.0 * x, 2.0 * y, np.ones_like(x)])
    rhs = x ** 2 + y ** 2
    try:
        sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cu, cv, c = sol
    r2 = c + cu ** 2 + cv ** 2
    if r2 <= 0:
        return None
    return float(cu), float(cv), float(np.sqrt(r2))


def ransac_circle(pts: np.ndarray, rng: np.random.Generator,
                  iterations: int = 250, tol_px: float = 2.0,
                  min_radius: float = 8.0, max_radius: float = 400.0):
    """RANSAC circle fit. Returns (cu, cv, radius, inlier_mask) or None."""
    n = len(pts)
    if n < 12:
        return None
    best = None  # (n_inliers, cu, cv, radius, inliers)
    idx = rng.integers(0, n, size=(iterations, 3))
    for i in range(iterations):
        i1, i2, i3 = idx[i]
        if i1 == i2 or i2 == i3 or i1 == i3:
            continue
        circ = circle_through_3pts(pts[i1], pts[i2], pts[i3])
        if circ is None:
            continue
        cu, cv, radius = circ
        if not (min_radius <= radius <= max_radius):
            continue
        dist = np.abs(np.hypot(pts[:, 0] - cu, pts[:, 1] - cv) - radius)
        inliers = dist <= tol_px
        count = int(inliers.sum())
        if best is None or count > best[0]:
            best = (count, cu, cv, radius, inliers)
    if best is None or best[0] < 12:
        return None
    # Algebraic refit on inliers, then re-select inliers once.
    refit = algebraic_circle_fit(pts[best[4]])
    if refit is not None and min_radius <= refit[2] <= max_radius:
        cu, cv, radius = refit
        dist = np.abs(np.hypot(pts[:, 0] - cu, pts[:, 1] - cv) - radius)
        inliers = dist <= tol_px
        if inliers.sum() >= 12:
            refit2 = algebraic_circle_fit(pts[inliers])
            if refit2 is not None:
                cu, cv, radius = refit2
                dist = np.abs(np.hypot(pts[:, 0] - cu, pts[:, 1] - cv) - radius)
                inliers = dist <= tol_px
        return cu, cv, radius, inliers
    return best[1], best[2], best[3], best[4]


def detect_pad(image: np.ndarray, rng: np.random.Generator) -> Detection | None:
    """Full detector: RANSAC circle + red heading-arrow centroid."""
    mask = pad_mask(image)
    if mask.sum() < 80:
        return None
    pts = boundary_points(mask)
    fit = ransac_circle(pts, rng)
    if fit is None:
        return None
    cu, cv, radius, inliers = fit
    # Boundary pixels are the outermost mask pixel *centres*; after blur the
    # threshold crossing sits ~half a pixel outside them, so the raw fit
    # underestimates the radius (and overestimates altitude) systematically.
    radius = radius + 0.5
    red = red_mask(image)
    heading = mask_centroid(red) if red.sum() >= 6 else None
    return Detection(
        centre_uv=(cu, cv), radius_px=radius, heading_uv=heading,
        inlier_fraction=float(inliers.mean()) if len(pts) else 0.0,
        n_boundary=len(pts), n_red=int(red.sum()),
    )


def detect_baseline(image: np.ndarray):
    """Naive baseline: centroid of bright pixels + radius from bright area.

    The white rings + centre cover a known fraction of the disk area
    (computed from the ring geometry in the experiment); here we simply
    return the bright centroid and bright-pixel count and let the caller
    convert. No yaw is estimated (assumed zero).
    """
    bright = bright_mask(image)
    centre = mask_centroid(bright)
    if centre is None or bright.sum() < 40:
        return None
    return centre, int(bright.sum())
