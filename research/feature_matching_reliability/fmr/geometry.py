"""Ground-truth homographies and the corner-error metric.

The corner-error protocol follows the HPatches / SuperPoint convention: map the
four image corners with the true and the estimated homography and average the
distance between the results.
"""

from __future__ import annotations

import cv2
import numpy as np


def corners(w: int, h: int) -> np.ndarray:
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)


def polygon_area(q: np.ndarray) -> float:
    x, y = q[:, 0], q[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def is_convex(q: np.ndarray) -> bool:
    signs = []
    for i in range(4):
        a, b, c = q[i], q[(i + 1) % 4], q[(i + 2) % 4]
        signs.append((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
    return all(s > 0 for s in signs) or all(s < 0 for s in signs)


def sample_homography(
    rng: np.random.Generator,
    w: int,
    h: int,
    max_shift: float = 0.12,
    max_rot_deg: float = 15.0,
    scale: tuple[float, float] = (0.85, 1.15),
    max_tries: int = 200,
) -> np.ndarray:
    """Sample a plausible random homography (rotation, scale, corner jitter).

    The quadrilateral must stay convex and keep between 60% and 150% of the
    original area, which rules out degenerate, near-singular warps.
    """
    c = corners(w, h)
    centre = np.array([(w - 1) / 2.0, (h - 1) / 2.0])
    for _ in range(max_tries):
        shift = rng.uniform(-max_shift, max_shift, size=(4, 2)) * np.array([w, h])
        theta = np.deg2rad(rng.uniform(-max_rot_deg, max_rot_deg))
        s = rng.uniform(*scale)
        rot = s * np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        dst = (c - centre) @ rot.T + centre + shift
        area_ratio = polygon_area(dst) / polygon_area(c)
        if not is_convex(dst) or not (0.6 <= area_ratio <= 1.5):
            continue
        H = cv2.getPerspectiveTransform(c.astype(np.float32), dst.astype(np.float32))
        if np.all(np.isfinite(H)):
            return H.astype(np.float64)
    raise RuntimeError("Could not sample a valid homography")


def warp(img: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Warp img with H (point p in img lands at H @ p in the output)."""
    h, w = img.shape[:2]
    return cv2.warpPerspective(
        img, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )


def map_corners(H: np.ndarray, w: int, h: int) -> np.ndarray:
    pts = corners(w, h).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(4, 2)


def corner_error(H_est: np.ndarray | None, H_true: np.ndarray, w: int, h: int) -> float:
    """Mean corner error in pixels. inf if no valid homography was estimated."""
    if H_est is None or not np.all(np.isfinite(H_est)):
        return float("inf")
    est = map_corners(H_est, w, h)
    if not np.all(np.isfinite(est)):
        return float("inf")
    true = map_corners(H_true, w, h)
    return float(np.mean(np.linalg.norm(est - true, axis=1)))


def quad_stats(H: np.ndarray, w: int, h: int) -> tuple[float, bool]:
    """(area ratio, convex?) of the image quadrilateral after mapping with H."""
    q = map_corners(H, w, h)
    if not np.all(np.isfinite(q)):
        return float("nan"), False
    return polygon_area(q) / float(w * h), is_convex(q)
