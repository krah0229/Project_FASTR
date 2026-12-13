"""Label-free diagnostics: signals a deployed system can compute at run time.

Nothing in this module may touch ground truth. These features are the *only*
inputs the failure predictors in selfcheck.py are allowed to see.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from . import geometry
from .matching import MatchResult

FEATURES = (
    "log_kp_min",  # log(1 + fewest keypoints in either image)
    "log_good",  # log(1 + matches surviving the ratio test)
    "good_frac",  # surviving matches per keypoint
    "log_inliers",  # log(1 + RANSAC inliers)
    "inlier_ratio",  # inliers / surviving matches
    "grid_coverage",  # fraction of a 4x4 grid containing an inlier
    "hull_area_frac",  # convex-hull area of inliers / image area
    "median_residual",  # median inlier reprojection error (px, capped at 10)
    "log_area_ratio",  # log(area of mapped image quad / image area)
    "quad_convex",  # 1 if the mapped image quad is convex
    "h_ok",  # 1 if a finite homography was returned
)

_RESIDUAL_CAP = 10.0


def compute(res: MatchResult, w: int, h: int) -> dict[str, float]:
    """Compute the label-free feature vector for one match attempt."""
    n_kp_min = min(res.n_kp_ref, res.n_kp_query)
    feats = {
        "log_kp_min": math.log1p(n_kp_min),
        "log_good": math.log1p(res.n_good),
        "good_frac": res.n_good / max(1, n_kp_min),
        "log_inliers": math.log1p(res.n_inliers),
        "inlier_ratio": res.n_inliers / res.n_good if res.n_good > 0 else 0.0,
        "grid_coverage": 0.0,
        "hull_area_frac": 0.0,
        "median_residual": _RESIDUAL_CAP,
        "log_area_ratio": 0.0,
        "quad_convex": 0.0,
        "h_ok": 0.0,
    }
    if res.H is None:
        return feats

    feats["h_ok"] = 1.0
    pts = res.inliers_ref
    if len(pts) > 0:
        ix = np.clip((pts[:, 0] / w * 4).astype(int), 0, 3)
        iy = np.clip((pts[:, 1] / h * 4).astype(int), 0, 3)
        feats["grid_coverage"] = len(set(zip(ix.tolist(), iy.tolist()))) / 16.0
        proj = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), res.H).reshape(-1, 2)
        resid = np.linalg.norm(proj - res.inliers_query, axis=1)
        if np.all(np.isfinite(resid)):
            feats["median_residual"] = float(min(np.median(resid), _RESIDUAL_CAP))
    if len(pts) >= 3:
        hull = cv2.convexHull(pts.astype(np.float32))
        feats["hull_area_frac"] = float(min(cv2.contourArea(hull) / float(w * h), 1.0))

    area_ratio, convex = geometry.quad_stats(res.H, w, h)
    if math.isfinite(area_ratio) and area_ratio > 0:
        feats["log_area_ratio"] = float(np.clip(math.log(area_ratio), -5.0, 5.0))
    feats["quad_convex"] = 1.0 if convex else 0.0
    return feats
