"""Detector + descriptor + ratio-test matcher + RANSAC homography.

All four methods ship in standard OpenCV 4.x (opencv-python >= 4.8, < 5), use
default parameters, and are capped to the same number of keypoints. OpenCV 5
moved AKAZE and BRISK into the contrib package, hence the upper pin.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from . import config


@dataclass
class MatchResult:
    H: np.ndarray | None
    inliers_ref: np.ndarray  # (n, 2) inlier points in the reference image
    inliers_query: np.ndarray  # (n, 2) matching points in the query image
    n_kp_ref: int
    n_kp_query: int
    n_good: int
    n_inliers: int
    runtime_ms: float


@lru_cache(maxsize=None)
def _detector(method: str):
    """Return (detector, matcher norm). Cached per process."""
    if method == "SIFT":
        return cv2.SIFT_create(), cv2.NORM_L2
    if method == "ORB":
        return cv2.ORB_create(nfeatures=config.MAX_KEYPOINTS), cv2.NORM_HAMMING
    if method in ("AKAZE", "BRISK") and not hasattr(cv2, f"{method}_create"):
        raise RuntimeError(
            f"cv2 {cv2.__version__} has no {method}_create. "
            "Install the pinned requirements: pip install 'opencv-python>=4.8,<5'"
        )
    if method == "AKAZE":
        return cv2.AKAZE_create(), cv2.NORM_HAMMING
    if method == "BRISK":
        return cv2.BRISK_create(), cv2.NORM_HAMMING
    raise ValueError(f"Unknown method: {method!r}")


def describe(method: str, img: np.ndarray, cap: int = config.MAX_KEYPOINTS):
    """Detect and describe, keeping the `cap` strongest keypoints.

    Returns (points (N, 2) float32, descriptors or None).
    """
    det, _ = _detector(method)
    kps, des = det.detectAndCompute(img, None)
    if des is None or len(kps) == 0:
        return np.zeros((0, 2), dtype=np.float32), None
    pts = np.array([k.pt for k in kps], dtype=np.float32)
    if len(kps) > cap:
        response = np.array([k.response for k in kps], dtype=np.float64)
        keep = np.argsort(-response, kind="stable")[:cap]
        pts, des = pts[keep], des[keep]
    return pts, des


def match_to_reference(method: str, reference, query_img: np.ndarray) -> MatchResult:
    """Match a pre-computed reference (points, descriptors) to a query frame.

    The reported runtime covers the per-frame work only: detection and
    description of the query frame, matching, and RANSAC. The reference is
    treated as an offline-built map or template.
    """
    ref_pts, ref_des = reference
    _, norm = _detector(method)

    t0 = time.perf_counter()
    q_pts, q_des = describe(method, query_img)

    good_ref: list[int] = []
    good_query: list[int] = []
    if ref_des is not None and q_des is not None and len(ref_des) >= 2 and len(q_des) >= 2:
        knn = cv2.BFMatcher(norm).knnMatch(ref_des, q_des, k=2)
        for pair in knn:
            if len(pair) == 2 and pair[0].distance < config.RATIO_TEST * pair[1].distance:
                good_ref.append(pair[0].queryIdx)
                good_query.append(pair[0].trainIdx)

    H = None
    inl_ref = np.zeros((0, 2), dtype=np.float32)
    inl_query = np.zeros((0, 2), dtype=np.float32)
    if len(good_ref) >= 4:
        src = ref_pts[good_ref].reshape(-1, 1, 2)
        dst = q_pts[good_query].reshape(-1, 1, 2)
        H, mask = cv2.findHomography(
            src,
            dst,
            cv2.RANSAC,
            config.RANSAC_THRESHOLD_PX,
            maxIters=config.RANSAC_MAX_ITERS,
            confidence=config.RANSAC_CONFIDENCE,
        )
        if H is not None and mask is not None and np.all(np.isfinite(H)):
            keep = mask.ravel().astype(bool)
            inl_ref, inl_query = src[keep].reshape(-1, 2), dst[keep].reshape(-1, 2)
        else:
            H = None
    runtime_ms = (time.perf_counter() - t0) * 1000.0

    return MatchResult(
        H=None if H is None else H.astype(np.float64),
        inliers_ref=inl_ref,
        inliers_query=inl_query,
        n_kp_ref=int(len(ref_pts)),
        n_kp_query=int(len(q_pts)),
        n_good=int(len(good_ref)),
        n_inliers=int(len(inl_ref)),
        runtime_ms=float(runtime_ms),
    )
