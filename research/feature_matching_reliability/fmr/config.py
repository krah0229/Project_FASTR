"""Single source of truth for every experimental constant.

Changing a value here changes the experiment; nothing is hidden in the code.
"""

from __future__ import annotations

# --- Data -----------------------------------------------------------------
# Images that ship inside scikit-image, so the study needs no downloads.
DEFAULT_IMAGES = (
    "astronaut",
    "camera",
    "coffee",
    "chelsea",
    "rocket",
    "brick",
    "gravel",
    "moon",
    "coins",
    "immunohistochemistry",
    "hubble_deep_field",
    "retina",
)
QUICK_IMAGES = ("astronaut", "coffee", "rocket")
MAX_SIDE = 512  # every image is resized so its longest side is this many px

# --- Methods (OpenCV defaults, deliberately untuned) -----------------------
METHODS = ("SIFT", "ORB", "AKAZE", "BRISK")
MAX_KEYPOINTS = 2000  # keep the strongest N keypoints per image, for fairness
RATIO_TEST = 0.75  # Lowe ratio test
RANSAC_THRESHOLD_PX = 3.0
RANSAC_MAX_ITERS = 2000
RANSAC_CONFIDENCE = 0.995

# --- Degradations (applied to the query frame only) -------------------------
DEGRADATIONS = (
    "gaussian_noise",
    "gaussian_blur",
    "motion_blur",
    "low_light",
    "jpeg",
    "illumination_gradient",
)
SEVERITIES = (1, 2, 3, 4, 5)  # 0 (clean) is always included

# --- Evaluation ------------------------------------------------------------
SUCCESS_PX = 3.0  # a homography is "correct" if mean corner error < this
N_HOMOGRAPHIES = 8  # random ground-truth homographies per image
QUICK_HOMOGRAPHIES = 2
DEFAULT_SEED = 0
N_BOOTSTRAP = 2000
BREAKDOWN_LEVEL = 0.5  # success rate that defines the "breakdown severity"
SENSITIVITY_PX = (1.0, 3.0, 5.0)  # success thresholds for the sensitivity table

# --- Self-check study (can the pipeline detect its own failures?) ----------
RULE_MIN_INLIERS = 15  # common rule of thumb: accept a homography with >= 15 inliers
CV_FOLDS = 5  # leave-images-out folds (capped at the number of images)
COVERAGE_LEVELS = (0.3, 0.5)  # keep only the most trusted results; report their error rate
RETENTION = 0.95  # share of correct results a monitor must keep when counting wrong ones it lets through

# Seed-stream identifiers: every random draw is keyed by (seed, stream, ...)
# so results never depend on loop order or on the number of workers.
STREAM_HOMOGRAPHY = 1
STREAM_DEGRADATION = 2
STREAM_FIGURE = 3
