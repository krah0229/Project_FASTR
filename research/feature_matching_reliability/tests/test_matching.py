import numpy as np
import pytest

from fmr import config, dataset, diagnostics, geometry, matching

IMG = dataset.load_image(("skimage", "astronaut"))
H_TRUE = geometry.sample_homography(np.random.default_rng(3), IMG.shape[1], IMG.shape[0])
WARPED = geometry.warp(IMG, H_TRUE)


@pytest.mark.parametrize("method", config.METHODS)
def test_clean_pair_is_recovered_accurately(method):
    ref = matching.describe(method, IMG)
    res = matching.match_to_reference(method, ref, WARPED)
    h, w = IMG.shape
    assert res.H is not None
    assert geometry.corner_error(res.H, H_TRUE, w, h) < 2.0
    assert res.n_inliers >= 15
    assert res.n_kp_ref <= config.MAX_KEYPOINTS and res.n_kp_query <= config.MAX_KEYPOINTS


def test_blank_query_fails_gracefully():
    ref = matching.describe("SIFT", IMG)
    res = matching.match_to_reference("SIFT", ref, np.zeros_like(IMG))
    assert res.H is None and res.n_inliers == 0
    feats = diagnostics.compute(res, IMG.shape[1], IMG.shape[0])
    assert feats["h_ok"] == 0.0 and all(np.isfinite(v) for v in feats.values())


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError):
        matching.describe("NOPE", IMG)


def test_diagnostics_cover_exactly_the_declared_features_and_are_finite():
    ref = matching.describe("ORB", IMG)
    res = matching.match_to_reference("ORB", ref, WARPED)
    feats = diagnostics.compute(res, IMG.shape[1], IMG.shape[0])
    assert tuple(feats) == diagnostics.FEATURES
    assert all(np.isfinite(v) for v in feats.values())
    assert feats["h_ok"] == 1.0 and 0.0 < feats["inlier_ratio"] <= 1.0


def test_diagnostics_are_label_free():
    """The monitor inputs may never see ground truth: compute() takes only the match and the size."""
    import inspect

    assert list(inspect.signature(diagnostics.compute).parameters) == ["res", "w", "h"]
