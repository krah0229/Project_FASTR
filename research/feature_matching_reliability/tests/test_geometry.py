import numpy as np
import pytest

from fmr import geometry

W, H = 256, 192


def test_sampled_homographies_are_plausible():
    rng = np.random.default_rng(0)
    for _ in range(50):
        Hm = geometry.sample_homography(rng, W, H)
        area_ratio, convex = geometry.quad_stats(Hm, W, H)
        assert convex
        assert 0.6 <= area_ratio <= 1.5


def test_sampling_is_deterministic():
    a = geometry.sample_homography(np.random.default_rng([0, 1, 2, 3]), W, H)
    b = geometry.sample_homography(np.random.default_rng([0, 1, 2, 3]), W, H)
    assert np.array_equal(a, b)


def test_corner_error_zero_for_identical_homography():
    Hm = geometry.sample_homography(np.random.default_rng(1), W, H)
    assert geometry.corner_error(Hm, Hm, W, H) == pytest.approx(0.0, abs=1e-9)


def test_corner_error_of_pure_translation():
    true = np.eye(3)
    est = np.array([[1, 0, 3.0], [0, 1, 4.0], [0, 0, 1]])
    assert geometry.corner_error(est, true, W, H) == pytest.approx(5.0)


def test_corner_error_is_infinite_without_a_homography():
    assert geometry.corner_error(None, np.eye(3), W, H) == float("inf")
    assert geometry.corner_error(np.full((3, 3), np.nan), np.eye(3), W, H) == float("inf")


def test_warp_moves_a_point_where_the_homography_says():
    img = np.zeros((H, W), dtype=np.uint8)
    img[50:54, 60:64] = 255  # small bright square around (61.5, 51.5)
    shift = np.array([[1, 0, 20.0], [0, 1, 10.0], [0, 0, 1]])
    out = geometry.warp(img, shift)
    ys, xs = np.nonzero(out > 128)
    assert xs.mean() == pytest.approx(61.5 + 20.0, abs=0.6)
    assert ys.mean() == pytest.approx(51.5 + 10.0, abs=0.6)
