import numpy as np
import pytest

from fmr import config, dataset, degradations

IMG = dataset.load_image(("skimage", "camera"), max_side=256)


@pytest.mark.parametrize("kind", config.DEGRADATIONS)
def test_output_is_uint8_with_same_shape(kind):
    for sev in config.SEVERITIES:
        out = degradations.apply(IMG, kind, sev, np.random.default_rng(0))
        assert out.shape == IMG.shape and out.dtype == np.uint8


@pytest.mark.parametrize("kind", config.DEGRADATIONS)
def test_severity_zero_is_an_unchanged_copy(kind):
    out = degradations.apply(IMG, kind, 0, np.random.default_rng(0))
    assert np.array_equal(out, IMG) and out is not IMG


@pytest.mark.parametrize("kind", config.DEGRADATIONS)
def test_same_seed_gives_identical_output(kind):
    a = degradations.apply(IMG, kind, 3, np.random.default_rng([7, 7]))
    b = degradations.apply(IMG, kind, 3, np.random.default_rng([7, 7]))
    assert np.array_equal(a, b)


@pytest.mark.parametrize("kind", config.DEGRADATIONS)
def test_higher_severity_never_looks_closer_to_the_clean_frame(kind):
    psnr = [degradations.strength(IMG, degradations.apply(IMG, kind, s, np.random.default_rng(0)))[0]
            for s in config.SEVERITIES]
    assert all(b <= a + 0.5 for a, b in zip(psnr, psnr[1:])), psnr  # 0.5 dB slack for randomness


def test_invalid_arguments_are_rejected():
    with pytest.raises(ValueError):
        degradations.apply(IMG, "nonsense", 1, np.random.default_rng(0))
    with pytest.raises(ValueError):
        degradations.apply(IMG, "jpeg", 6, np.random.default_rng(0))


def test_strength_of_identical_frames():
    psnr, ssim = degradations.strength(IMG, IMG.copy())
    assert np.isnan(psnr) and ssim == 1.0


def test_motion_kernel_is_normalised():
    for length in (5, 9, 31):
        for angle in (0.0, 33.0, 90.0, 157.0):
            k = degradations.motion_kernel(length, angle)
            assert k.sum() == pytest.approx(1.0, abs=1e-5)
