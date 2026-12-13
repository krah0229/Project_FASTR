"""Sensor degradations with five calibrated severity levels.

Inspired by the ImageNet-C protocol (Hendrycks & Dietterich, 2019): each
degradation has severities 1..5, and severity 0 means "clean". Only NumPy and
OpenCV are used (scikit-image only for SSIM), and every function is
deterministic given its rng.

Mechatronics motivation for each degradation:
  gaussian_noise         high-gain sensor, long cable, EMI
  gaussian_blur          defocus, dirty lens
  motion_blur            vibration, fast-moving platform
  low_light              short exposure, poor lighting (with shot noise)
  jpeg                   low-bandwidth video link, recorded-video artefacts
  illumination_gradient  shadow, uneven lighting, vignetting
"""

from __future__ import annotations

import cv2
import numpy as np

SEVERITY_PARAMS = {
    "gaussian_noise": (5.0, 10.0, 20.0, 35.0, 55.0),  # sigma, on a 0..255 scale
    "gaussian_blur": (1.0, 2.0, 3.0, 4.5, 6.5),  # sigma in px
    "motion_blur": (5, 9, 15, 23, 31),  # kernel length in px (odd)
    "low_light": (0.7, 0.45, 0.3, 0.2, 0.12),  # exposure multiplier (pilot-calibrated)
    "jpeg": (40, 20, 10, 5, 2),  # JPEG quality
    "illumination_gradient": (0.3, 0.5, 0.7, 0.85, 0.95),  # darkest-side attenuation
}

_PHOTON_PEAK = 400.0  # photons at full exposure; sets the shot-noise level (pilot-calibrated)


def _clip_u8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def gaussian_noise(img: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    return _clip_u8(img.astype(np.float32) + rng.normal(0.0, sigma, img.shape).astype(np.float32))


def gaussian_blur(img: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    return cv2.GaussianBlur(img, (0, 0), sigmaX=float(sigma))


def motion_kernel(length: int, angle_deg: float) -> np.ndarray:
    k = np.zeros((length, length), dtype=np.float32)
    k[length // 2, :] = 1.0
    centre = ((length - 1) / 2.0, (length - 1) / 2.0)
    m = cv2.getRotationMatrix2D(centre, angle_deg, 1.0)
    k = cv2.warpAffine(k, m, (length, length), flags=cv2.INTER_LINEAR)
    total = float(k.sum())
    if total <= 0:  # cannot happen for odd lengths, kept as a safety net
        k = np.zeros((length, length), dtype=np.float32)
        k[length // 2, length // 2] = 1.0
        return k
    return k / total


def motion_blur(img: np.ndarray, length: int, rng: np.random.Generator) -> np.ndarray:
    angle = float(rng.uniform(0.0, 180.0))
    return cv2.filter2D(img, -1, motion_kernel(int(length), angle), borderType=cv2.BORDER_REFLECT)


def low_light(img: np.ndarray, scale: float, rng: np.random.Generator) -> np.ndarray:
    expected = img.astype(np.float64) / 255.0 * scale
    photons = rng.poisson(expected * _PHOTON_PEAK)
    out = photons / _PHOTON_PEAK + rng.normal(0.0, 0.005, img.shape)
    return _clip_u8(out * 255.0)


def jpeg(img: np.ndarray, quality: int, rng: np.random.Generator) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def illumination_gradient(img: np.ndarray, strength: float, rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape[:2]
    angle = float(rng.uniform(0.0, 2.0 * np.pi))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = (xx - (w - 1) / 2.0) * np.cos(angle) + (yy - (h - 1) / 2.0) * np.sin(angle)
    ramp = (u - u.min()) / max(float(u.max() - u.min()), 1e-6)
    return _clip_u8(img.astype(np.float32) * (1.0 - strength * ramp))


_FUNCS = {
    "gaussian_noise": gaussian_noise,
    "gaussian_blur": gaussian_blur,
    "motion_blur": motion_blur,
    "low_light": low_light,
    "jpeg": jpeg,
    "illumination_gradient": illumination_gradient,
}


def apply(img: np.ndarray, kind: str, severity: int, rng: np.random.Generator) -> np.ndarray:
    """Degrade img. severity 0 returns an unchanged copy and consumes no randomness."""
    if severity == 0:
        return img.copy()
    if kind not in _FUNCS:
        raise ValueError(f"Unknown degradation: {kind!r}")
    if not 1 <= severity <= 5:
        raise ValueError(f"severity must be 0..5, got {severity}")
    out = _FUNCS[kind](img, SEVERITY_PARAMS[kind][severity - 1], rng)
    assert out.shape == img.shape and out.dtype == np.uint8
    return out


def strength(clean: np.ndarray, degraded: np.ndarray) -> tuple[float, float]:
    """(PSNR in dB, SSIM) of a degraded frame against its clean version.

    Puts unlike degradations on a common, measurable axis (the idea behind
    causally grounded degradation taxonomies). PSNR is NaN for identical
    frames (severity 0) and SSIM is then exactly 1.
    """
    if np.array_equal(clean, degraded):
        return float("nan"), 1.0
    from skimage.metrics import structural_similarity  # lazy: only needed here

    mse = cv2.norm(clean, degraded, cv2.NORM_L2SQR) / clean.size
    psnr = float("nan") if mse <= 0 else float(10.0 * np.log10(255.0**2 / mse))
    return psnr, float(structural_similarity(clean, degraded, data_range=255))
