"""Image loading. Offline by default (scikit-image sample images)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from . import config

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# An image spec is a picklable (kind, name) tuple: ("skimage", "astronaut")
# or ("file", "C:/path/to/photo.jpg").
ImageSpec = tuple


def _to_gray_u8(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.dtype == bool:
        arr = arr.astype(np.uint8) * 255
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 3:
        arr = arr[..., :3]  # drop alpha if present
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    return np.ascontiguousarray(arr)


def _resize_max_side(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = max_side / float(max(h, w))
    if abs(scale - 1.0) < 1e-9:
        return img
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    new_size = (max(8, int(round(w * scale))), max(8, int(round(h * scale))))
    return cv2.resize(img, new_size, interpolation=interp)


def load_image(spec: ImageSpec, max_side: int = config.MAX_SIDE) -> np.ndarray:
    """Load an image spec as a grayscale uint8 array."""
    kind, name = spec
    if kind == "skimage":
        from skimage import data  # imported lazily: only needed for the built-in set

        arr = getattr(data, name)()
    elif kind == "file":
        # np.fromfile + imdecode also works for non-ASCII Windows paths.
        buf = np.fromfile(name, dtype=np.uint8)
        arr = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        if arr is None:
            raise ValueError(f"Could not decode image file: {name}")
    else:
        raise ValueError(f"Unknown image kind: {kind!r}")
    return _resize_max_side(_to_gray_u8(arr), max_side)


def image_name(spec: ImageSpec) -> str:
    kind, name = spec
    return name if kind == "skimage" else Path(name).stem


def list_image_specs(images_dir: str | None = None, quick: bool = False) -> list[ImageSpec]:
    """Return the image specs for a run."""
    if images_dir:
        folder = Path(images_dir)
        if not folder.is_dir():
            raise FileNotFoundError(f"--images-dir is not a folder: {folder}")
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if len(files) < 2:
            raise ValueError(f"Need at least 2 images in {folder}, found {len(files)}")
        specs = [("file", str(p)) for p in files]
        if quick:
            specs = specs[:3]
        return specs
    names = config.QUICK_IMAGES if quick else config.DEFAULT_IMAGES
    return [("skimage", n) for n in names]
