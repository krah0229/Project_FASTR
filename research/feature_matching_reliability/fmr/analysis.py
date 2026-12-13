"""Turn raw trial rows into the study's tables.

Confidence intervals use a *cluster* bootstrap over source images. Trials that
share a source image are not independent (same texture, same difficulty), so
resampling individual trials would give intervals that are too narrow.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

CELL = ["method", "degradation", "severity"]


def success_curves(
    df: pd.DataFrame, n_boot: int = config.N_BOOTSTRAP, seed: int = config.DEFAULT_SEED
) -> pd.DataFrame:
    """Success rate per (method, degradation, severity) with 95% cluster-bootstrap CI.

    Every image gets equal weight. Columns: method, degradation, severity,
    mean, lo, hi. The clean condition appears as degradation "none", severity 0.
    """
    rng = np.random.default_rng([seed, config.STREAM_FIGURE])
    per_image = df.groupby(CELL + ["image_idx"])["success"].mean().unstack("image_idx")
    mat = per_image.to_numpy(dtype=float)  # (cells, images)
    if np.isnan(mat).any():
        raise ValueError("every (method, degradation, severity) cell needs trials for every image")
    n_img = mat.shape[1]
    idx = rng.integers(0, n_img, size=(n_boot, n_img))
    boot = mat[:, idx].mean(axis=2)  # (cells, n_boot)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=1)
    out = per_image.index.to_frame(index=False)
    out["mean"] = mat.mean(axis=1)
    out["lo"] = lo
    out["hi"] = hi
    return out


def _first_crossing(x: np.ndarray, y: np.ndarray, level: float) -> float:
    """x where y first drops below level (linear interpolation); NaN if it never does."""
    below = np.flatnonzero(y < level)
    if below.size == 0:
        return float("nan")
    i = int(below[0])
    if i == 0:
        return 0.0
    return float(x[i - 1] + (y[i - 1] - level) / (y[i - 1] - y[i]) * (x[i] - x[i - 1]))


def breakdown_severity(curves: pd.DataFrame, level: float = config.BREAKDOWN_LEVEL) -> pd.DataFrame:
    """Severity at which each method's success rate first falls below `level`.

    NaN means the method stayed above `level` over the whole tested range.
    """
    clean = curves[curves["degradation"] == "none"].set_index("method")["mean"]
    rows = []
    for (method, deg), g in curves[curves["degradation"] != "none"].groupby(["method", "degradation"]):
        g = g.sort_values("severity")
        x = np.concatenate([[0.0], g["severity"].to_numpy(float)])
        y = np.concatenate([[float(clean[method])], g["mean"].to_numpy(float)])
        rows.append({"method": method, "degradation": deg, "breakdown": _first_crossing(x, y, level)})
    return pd.DataFrame(rows)


def strength_table(df: pd.DataFrame) -> pd.DataFrame:
    """Measured degradation strength (PSNR, SSIM) next to the success rate.

    PSNR and SSIM do not depend on the method, so one row per trial is used.
    Success is averaged over methods and trials.
    """
    degraded = df[df["degradation"] != "none"]
    trial = degraded.drop_duplicates(["image_idx", "h_idx", "degradation", "severity"])
    strength = trial.groupby(["degradation", "severity"])[["psnr_db", "ssim"]].mean()
    success = degraded.groupby(["degradation", "severity"])["success"].mean().rename("success")
    return strength.join(success).reset_index()


def threshold_sensitivity(df: pd.DataFrame, thresholds=config.SENSITIVITY_PX) -> pd.DataFrame:
    """Overall success rate per method for several corner-error thresholds."""
    out = {}
    for t in thresholds:
        out[f"< {t:g} px"] = (df["corner_err_px"] < t).groupby(df["method"]).mean()
    return pd.DataFrame(out)


def runtime_table(df: pd.DataFrame) -> pd.DataFrame:
    """Median per-frame cost on clean frames (detect + describe + match + RANSAC)."""
    clean = df[df["degradation"] == "none"]
    return clean.groupby("method")[["runtime_ms", "n_kp_query"]].median()


def overall_table(df: pd.DataFrame) -> pd.DataFrame:
    """Success rate per method on clean frames and averaged over all degraded frames."""
    clean = df[df["degradation"] == "none"].groupby("method")["success"].mean()
    degraded = df[df["degradation"] != "none"].groupby("method")["success"].mean()
    return pd.DataFrame({"clean": clean, "degraded": degraded})
