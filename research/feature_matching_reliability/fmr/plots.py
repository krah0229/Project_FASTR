"""Publication-style figures. Matplotlib only, headless (Agg) backend."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed; works the same on Windows, Linux, CI
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from . import config, selfcheck  # noqa: E402

# Okabe-Ito colour-blind-safe palette.
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
# The ablation rows live in the table; the figure shows the story, not every variant.
PLOT_MONITORS = ("inlier count", "inlier ratio", "logistic: matching", "logistic: all", "boosting: all")
DEG_LABELS = {
    "gaussian_noise": "Gaussian noise",
    "gaussian_blur": "Gaussian blur",
    "motion_blur": "Motion blur",
    "low_light": "Low light",
    "jpeg": "JPEG compression",
    "illumination_gradient": "Illumination gradient",
}


def _ordered(values, reference) -> list:
    present = set(values)
    return [v for v in reference if v in present]


def _save(fig, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_success_curves(curves: pd.DataFrame, path) -> Path:
    methods = _ordered(curves["method"].unique(), config.METHODS)
    degs = _ordered(curves["degradation"].unique(), config.DEGRADATIONS)
    ncols = 3
    nrows = int(np.ceil(len(degs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3.6 * nrows), sharey=True, squeeze=False)
    for ax, deg in zip(axes.flat, degs):
        for k, m in enumerate(methods):
            clean = curves[(curves["method"] == m) & (curves["degradation"] == "none")].iloc[0]
            g = curves[(curves["method"] == m) & (curves["degradation"] == deg)].sort_values("severity")
            x = np.concatenate([[0], g["severity"].to_numpy()])
            y = np.concatenate([[clean["mean"]], g["mean"].to_numpy()])
            lo = np.concatenate([[clean["lo"]], g["lo"].to_numpy()])
            hi = np.concatenate([[clean["hi"]], g["hi"].to_numpy()])
            ax.plot(x, y, marker="o", ms=4, lw=1.8, color=PALETTE[k], label=m)
            ax.fill_between(x, lo, hi, color=PALETTE[k], alpha=0.15, lw=0)
        ax.set_title(DEG_LABELS.get(deg, deg))
        ax.set_ylim(-0.02, 1.02)
        ax.set_xticks(range(0, 6))
        ax.grid(alpha=0.3)
    for ax in axes.flat[len(degs):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("Severity (0 = clean)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Success rate")
    axes.flat[0].legend(loc="lower left", frameon=False)
    fig.suptitle("Homography success rate vs degradation severity (95% cluster-bootstrap CI)")
    fig.tight_layout()
    return _save(fig, path)


def plot_breakdown_heatmap(breakdown: pd.DataFrame, path) -> Path:
    methods = _ordered(breakdown["method"].unique(), config.METHODS)
    degs = _ordered(breakdown["degradation"].unique(), config.DEGRADATIONS)
    grid = breakdown.pivot(index="method", columns="degradation", values="breakdown").loc[methods, degs]
    values = grid.to_numpy(float)
    shown = np.where(np.isnan(values), 5.0, values)  # never broke down: top of the scale
    fig, ax = plt.subplots(figsize=(1.6 * len(degs) + 1.5, 0.8 * len(methods) + 1.8))
    im = ax.imshow(shown, cmap="RdYlGn", vmin=0, vmax=5, aspect="auto")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            text = ">5" if np.isnan(values[i, j]) else f"{values[i, j]:.1f}"
            ax.text(j, i, text, ha="center", va="center", fontsize=11)
    ax.set_xticks(range(len(degs)), [DEG_LABELS.get(d, d) for d in degs], rotation=30, ha="right")
    ax.set_yticks(range(len(methods)), methods)
    ax.set_title(f"Breakdown severity (success rate first below {config.BREAKDOWN_LEVEL:.0%})")
    fig.colorbar(im, ax=ax, label="Severity (higher = more robust)")
    fig.tight_layout()
    return _save(fig, path)


def plot_strength(table: pd.DataFrame, path) -> Path:
    degs = _ordered(table["degradation"].unique(), config.DEGRADATIONS)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for k, deg in enumerate(degs):
        g = table[table["degradation"] == deg].sort_values("severity")
        for ax, col in zip(axes, ("psnr_db", "ssim")):
            ax.plot(g[col], g["success"], marker="o", ms=4, lw=1.6, color=PALETTE[k % 6],
                    label=DEG_LABELS.get(deg, deg))
    axes[0].set_xlabel("PSNR vs clean frame (dB)")
    axes[1].set_xlabel("SSIM vs clean frame")
    axes[0].set_ylabel("Success rate (mean over methods)")
    for ax in axes:
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.3)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Equal image-quality score, very different outcome: PSNR/SSIM do not predict failure")
    fig.tight_layout()
    return _save(fig, path)


def plot_selfcheck(scores: pd.DataFrame, path) -> Path:
    methods = _ordered(scores["method"].unique(), config.METHODS)
    monitors = list(PLOT_MONITORS)
    colour = {m: PALETTE[i] for i, m in enumerate(monitors)}
    fig, axes = plt.subplots(len(methods), 3, figsize=(14, 3.7 * len(methods)), squeeze=False)
    for r, method in enumerate(methods):
        sub = scores[scores["method"] == method]
        base = float(sub[sub["monitor"] == monitors[0]]["y_fail"].mean())
        ax_roc, ax_rc, ax_rel = axes[r]
        for name in monitors:
            s = sub[sub["monitor"] == name]
            y, sc = s["y_fail"].to_numpy(), s["score"].to_numpy()
            if len(np.unique(y)) < 2:
                continue
            fpr, tpr, _ = roc_curve(y, sc)
            ax_roc.plot(fpr, tpr, color=colour[name], lw=1.6, label=name)
            cov, risk = selfcheck.risk_coverage(y, sc)
            keep = cov >= 0.02  # the first few results make the curve meaninglessly jumpy
            ax_rc.plot(cov[keep], risk[keep], color=colour[name], lw=1.6)
            if name in ("logistic: all", "boosting: all"):
                edges = np.linspace(0, 1, 11)
                ids = np.clip(np.digitize(sc, edges[1:-1]), 0, 9)
                px = [sc[ids == b].mean() for b in range(10) if (ids == b).any()]
                py = [y[ids == b].mean() for b in range(10) if (ids == b).any()]
                ax_rel.plot(px, py, marker="o", ms=4, color=colour[name], lw=1.6, label=name)
        ax_roc.plot([0, 1], [0, 1], "k:", lw=1)
        ax_rc.axhline(base, color="k", ls=":", lw=1)
        ax_rel.plot([0, 1], [0, 1], "k:", lw=1)
        ax_roc.set_ylabel(f"{method}\ntrue positive rate")
        ax_rc.set_ylabel("Error rate of kept results")
        ax_rel.set_ylabel("Observed failure frequency")
        if r == 0:
            ax_roc.set_title("ROC: detecting a wrong homography")
            ax_rc.set_title("Risk-coverage (lower is better)")
            ax_rel.set_title("Calibration of the learned monitors")
            ax_roc.legend(frameon=False, fontsize=7, loc="lower right")
            ax_rel.legend(frameon=False, fontsize=8, loc="upper left")
        if r == len(methods) - 1:
            ax_roc.set_xlabel("False positive rate")
            ax_rc.set_xlabel("Coverage (fraction of results kept)")
            ax_rel.set_xlabel("Predicted failure probability")
        for ax in (ax_roc, ax_rc, ax_rel):
            ax.grid(alpha=0.3)
    fig.tight_layout()
    return _save(fig, path)
