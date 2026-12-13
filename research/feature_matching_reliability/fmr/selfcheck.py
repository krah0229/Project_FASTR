"""Can a matching pipeline tell when it is wrong, without ground truth?

A *monitor* maps the label-free diagnostics of one match attempt to a failure
score. A monitor is useful if it ranks wrong results above correct ones, which
is exactly what selective prediction measures: if the system keeps only its
most trusted results, how often are the kept results still wrong?

Protocol
  * One model per method (feature distributions differ between detectors).
  * Leave-images-out cross-validation: no source image appears in both the
    training and the test fold, so a monitor cannot memorise image content.
  * Baselines need no training: inlier count and inlier ratio.
  * Feature-group ablation: matching statistics only, then + spatial spread
    of the inliers, then + fit quality of the estimate, then + plausibility of
    the estimated motion. The last group encodes a PRIOR on how far the camera
    can move, so it is kept separate to show how much of the gain depends on it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config

MATCHING = ("log_kp_min", "log_good", "good_frac", "log_inliers", "inlier_ratio")
SPATIAL = ("grid_coverage", "hull_area_frac")
FIT = ("median_residual", "h_ok")  # how well the inliers agree with the estimate
PLAUSIBILITY = ("log_area_ratio", "quad_convex")  # is the implied motion believable?

# name -> (kind, features). Kind "score" is a training-free baseline whose
# failure score is the negated feature value.
MONITORS = {
    "inlier count": ("score", "log_inliers"),
    "inlier ratio": ("score", "inlier_ratio"),
    "logistic: matching": ("logistic", MATCHING),
    "logistic: + spatial": ("logistic", MATCHING + SPATIAL),
    "logistic: + fit": ("logistic", MATCHING + SPATIAL + FIT),
    "logistic: all": ("logistic", MATCHING + SPATIAL + FIT + PLAUSIBILITY),
    "boosting: all": ("boosting", MATCHING + SPATIAL + FIT + PLAUSIBILITY),
}
PROBABILISTIC = tuple(n for n, (kind, _) in MONITORS.items() if kind != "score")


def _make_model(kind: str, seed: int):
    if kind == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    if kind == "boosting":
        return HistGradientBoostingClassifier(
            max_depth=3, max_iter=150, learning_rate=0.1, early_stopping=False, random_state=seed
        )
    raise ValueError(f"Unknown model kind: {kind!r}")


def out_of_fold_failure_prob(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray, kind: str, n_splits: int, seed: int
) -> np.ndarray:
    """Failure probability for every row, from models that never saw its image."""
    p = np.empty(len(y), dtype=float)
    for train, test in GroupKFold(n_splits=n_splits).split(X, y, groups):
        if len(np.unique(y[train])) < 2:  # degenerate fold: fall back to the base rate
            p[test] = float(y[train].mean())
            continue
        model = _make_model(kind, seed).fit(X[train], y[train])
        p[test] = model.predict_proba(X[test])[:, 1]
    return p


# --- metrics ---------------------------------------------------------------
def auroc(y_fail: np.ndarray, score: np.ndarray) -> float:
    """Probability that a random failure gets a higher score than a random success."""
    if len(np.unique(y_fail)) < 2:
        return float("nan")
    return float(roc_auc_score(y_fail, score))


def expected_calibration_error(y_fail: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    ids = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = ids == b
        if m.any():
            ece += float(m.mean()) * abs(float(y_fail[m].mean()) - float(p[m].mean()))
    return float(ece)


def risk_coverage(y_fail: np.ndarray, score: np.ndarray, seed: int = 0):
    """Selective-prediction curve.

    Keep the k most trusted results (lowest failure score) for k = 1..n.
    Returns (coverage, risk) where risk is the error rate among the kept
    results. Ties are broken with a seeded random order, never by row order.
    """
    n = len(y_fail)
    tiebreak = np.random.default_rng(seed).random(n)
    order = np.lexsort((tiebreak, score))
    k = np.arange(1, n + 1)
    return k / n, np.cumsum(y_fail[order]) / k


def aurc(y_fail: np.ndarray, score: np.ndarray) -> float:
    """Area under the risk-coverage curve (lower is better; random = base failure rate)."""
    return float(risk_coverage(y_fail, score)[1].mean())


def failure_pass_rate(y_fail: np.ndarray, score: np.ndarray, retention: float = config.RETENTION) -> float:
    """Fraction of WRONG results accepted when the threshold keeps `retention` of the correct ones."""
    ok, bad = score[y_fail == 0], score[y_fail == 1]
    if len(ok) == 0 or len(bad) == 0:
        return float("nan")
    return float(np.mean(bad <= np.quantile(ok, retention)))


def risk_at_coverage(y_fail: np.ndarray, score: np.ndarray, coverage: float) -> float:
    cov, risk = risk_coverage(y_fail, score)
    k = int(np.ceil(coverage * len(y_fail)))
    return float(risk[max(k, 1) - 1])


# --- study -----------------------------------------------------------------
def evaluate(
    df: pd.DataFrame, seed: int = config.DEFAULT_SEED, n_splits: int = config.CV_FOLDS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate every monitor for every method.

    Returns (table, scores). `table` has one row per (method, monitor).
    `scores` has one row per (method, monitor, trial) for plotting.
    """
    rows, scores = [], []
    for method, sub in df.groupby("method", sort=False):
        sub = sub.reset_index(drop=True)
        y = (~sub["success"].to_numpy(bool)).astype(int)  # 1 = the homography was wrong
        groups = sub["image_idx"].to_numpy()
        folds = min(n_splits, len(np.unique(groups)))
        if folds < 2:
            raise ValueError("Need at least 2 source images for leave-images-out validation")
        for name, (kind, feats) in MONITORS.items():
            if kind == "score":
                score = -sub[feats].to_numpy(float)
            else:
                score = out_of_fold_failure_prob(
                    sub[list(feats)].to_numpy(float), y, groups, kind, folds, seed
                )
            probabilistic = name in PROBABILISTIC
            row = {
                "method": method,
                "monitor": name,
                "auroc": auroc(y, score),
                "aurc": aurc(y, score),
                "wrong_pass@95": failure_pass_rate(y, score),
                "brier": float(np.mean((score - y) ** 2)) if probabilistic else float("nan"),
                "ece": expected_calibration_error(y, score) if probabilistic else float("nan"),
                "base_failure_rate": float(y.mean()),
            }
            for c in config.COVERAGE_LEVELS:
                row[f"risk@{int(round(c * 100))}"] = risk_at_coverage(y, score, c)
            rows.append(row)
            scores.append(pd.DataFrame({"method": method, "monitor": name, "y_fail": y, "score": score}))
    return pd.DataFrame(rows), pd.concat(scores, ignore_index=True)


def rule_of_thumb(df: pd.DataFrame, min_inliers: int = config.RULE_MIN_INLIERS) -> pd.DataFrame:
    """The common accept/reject rule: trust a homography if it has >= min_inliers inliers.

    silent_failure_rate: fraction of ACCEPTED results that are wrong.
    false_alarm_rate:    fraction of CORRECT results that were rejected.
    """
    rows = []
    for method, sub in df.groupby("method", sort=False):
        accepted = sub["n_inliers"].to_numpy() >= min_inliers
        wrong = ~sub["success"].to_numpy(bool)
        rows.append(
            {
                "method": method,
                "accept_rate": float(accepted.mean()),
                "silent_failure_rate": float((wrong & accepted).sum() / max(1, accepted.sum())),
                "false_alarm_rate": float((~wrong & ~accepted).sum() / max(1, (~wrong).sum())),
            }
        )
    return pd.DataFrame(rows)


def matched_operating_points(df: pd.DataFrame, scores: pd.DataFrame,
                             min_inliers: int = config.RULE_MIN_INLIERS) -> pd.DataFrame:
    """Rule of thumb vs learned monitors, compared at the rule's own operating point.

    The rule keeps some share of the correct results (retention). Each learned
    monitor is then set to keep the same share, and we count how many WRONG
    results each one lets through. Lower is better.
    """
    rows = []
    for method, sub in df.groupby("method", sort=False):
        accepted = sub["n_inliers"].to_numpy() >= min_inliers
        wrong = ~sub["success"].to_numpy(bool)
        retention = float((~wrong & accepted).sum() / max(1, (~wrong).sum()))
        row = {"method": method, "retention": retention,
               "rule: wrong pass": float((wrong & accepted).sum() / max(1, wrong.sum()))}
        for name in ("logistic: all", "boosting: all"):
            s = scores[(scores["method"] == method) & (scores["monitor"] == name)]
            row[f"{name}: wrong pass"] = failure_pass_rate(
                s["y_fail"].to_numpy(), s["score"].to_numpy(), retention
            )
        rows.append(row)
    return pd.DataFrame(rows)
