import numpy as np
import pandas as pd
import pytest

from fmr import analysis, config, diagnostics, selfcheck


def test_feature_groups_partition_the_diagnostics():
    union = selfcheck.MATCHING + selfcheck.SPATIAL + selfcheck.FIT + selfcheck.PLAUSIBILITY
    assert sorted(union) == sorted(diagnostics.FEATURES)
    assert len(set(union)) == len(union)


def test_first_crossing_interpolates_linearly():
    x = np.array([0.0, 1.0, 2.0, 3.0])
    y = np.array([1.0, 0.8, 0.2, 0.0])
    assert analysis._first_crossing(x, y, 0.5) == pytest.approx(1.5)
    assert np.isnan(analysis._first_crossing(x, np.array([1.0, 0.9, 0.8, 0.7]), 0.5))
    assert analysis._first_crossing(x, np.array([0.1, 0.1, 0.1, 0.1]), 0.5) == 0.0


def _toy_trials(n_images=6, n_h=4, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_images):
        for j in range(n_h):
            for deg, sev in [("none", 0)] + [("gaussian_noise", s) for s in (1, 2, 3)]:
                p = 1.0 - 0.3 * sev
                rows.append({"method": "SIFT", "degradation": deg, "severity": sev, "image_idx": i,
                             "h_idx": j, "success": bool(rng.random() < p)})
    return pd.DataFrame(rows)


def test_success_curves_have_ordered_confidence_intervals():
    curves = analysis.success_curves(_toy_trials(), n_boot=300, seed=1)
    assert (curves["lo"] <= curves["mean"] + 1e-12).all() and (curves["mean"] <= curves["hi"] + 1e-12).all()
    assert curves[curves["degradation"] == "none"]["mean"].iloc[0] > 0.9


def test_success_curves_are_reproducible():
    a = analysis.success_curves(_toy_trials(), n_boot=200, seed=5)
    b = analysis.success_curves(_toy_trials(), n_boot=200, seed=5)
    pd.testing.assert_frame_equal(a, b)


def _synthetic_monitor_data(n_images=6, per_image=120, seed=0):
    """Failures are driven by log_inliers, so a good monitor must find them."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_images):
        li = rng.uniform(0.0, 5.0, per_image)
        fail = (li + rng.normal(0, 0.4, per_image)) < 2.5
        for k in range(per_image):
            row = {f: float(rng.normal()) for f in diagnostics.FEATURES}
            row.update({"method": "SIFT", "image_idx": i, "log_inliers": float(li[k]),
                        "n_inliers": int(np.expm1(li[k])), "success": bool(not fail[k])})
            rows.append(row)
    return pd.DataFrame(rows)


def test_monitors_find_planted_failures():
    table, scores = selfcheck.evaluate(_synthetic_monitor_data(), seed=0, n_splits=3)
    t = table.set_index("monitor")
    assert t.loc["inlier count", "auroc"] > 0.9
    assert t.loc["logistic: all", "auroc"] > 0.9
    assert t.loc["inlier count", "aurc"] < t.loc["inlier count", "base_failure_rate"]
    assert len(scores) == len(selfcheck.MONITORS) * len(_synthetic_monitor_data())


def test_cross_validation_never_shares_an_image_between_train_and_test(monkeypatch):
    seen = []
    real = selfcheck.GroupKFold

    class Spy(real):
        def split(self, X, y, groups):
            for tr, te in super().split(X, y, groups):
                seen.append((set(groups[tr]), set(groups[te])))
                yield tr, te

    monkeypatch.setattr(selfcheck, "GroupKFold", Spy)
    selfcheck.evaluate(_synthetic_monitor_data(), n_splits=3)
    assert seen and all(not (a & b) for a, b in seen)


def test_degenerate_single_class_data_does_not_crash():
    df = _synthetic_monitor_data()
    df["success"] = True
    table, _ = selfcheck.evaluate(df, n_splits=3)
    assert table["auroc"].isna().all()


def test_risk_coverage_is_bounded_and_ends_at_the_base_rate():
    y = np.array([0, 0, 1, 0, 1, 1, 0, 0])
    score = np.array([0.1, 0.2, 0.9, 0.3, 0.8, 0.7, 0.15, 0.25])
    cov, risk = selfcheck.risk_coverage(y, score)
    assert cov[-1] == 1.0 and risk[-1] == pytest.approx(y.mean())
    assert selfcheck.risk_at_coverage(y, score, 0.5) == 0.0  # the 4 most trusted are all correct
    assert selfcheck.aurc(y, score) < y.mean()


def test_ties_are_not_broken_by_row_order():
    y = np.array([1] * 50 + [0] * 50)
    score = np.zeros(100)  # a useless monitor: every score tied
    assert selfcheck.aurc(y, score) == pytest.approx(0.5, abs=0.08)


def test_expected_calibration_error():
    y = np.array([0, 1] * 500)
    assert selfcheck.expected_calibration_error(y, np.full(1000, 0.5)) == pytest.approx(0.0, abs=1e-9)
    assert selfcheck.expected_calibration_error(y, np.full(1000, 0.0)) == pytest.approx(0.5)


def test_rule_of_thumb_counts_silent_failures():
    df = pd.DataFrame({"method": ["A"] * 4, "n_inliers": [30, 30, 5, 5],
                       "success": [True, False, False, True]})
    r = selfcheck.rule_of_thumb(df, min_inliers=config.RULE_MIN_INLIERS).iloc[0]
    assert r["accept_rate"] == 0.5
    assert r["silent_failure_rate"] == 0.5  # one of the two accepted results is wrong
    assert r["false_alarm_rate"] == 0.5  # one of the two correct results was rejected


def test_failure_pass_rate_extremes():
    y = np.array([0] * 50 + [1] * 50)
    perfect = y.astype(float)  # wrong results score strictly higher than correct ones
    useless = np.zeros(100)
    assert selfcheck.failure_pass_rate(y, perfect, 0.95) == 0.0
    assert selfcheck.failure_pass_rate(y, useless, 0.95) == 1.0
    assert np.isnan(selfcheck.failure_pass_rate(np.zeros(10, int), np.arange(10.0)))


def test_matched_operating_point_compares_at_the_rules_retention():
    df = _synthetic_monitor_data()
    _, scores = selfcheck.evaluate(df, n_splits=3)
    m = selfcheck.matched_operating_points(df, scores).iloc[0]
    assert 0.0 <= m["retention"] <= 1.0
    assert 0.0 <= m["logistic: all: wrong pass"] <= 1.0
