"""Command line interface.

    python -m fmr run      [--quick] [--workers N] [--images-dir DIR]
    python -m fmr analyze
    python -m fmr all      (run, then analyze)
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import __version__, analysis, config, dataset, experiment, plots, report, selfcheck

TRIALS = "trials.csv.gz"
META = "run_metadata.json"
SUMMARY = "summary.md"


def _versions() -> dict:
    import skimage
    import sklearn

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "scikit-image": skimage.__version__,
        "fmr": __version__,
    }


def cmd_run(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    specs = dataset.list_image_specs(args.images_dir, quick=args.quick)
    n_h = args.homographies or (config.QUICK_HOMOGRAPHIES if args.quick else config.N_HOMOGRAPHIES)
    print(f"Running {len(specs)} images x {n_h} homographies, seed {args.seed}, workers {args.workers}")
    t0 = time.time()
    df = experiment.run_experiment(specs, n_homographies=n_h, seed=args.seed, workers=args.workers)
    elapsed = time.time() - t0
    df.to_csv(out / TRIALS, index=False, compression={"method": "gzip", "mtime": 0})
    meta = {
        "seed": args.seed,
        "workers": args.workers,
        "quick": bool(args.quick),
        "images": sorted(df["image"].unique().tolist()),
        "homographies_per_image": n_h,
        "n_trials": int(len(df)),
        "elapsed_seconds": round(elapsed, 1),
        "versions": _versions(),
        "config": {k: getattr(config, k) for k in dir(config) if k.isupper()},
    }
    (out / META).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote {out / TRIALS} ({len(df)} trials, {elapsed:.0f} s)")
    return 0


def cmd_analyze(args) -> int:
    res = Path(args.results)
    trials = res / TRIALS
    if not trials.exists():
        raise SystemExit(f"{trials} not found. Run:  python -m fmr run")
    df = pd.read_csv(trials)
    meta_path = res / META
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    seed = int(meta.get("seed", config.DEFAULT_SEED))

    curves = analysis.success_curves(df, n_boot=args.bootstrap, seed=seed)
    breakdown = analysis.breakdown_severity(curves)
    strength = analysis.strength_table(df)
    sens = analysis.threshold_sensitivity(df)
    runtime = analysis.runtime_table(df)
    overall = analysis.overall_table(df)
    sc_table, sc_scores = selfcheck.evaluate(df, seed=seed)
    rule = selfcheck.rule_of_thumb(df)
    matched = selfcheck.matched_operating_points(df, sc_scores)

    fig_dir = res / "figures"
    made = [
        plots.plot_success_curves(curves, fig_dir / "success_vs_severity.png"),
        plots.plot_breakdown_heatmap(breakdown, fig_dir / "breakdown_heatmap.png"),
        plots.plot_strength(strength, fig_dir / "quality_vs_success.png"),
        plots.plot_selfcheck(sc_scores, fig_dir / "selfcheck.png"),
    ]
    text = report.build_summary(df, meta, breakdown, strength, sens, runtime, overall, sc_table, rule, matched)
    (res / SUMMARY).write_text(text, encoding="utf-8")
    for p in made + [res / SUMMARY]:
        print(f"Wrote {p}")
    return 0


def _add_run_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--quick", action="store_true", help="3 images x 2 homographies (smoke test)")
    p.add_argument("--images-dir", help="folder of your own images instead of the built-in set")
    p.add_argument("--homographies", type=int, help="random homographies per image")
    p.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    p.add_argument("--workers", type=int, default=1, help="worker processes (results do not depend on it)")
    p.add_argument("--out", default="results", help="output folder")


def _add_analyze_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--bootstrap", type=int, default=config.N_BOOTSTRAP, help="bootstrap resamples")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m fmr", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run", help="run the experiment and save raw trials")
    _add_run_args(p_run)
    p_an = sub.add_parser("analyze", help="tables, figures and summary from saved trials")
    p_an.add_argument("--results", default="results", help="folder holding trials.csv.gz")
    _add_analyze_args(p_an)
    p_all = sub.add_parser("all", help="run, then analyze")
    _add_run_args(p_all)
    _add_analyze_args(p_all)
    args = parser.parse_args(argv)

    if args.command == "run":
        return cmd_run(args)
    if args.command == "analyze":
        return cmd_analyze(args)
    args.results = args.out
    return cmd_run(args) or cmd_analyze(args)
