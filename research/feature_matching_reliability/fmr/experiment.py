"""Run the full factorial experiment and return one row per trial.

Design (paired, so methods are compared on identical inputs):
  for each image and each random ground-truth homography H
    reference = clean image; query = warp(image, H), then degraded
    for each degradation x severity (plus a clean query)
      for each method -> estimate H, measure corner error, record diagnostics

Every random draw is keyed by (seed, stream, ids...), so the result is
independent of loop order and of the number of worker processes.
"""

from __future__ import annotations

import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd

from . import config, dataset, degradations, diagnostics, geometry, matching


@dataclass(frozen=True)
class Task:
    seed: int
    image_idx: int
    image_spec: tuple
    h_idx: int
    methods: tuple
    degs: tuple
    severities: tuple


def run_task(task: Task) -> list[dict]:
    """All trials for one (image, homography) pair."""
    cv2.setNumThreads(1)  # single-thread timing, identical in every process
    img = dataset.load_image(task.image_spec)
    h, w = img.shape
    rng_h = np.random.default_rng([task.seed, config.STREAM_HOMOGRAPHY, task.image_idx, task.h_idx])
    H_true = geometry.sample_homography(rng_h, w, h)
    warped = geometry.warp(img, H_true)
    name = dataset.image_name(task.image_spec)

    reference = {m: matching.describe(m, img) for m in task.methods}  # offline map/template

    conditions = [("none", 0)] + [(d, s) for d in task.degs for s in task.severities]
    rows: list[dict] = []
    for deg, sev in conditions:
        if sev == 0:
            query = warped
        else:
            deg_idx = config.DEGRADATIONS.index(deg)
            rng = np.random.default_rng(
                [task.seed, config.STREAM_DEGRADATION, task.image_idx, task.h_idx, deg_idx, sev]
            )
            query = degradations.apply(warped, deg, sev, rng)
        # Degradation strength vs the clean warped frame, shared by all methods.
        psnr_db, ssim = degradations.strength(warped, query)
        for m in task.methods:
            res = matching.match_to_reference(m, reference[m], query)
            err = geometry.corner_error(res.H, H_true, w, h)
            row = {
                "image": name,
                "image_idx": task.image_idx,
                "h_idx": task.h_idx,
                "method": m,
                "degradation": deg,
                "severity": sev,
                "success": bool(err < config.SUCCESS_PX),
                "corner_err_px": err,
                "runtime_ms": res.runtime_ms,
                "psnr_db": psnr_db,
                "ssim": ssim,
                "n_kp_query": res.n_kp_query,
                "n_good": res.n_good,
                "n_inliers": res.n_inliers,
            }
            row.update(diagnostics.compute(res, w, h))
            rows.append(row)
    return rows


def run_experiment(
    image_specs: list,
    n_homographies: int = config.N_HOMOGRAPHIES,
    seed: int = config.DEFAULT_SEED,
    workers: int = 1,
    methods: tuple = config.METHODS,
    degs: tuple = config.DEGRADATIONS,
    severities: tuple = config.SEVERITIES,
    progress: bool = True,
) -> pd.DataFrame:
    tasks = [
        Task(seed, i, spec, j, tuple(methods), tuple(degs), tuple(severities))
        for i, spec in enumerate(image_specs)
        for j in range(n_homographies)
    ]
    rows: list[dict] = []
    t0 = time.perf_counter()

    def report(done: int) -> None:
        if progress:
            elapsed = time.perf_counter() - t0
            eta = elapsed / done * (len(tasks) - done)
            sys.stdout.write(
                f"\r  task {done}/{len(tasks)}  elapsed {elapsed:5.0f}s  eta {eta:5.0f}s   "
            )
            sys.stdout.flush()

    if workers <= 1:
        for k, task in enumerate(tasks, 1):
            rows.extend(run_task(task))
            report(k)
    else:
        # "spawn" behaves identically on Windows, macOS and Linux.
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
            for k, task_rows in enumerate(pool.map(run_task, tasks), 1):
                rows.extend(task_rows)
                report(k)
    if progress:
        sys.stdout.write("\n")

    df = pd.DataFrame(rows)
    return df.sort_values(
        ["image_idx", "h_idx", "degradation", "severity", "method"], kind="stable"
    ).reset_index(drop=True)
