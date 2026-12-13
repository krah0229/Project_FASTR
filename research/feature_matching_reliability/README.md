# Feature Matching Reliability

**When does classical feature matching fail under sensor degradation, and can the pipeline tell that it has failed?**

Feature matching is the front end of visual odometry, visual servoing, marker-free AR and inspection systems.
Benchmarks usually report how *accurate* a matcher is on clean images. A deployed robot needs two further answers:
*which* real-world degradations break it, and whether it can *know* its estimate is wrong without ground truth.
This study measures both, on a controlled benchmark where the ground truth is known exactly.

## What this study contributes

1. **A calibrated robustness benchmark.** SIFT, ORB, AKAZE and BRISK (OpenCV defaults, equal keypoint budget)
   are stressed with six sensor-motivated degradations at five severities. Every result carries a 95% cluster
   bootstrap confidence interval over source images.
2. **A check on the common shortcut of using PSNR/SSIM as "how bad is this image".** Measured image quality is
   reported next to the outcome, and it does not predict failure across degradation types.
3. **An introspection study.** Label-free diagnostics of a single match attempt are used to predict whether the
   estimated homography is wrong. Monitors are compared against the usual "at least N inliers" rule with
   selective-prediction metrics, leave-images-out cross-validation, and a feature-group ablation that shows
   where the signal comes from.

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest                       # 58 tests, about 15 s
.\.venv\Scripts\python.exe -m fmr all --quick --out results_quick   # smoke test, about 30 s
.\.venv\Scripts\python.exe -m fmr all --workers 4          # full study, about 5 to 10 min
```

Outputs land in `results/`: `trials.csv.gz` (every trial), `run_metadata.json` (seed, versions, every constant),
`summary.md` (all tables) and `figures/`. To use your own photos instead of the built-in set:
`python -m fmr run --images-dir path\to\folder`.

## Method

| Element | Choice |
|---|---|
| Images | 12 sample images that ship with scikit-image (portraits, everyday scenes, textures, astronomy, microscopy, a retina scan), resized to 512 px |
| Ground truth | Random homography per image (rotation up to 15 deg, scale 0.85 to 1.15, corner jitter up to 12%), kept convex with 60% to 150% area; 8 per image |
| Pair | Reference = clean image, query = warped image, then degraded. Paired design: all methods see identical inputs |
| Methods | SIFT, ORB, AKAZE, BRISK; top 2000 keypoints; ratio test 0.75; RANSAC homography, 3 px threshold |
| Success | Mean corner error below 3 px (HPatches-style). Sensitivity to 1 and 5 px is reported |
| Statistics | 95% bootstrap CI that resamples whole images, because trials from one image are not independent |

| Degradation | Real-world cause | Severities 1 to 5 |
|---|---|---|
| Gaussian noise | high gain, long cable, EMI | sigma 5, 10, 20, 35, 55 |
| Gaussian blur | defocus, dirty lens | sigma 1, 2, 3, 4.5, 6.5 px |
| Motion blur | vibration, fast platform | kernel 5, 9, 15, 23, 31 px, random angle |
| Low light | short exposure, shot noise | exposure x 0.7, 0.45, 0.3, 0.2, 0.12 with Poisson noise |
| JPEG | bandwidth-limited video link | quality 40, 20, 10, 5, 2 |
| Illumination gradient | shadow, vignetting | darkest side attenuated 30% to 95% |

**Self-check protocol.** From each match attempt the pipeline computes 11 label-free diagnostics (keypoints,
matches, inliers, inlier ratio, spatial spread of inliers, median residual, and the plausibility of the implied
motion). `diagnostics.compute` receives only the match result and the image size, and a test enforces that it
can never see ground truth. Monitors are trained and evaluated with leave-images-out cross-validation, one model
per method. The feature-group ablation adds, in order: matching statistics, spatial spread, fit quality, and
**plausibility of the implied motion**, which encodes a prior on how far the camera can move.

## Results

Reference run: Python 3.13, OpenCV 4.14, seed 0, 11,904 trials. Your numbers should be close but are not
guaranteed bit-identical across OpenCV versions. Everything below is generated into `results/summary.md`.

![Success rate vs severity](results/figures/success_vs_severity.png)

![Breakdown severity](results/figures/breakdown_heatmap.png)

![Image quality vs success](results/figures/quality_vs_success.png)

![Self-check](results/figures/selfcheck.png)

### Findings

1. **Blur is the dominant failure mode; illumination ramps are harmless.** Success first drops below 50% at
   severity 1.6 to 3.1 for Gaussian and motion blur, but only at 3.5 to 4.8 for noise and JPEG. No method drops
   below 50% under the illumination gradient. SIFT is the most robust overall (100% clean, 65.9% across all
   degraded frames; ORB 47.8%, AKAZE 54.2%, BRISK 47.0%). With 12 source images the intervals are wide, so gaps
   among ORB, AKAZE and BRISK are mostly within noise.
2. **PSNR and SSIM do not predict failure.** At about 23 dB PSNR, severity-5 Gaussian blur succeeds 1.0% of the
   time, while severity-3 Gaussian noise (22.7 dB) succeeds 74.2%. Low light at 13.3 dB (63.8% success) is
   easier than noise at 14.4 dB (33.1%). Image-quality scores cannot stand in for degradation severity.
3. **"At least 15 inliers" is an unreliable safety check.** Among results it accepts, 13.1% (SIFT), 22.1%
   (AKAZE), 26.2% (BRISK) and 39.0% (ORB) are wrong: silent failures.
4. **A learned monitor detects wrong homographies better.** AUROC rises from 0.954 to 0.985 (SIFT), 0.871 to
   0.946 (ORB), 0.927 to 0.963 (AKAZE) and 0.949 to 0.977 (BRISK) over the inlier count alone, and the
   probabilities are well calibrated (expected calibration error 0.012 to 0.023). At the rule's own retention of
   correct results, wrong results let through drop from 29.8% to 13.5% for SIFT. For ORB it only drops from
   61.8% to 55.2% with logistic regression (42.7% with boosting): ORB remains hard to monitor.
5. **Where the signal comes from matters.** For SIFT, matching statistics, inlier spread and fit quality add
   nothing over the inlier count (AUROC 0.956 vs 0.954); the jump to 0.985 comes from the plausibility of the
   implied motion. For ORB and BRISK, the spatial spread of inliers helps most (ORB 0.843 to 0.923).

## Design decisions made along the way

Recorded here because they were made after seeing pilot output, and a reader should be able to judge them.

- **Low-light ladder re-spaced.** In a pilot on the same images (different seeds), the first draft's severity 1
  already broke ORB and BRISK, so the ladder had no mild end. The photon budget and exposure range were adjusted
  so severity 1 is mild and severity 5 is severe.
- **Selective-risk levels changed.** Risk at 80% and 90% coverage was identical for every monitor (it hit the
  floor set by the failure rate), so it carried no information. It was replaced by risk at 30% and 50%
  coverage and by `wrong_pass@95`.
- **OpenCV pinned below 5.** OpenCV 5 moved AKAZE and BRISK to the contrib package.

## Limitations

- Pairs are synthetic homographies of still images, so scenes are planar and degradations are simulated.
  Real sequences with real sensor degradation are the first thing to add.
- The plausibility prior matches how the benchmark samples motion. On a robot the prior would come from platform
  kinematics, so treat the 0.985 as the result for a well-specified prior, not a free lunch.
- A single success threshold (3 px) is used; the sensitivity table shows how the ranking moves at 1 and 5 px.
- Twelve source images give wide intervals. Use `--images-dir` with more images to tighten them.
- Only classical detectors are evaluated. The pipeline is method-agnostic, so SuperPoint with LightGlue is a
  drop-in extension.
- Timing is measured per frame on one thread; runs with several workers give valid relative, not absolute, costs.

## Repository layout

```
feature_matching_reliability/
  fmr/
    config.py          every experimental constant
    dataset.py         image loading (offline by default)
    geometry.py        random homographies, corner error
    degradations.py    six degradations x five severities, PSNR/SSIM
    matching.py        detector, descriptor, ratio test, RANSAC
    diagnostics.py     label-free features for the monitors
    experiment.py      factorial experiment, deterministic seeding
    analysis.py        bootstrap curves, breakdown severity, tables
    selfcheck.py       monitors, ablation, selective-prediction metrics
    plots.py, report.py, cli.py
  tests/               58 tests (geometry, degradations, matching, statistics, reproducibility)
  results/             trials, metadata, summary.md, figures
```

## Reproducibility

Every random draw is keyed by `(seed, stream, image, homography, degradation, severity)`, so results do not
depend on loop order or worker count; a test checks that one and two workers give identical output. Each run
saves its seed, library versions and every constant in `run_metadata.json`.

## References

- Balntas, Lenc, Vedaldi, Tuytelaars, Matas, Mikolajczyk. HPatches: a benchmark and evaluation of handcrafted
  and learned local descriptors. TPAMI, 2019.
- Jin et al. Image Matching across Wide Baselines: From Paper to Practice. IJCV, 2020.
- Hendrycks, Dietterich. Benchmarking neural network robustness to common corruptions and perturbations. ICLR, 2019.
- Geifman, El-Yaniv. Selective classification for deep neural networks. NeurIPS, 2017.
- Lowe. Distinctive image features from scale-invariant keypoints. IJCV, 2004.
- Rublee et al. ORB: an efficient alternative to SIFT or SURF. ICCV, 2011.
- Alcantarilla, Nuevo, Bartoli. Fast explicit diffusion for accelerated features in nonlinear scale spaces. BMVC, 2013.
- Leutenegger, Chli, Siegwart. BRISK: binary robust invariant scalable keypoints. ICCV, 2011.
