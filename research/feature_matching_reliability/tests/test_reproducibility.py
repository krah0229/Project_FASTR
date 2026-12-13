import pandas as pd

from fmr import experiment

SPECS = [("skimage", "astronaut"), ("skimage", "coffee")]
KW = dict(n_homographies=1, seed=11, methods=("SIFT", "ORB"),
          degs=("gaussian_noise", "jpeg"), severities=(2, 4), progress=False)
TIMING = ["runtime_ms"]  # wall-clock time is the only column allowed to differ


def _run(**extra):
    return experiment.run_experiment(SPECS, **KW, **extra).drop(columns=TIMING)


def test_same_seed_gives_identical_results():
    pd.testing.assert_frame_equal(_run(workers=1), _run(workers=1))


def test_results_do_not_depend_on_the_number_of_workers():
    pd.testing.assert_frame_equal(_run(workers=1), _run(workers=2))


def test_different_seed_changes_the_results():
    other = experiment.run_experiment(SPECS, **{**KW, "seed": 12}, workers=1).drop(columns=TIMING)
    assert not other.equals(_run(workers=1))


def test_expected_shape_and_columns():
    df = _run(workers=1)
    # 2 images x 1 homography x (1 clean + 2 degradations x 2 severities) x 2 methods
    assert len(df) == 2 * 1 * (1 + 2 * 2) * 2
    assert {"success", "corner_err_px", "psnr_db", "ssim", "log_inliers", "h_ok"} <= set(df.columns)
