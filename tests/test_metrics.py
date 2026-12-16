"""Unit tests for sliding-window HR and error metrics."""

from __future__ import annotations

import numpy as np
import pytest

from pulselab.metrics import (
    compute_gt_window_hr,
    compute_metrics,
    estimate_hr_welch,
    sliding_window_hr,
)


def test_estimate_hr_welch_pure_sine() -> None:
    fps = 30.0
    t = np.arange(900) / fps
    bvp = np.sin(2.0 * np.pi * 1.25 * t)  # 75 BPM
    hr = estimate_hr_welch(bvp, fps=fps)
    assert abs(hr - 75.0) < 0.5


def test_sliding_window_hr_counts_and_values() -> None:
    fps = 30.0
    t = np.arange(int(35 * fps)) / fps  # 35 s -> 6 windows (0..5 s stride 1 s)
    bvp = np.sin(2.0 * np.pi * 1.5 * t)  # 90 BPM
    centers, hrs = sliding_window_hr(bvp, fps=fps, window_sec=30.0, stride_sec=1.0)
    assert centers.shape == (6,)
    assert np.allclose(centers, [15.0, 16.0, 17.0, 18.0, 19.0, 20.0])
    assert np.all(np.abs(hrs - 90.0) < 0.5)


def test_compute_gt_window_hr_from_gt_hr() -> None:
    gt_ts = np.arange(0.0, 40.0, 1.0)
    gt_hr = np.full_like(gt_ts, 72.0)
    gt_bvp = np.zeros_like(gt_ts)
    centers = np.array([15.0, 20.0])
    out = compute_gt_window_hr(gt_bvp, gt_hr, gt_ts, centers, window_sec=30.0)
    assert np.allclose(out, [72.0, 72.0])


def test_compute_metrics_exact() -> None:
    pred = np.array([70.0, 82.0, 90.0, np.nan])
    gt = np.array([72.0, 80.0, 90.0, 85.0])
    m = compute_metrics(pred, gt)
    assert m["n_windows"] == 3
    assert m["mae"] == pytest.approx((2.0 + 2.0 + 0.0) / 3.0)
    assert m["rmse"] == pytest.approx(np.sqrt((4.0 + 4.0 + 0.0) / 3.0))
    assert m["pearson_r"] > 0.96
