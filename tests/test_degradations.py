"""Unit tests for seeded video degradations."""

from __future__ import annotations

import numpy as np
import pytest

from pulselab.degradations import (
    apply_degradation,
    degrade_brightness,
    degrade_fps,
    degrade_gaussian_noise,
    degrade_h264_crf,
    degrade_resolution,
)


@pytest.fixture
def sample_frames() -> np.ndarray:
    rng = np.random.default_rng(7)
    return rng.integers(60, 200, size=(30, 64, 64, 3), dtype=np.uint8)


def test_brightness_scaling(sample_frames: np.ndarray) -> None:
    dark = degrade_brightness(sample_frames, 0.5)
    assert dark.dtype == np.uint8
    assert dark.shape == sample_frames.shape
    assert np.mean(dark) < np.mean(sample_frames)


def test_gaussian_noise_is_seeded_and_reproducible(sample_frames: np.ndarray) -> None:
    n1 = degrade_gaussian_noise(sample_frames, sigma=15.0, seed=123)
    n2 = degrade_gaussian_noise(sample_frames, sigma=15.0, seed=123)
    n3 = degrade_gaussian_noise(sample_frames, sigma=15.0, seed=456)
    assert np.array_equal(n1, n2)
    assert not np.array_equal(n1, n3)


def test_h264_crf_roundtrip(sample_frames: np.ndarray) -> None:
    high_q = degrade_h264_crf(sample_frames, crf=12, fps=30.0)
    low_q = degrade_h264_crf(sample_frames, crf=45, fps=30.0)
    assert high_q.shape == sample_frames.shape
    assert low_q.shape == sample_frames.shape
    mse_high_q = np.mean((high_q.astype(np.float32) - sample_frames.astype(np.float32)) ** 2)
    mse_low_q = np.mean((low_q.astype(np.float32) - sample_frames.astype(np.float32)) ** 2)
    assert mse_high_q < mse_low_q


def test_resolution_downscale(sample_frames: np.ndarray) -> None:
    out = degrade_resolution(sample_frames, scale=0.25)
    assert out.shape == sample_frames.shape
    assert out.dtype == np.uint8


def test_fps_reduction(sample_frames: np.ndarray) -> None:
    out, eff_fps = degrade_fps(sample_frames, orig_fps=30.0, target_fps=10.0)
    assert out.shape[0] == 10
    assert eff_fps == pytest.approx(10.0)


def test_apply_degradation_clean(sample_frames: np.ndarray) -> None:
    out, eff_fps = apply_degradation(sample_frames, fps=30.0, kind="clean", level=0, seed=42)
    assert np.array_equal(out, sample_frames)
    assert eff_fps == 30.0
