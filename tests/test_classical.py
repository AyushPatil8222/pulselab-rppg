"""Unit tests for POS and CHROM classical rPPG baselines."""

from __future__ import annotations

import numpy as np
import pytest

from pulselab.methods.classical import bandpass_filter, chrom_rppg, pos_rppg
from pulselab.metrics import estimate_hr_welch


def _make_synthetic_rgb_trace(
    hr_bpm: float,
    duration_sec: float = 20.0,
    fps: float = 30.0,
    seed: int = 42,
) -> np.ndarray:
    """Create a synthetic (N, 3) RGB skin trace with pulse + common-mode motion."""
    rng = np.random.default_rng(seed)
    n = int(round(duration_sec * fps))
    t = np.arange(n, dtype=np.float64) / fps
    f_hr = hr_bpm / 60.0

    # Pulsatile signal strongest in green channel (photoplethysmographic absorption)
    pulse = np.sin(2.0 * np.pi * f_hr * t)
    # Common-mode illumination / motion artifact at 0.35 Hz
    motion = 4.0 * np.sin(2.0 * np.pi * 0.35 * t)

    r = 180.0 + motion + 0.3 * pulse + rng.normal(0.0, 0.1, size=n)
    g = 140.0 + motion + 1.5 * pulse + rng.normal(0.0, 0.1, size=n)
    b = 120.0 + motion + 0.5 * pulse + rng.normal(0.0, 0.1, size=n)
    return np.stack([r, g, b], axis=1)


@pytest.mark.parametrize("target_bpm", [66.0, 84.0, 108.0])
def test_pos_recovers_heart_rate(target_bpm: float) -> None:
    trace = _make_synthetic_rgb_trace(target_bpm)
    bvp = pos_rppg(trace, fps=30.0)
    est_bpm = estimate_hr_welch(bvp, fps=30.0)
    assert abs(est_bpm - target_bpm) < 2.0


@pytest.mark.parametrize("target_bpm", [66.0, 84.0, 108.0])
def test_chrom_recovers_heart_rate(target_bpm: float) -> None:
    trace = _make_synthetic_rgb_trace(target_bpm)
    bvp = chrom_rppg(trace, fps=30.0)
    est_bpm = estimate_hr_welch(bvp, fps=30.0)
    assert abs(est_bpm - target_bpm) < 2.0


def test_bandpass_filter_attenuates_out_of_band() -> None:
    fps = 30.0
    t = np.arange(300) / fps
    in_band = np.sin(2.0 * np.pi * 1.2 * t)  # 72 BPM
    out_of_band = np.sin(2.0 * np.pi * 0.1 * t) + np.sin(2.0 * np.pi * 8.0 * t)
    filtered = bandpass_filter(in_band + out_of_band, fps=fps, low_hz=0.7, high_hz=3.5)
    corr = np.corrcoef(filtered[30:-30], in_band[30:-30])[0, 1]
    assert corr > 0.95
