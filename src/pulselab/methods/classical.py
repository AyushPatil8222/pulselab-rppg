"""Classical rPPG baselines (POS and CHROM) implemented in NumPy/SciPy."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt


def bandpass_filter(
    signal: np.ndarray,
    fps: float,
    low_hz: float = 0.7,
    high_hz: float = 3.5,
    order: int = 3,
) -> np.ndarray:
    """Zero-phase Butterworth bandpass filter, clamped safely below Nyquist."""
    arr = np.asarray(signal, dtype=np.float64)
    if arr.size < 12 or fps <= 0:
        return arr.copy()
    nyq = 0.5 * fps
    low = max(1e-3, min(low_hz / nyq, 0.95))
    high = max(low + 1e-3, min(high_hz / nyq, 0.98))
    if low >= high or arr.size <= 3 * (2 * order + 1):
        return arr - np.mean(arr)
    b, a = butter(order, [low, high], btype="band")
    return filtfilt(b, a, arr)


def pos_rppg(
    rgb_trace: np.ndarray,
    fps: float,
    window_sec: float = 1.6,
    low_hz: float = 0.7,
    high_hz: float = 3.5,
) -> np.ndarray:
    """Plane-Orthogonal-to-Skin (POS) rPPG algorithm (Wang et al., 2017)."""
    trace = np.asarray(rgb_trace, dtype=np.float64)
    if trace.ndim != 2 or trace.shape[1] != 3:
        raise ValueError(f"Expected (N, 3) RGB trace, got shape {trace.shape}")
    n = trace.shape[0]
    win_len = max(4, min(n, int(round(window_sec * fps))))
    pulse = np.zeros(n, dtype=np.float64)
    counts = np.zeros(n, dtype=np.float64)

    for start in range(0, n - win_len + 1):
        seg = trace[start : start + win_len]
        mean_rgb = np.mean(seg, axis=0)
        mean_rgb = np.where(np.abs(mean_rgb) > 1e-8, mean_rgb, 1.0)
        cn = seg / mean_rgb - 1.0

        s1 = cn[:, 1] - cn[:, 2]
        s2 = cn[:, 1] + cn[:, 2] - 2.0 * cn[:, 0]
        alpha = np.std(s1) / (np.std(s2) + 1e-8)
        h = s1 + alpha * s2
        pulse[start : start + win_len] += h - np.mean(h)
        counts[start : start + win_len] += 1.0

    pulse = np.divide(pulse, np.maximum(counts, 1.0))
    return bandpass_filter(pulse, fps=fps, low_hz=low_hz, high_hz=high_hz)


def chrom_rppg(
    rgb_trace: np.ndarray,
    fps: float,
    window_sec: float = 1.6,
    low_hz: float = 0.7,
    high_hz: float = 3.5,
) -> np.ndarray:
    """Chrominance-based (CHROM) rPPG algorithm (De Haan & Jeanne, 2013)."""
    trace = np.asarray(rgb_trace, dtype=np.float64)
    if trace.ndim != 2 or trace.shape[1] != 3:
        raise ValueError(f"Expected (N, 3) RGB trace, got shape {trace.shape}")
    n = trace.shape[0]
    win_len = max(4, min(n, int(round(window_sec * fps))))
    pulse = np.zeros(n, dtype=np.float64)
    counts = np.zeros(n, dtype=np.float64)
    hann = np.hanning(win_len)

    for start in range(0, n - win_len + 1):
        seg = trace[start : start + win_len]
        mean_rgb = np.mean(seg, axis=0)
        mean_rgb = np.where(np.abs(mean_rgb) > 1e-8, mean_rgb, 1.0)
        cn = seg / mean_rgb

        xs = 3.0 * cn[:, 0] - 2.0 * cn[:, 1]
        ys = 1.5 * cn[:, 0] + cn[:, 1] - 1.5 * cn[:, 2]

        xf = bandpass_filter(xs, fps=fps, low_hz=low_hz, high_hz=high_hz)
        yf = bandpass_filter(ys, fps=fps, low_hz=low_hz, high_hz=high_hz)
        alpha = np.std(xf) / (np.std(yf) + 1e-8)
        s = xf - alpha * yf
        pulse[start : start + win_len] += (s - np.mean(s)) * hann
        counts[start : start + win_len] += hann

    pulse = np.divide(pulse, np.maximum(counts, 1e-8))
    return bandpass_filter(pulse, fps=fps, low_hz=low_hz, high_hz=high_hz)
