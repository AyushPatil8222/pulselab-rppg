"""Sliding-window HR estimation and error metrics."""

from __future__ import annotations

import numpy as np
from scipy.signal import welch
from scipy.stats import pearsonr


def estimate_hr_welch(
    bvp: np.ndarray,
    fps: float,
    min_bpm: float = 42.0,
    max_bpm: float = 210.0,
) -> float:
    """Estimate heart rate (BPM) from a BVP segment using Welch PSD peak."""
    sig = np.asarray(bvp, dtype=np.float64)
    if sig.size < max(8, int(round(2 * fps))) or fps <= 0:
        return float("nan")
    sig = sig - np.mean(sig)
    if np.std(sig) < 1e-10:
        return float("nan")

    nperseg = min(sig.size, max(16, int(round(256.0 / 30.0 * fps))))
    nfft = max(4096, int(2 ** np.ceil(np.log2(max(sig.size, 256)) + 3)))
    freqs, psd = welch(sig, fs=fps, nperseg=nperseg, nfft=nfft)

    low_hz = min_bpm / 60.0
    high_hz = min(max_bpm / 60.0, 0.49 * fps)
    mask = (freqs >= low_hz) & (freqs <= high_hz)
    if not np.any(mask):
        return float("nan")

    band_freqs = freqs[mask]
    band_psd = psd[mask]
    peak_idx = int(np.argmax(band_psd))
    peak_freq = float(band_freqs[peak_idx])
    if 0 < peak_idx < band_psd.size - 1:
        y_l, y_c, y_r = band_psd[peak_idx - 1], band_psd[peak_idx], band_psd[peak_idx + 1]
        denom = y_l - 2.0 * y_c + y_r
        if abs(denom) > 1e-18:
            delta = float(np.clip(0.5 * (y_l - y_r) / denom, -0.5, 0.5))
            df = float(band_freqs[1] - band_freqs[0])
            peak_freq += delta * df
    return float(peak_freq * 60.0)


def sliding_window_hr(
    bvp: np.ndarray,
    fps: float,
    window_sec: float = 30.0,
    stride_sec: float = 1.0,
    min_bpm: float = 42.0,
    max_bpm: float = 210.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute HR (BPM) over sliding windows; returns (window_centers_sec, hr_bpm)."""
    sig = np.asarray(bvp, dtype=np.float64)
    win_len = int(round(window_sec * fps))
    stride_len = max(1, int(round(stride_sec * fps)))

    if sig.size < win_len or win_len < 8:
        # Fall back to single full-signal window if recording is shorter than window_sec
        if sig.size >= max(8, int(round(4.0 * fps))):
            hr = estimate_hr_welch(sig, fps=fps, min_bpm=min_bpm, max_bpm=max_bpm)
            return (
                np.array([0.5 * sig.size / fps], dtype=np.float64),
                np.array([hr], dtype=np.float64),
            )
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    centers: list[float] = []
    hrs: list[float] = []
    for start in range(0, sig.size - win_len + 1, stride_len):
        end = start + win_len
        hr = estimate_hr_welch(sig[start:end], fps=fps, min_bpm=min_bpm, max_bpm=max_bpm)
        centers.append((start + 0.5 * win_len) / fps)
        hrs.append(hr)
    return np.asarray(centers, dtype=np.float64), np.asarray(hrs, dtype=np.float64)


def compute_gt_window_hr(
    gt_bvp: np.ndarray,
    gt_hr: np.ndarray | None,
    gt_timestamps: np.ndarray,
    window_centers_sec: np.ndarray,
    window_sec: float = 30.0,
    min_bpm: float = 42.0,
    max_bpm: float = 210.0,
) -> np.ndarray:
    """Compute ground-truth HR (BPM) aligned to each sliding window center."""
    half = 0.5 * window_sec
    gt_ts = np.asarray(gt_timestamps, dtype=np.float64)
    out = np.full(window_centers_sec.shape, np.nan, dtype=np.float64)

    gt_fs = float(1.0 / np.median(np.diff(gt_ts))) if gt_ts.size > 1 else 30.0
    for i, center in enumerate(window_centers_sec):
        mask = (gt_ts >= center - half) & (gt_ts <= center + half)
        if not np.any(mask):
            continue
        if gt_hr is not None and gt_hr.size == gt_ts.size:
            vals = gt_hr[mask]
            vals = vals[np.isfinite(vals)]
            if vals.size > 0:
                out[i] = float(np.mean(vals))
                continue
        out[i] = estimate_hr_welch(gt_bvp[mask], fps=gt_fs, min_bpm=min_bpm, max_bpm=max_bpm)
    return out


def compute_metrics(pred_hr: np.ndarray, gt_hr: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, Pearson r, and valid window count."""
    pred = np.asarray(pred_hr, dtype=np.float64)
    gt = np.asarray(gt_hr, dtype=np.float64)
    valid = np.isfinite(pred) & np.isfinite(gt)
    n_valid = int(np.sum(valid))
    if n_valid == 0:
        return {
            "mae": float("nan"),
            "rmse": float("nan"),
            "pearson_r": float("nan"),
            "n_windows": 0,
        }

    p = pred[valid]
    g = gt[valid]
    err = p - g
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    if n_valid >= 2 and np.std(p) > 1e-10 and np.std(g) > 1e-10:
        r_val = float(pearsonr(p, g).statistic)
    else:
        r_val = float("nan")
    return {"mae": mae, "rmse": rmse, "pearson_r": r_val, "n_windows": n_valid}
