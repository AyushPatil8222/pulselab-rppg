"""Per-window Signal Quality Index (SQI) feature extraction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks, welch

FEATURE_NAMES = (
    "spectral_peak_snr",
    "peak_dominance_ratio",
    "inter_method_agreement_bpm",
    "face_detection_confidence",
    "motion_magnitude",
)


@dataclass(frozen=True)
class SQIFeatures:
    """Signal quality features computed for a single rPPG window."""

    spectral_peak_snr: float
    peak_dominance_ratio: float
    inter_method_agreement_bpm: float
    face_detection_confidence: float
    motion_magnitude: float

    def to_vector(self) -> np.ndarray:
        """Return features as a 1D float64 array in canonical order."""
        return np.array(
            [
                self.spectral_peak_snr,
                self.peak_dominance_ratio,
                self.inter_method_agreement_bpm,
                self.face_detection_confidence,
                self.motion_magnitude,
            ],
            dtype=np.float64,
        )


def compute_spectral_features(
    bvp: np.ndarray,
    fps: float,
    min_bpm: float = 42.0,
    max_bpm: float = 210.0,
    peak_half_width_hz: float = 0.15,
) -> tuple[float, float]:
    """Compute (spectral_peak_snr_db, peak_dominance_ratio) for a BVP window."""
    sig = np.asarray(bvp, dtype=np.float64)
    if sig.size < max(16, int(round(4.0 * fps))) or fps <= 0:
        return -20.0, 1.0
    sig = sig - np.mean(sig)
    if np.std(sig) < 1e-10:
        return -20.0, 1.0

    nperseg = min(sig.size, max(16, int(round(256.0 / 30.0 * fps))))
    nfft = max(2048, int(2 ** np.ceil(np.log2(max(sig.size, 256)) + 2)))
    freqs, psd = welch(sig, fs=fps, nperseg=nperseg, nfft=nfft)

    low_hz = min_bpm / 60.0
    high_hz = min(max_bpm / 60.0, 0.49 * fps)
    band = (freqs >= low_hz) & (freqs <= high_hz)
    if not np.any(band):
        return -20.0, 1.0

    bf = freqs[band]
    bp = psd[band]
    peak_idx = int(np.argmax(bp))
    peak_freq = bf[peak_idx]

    sig_mask = np.abs(bf - peak_freq) <= peak_half_width_hz
    noise_mask = ~sig_mask
    sig_power = float(np.sum(bp[sig_mask]))
    noise_power = float(np.sum(bp[noise_mask]))
    snr_db = float(10.0 * np.log10((sig_power + 1e-12) / (noise_power + 1e-12)))

    peaks, _ = find_peaks(bp)
    if peaks.size <= 1:
        dominance = 50.0 if bp[peak_idx] > 0 else 1.0
    else:
        sorted_heights = np.sort(bp[peaks])[::-1]
        second = float(sorted_heights[1]) if sorted_heights.size > 1 else 0.0
        dominance = float(min(50.0, sorted_heights[0] / (second + 1e-12)))

    return snr_db, dominance


def compute_motion_magnitude(roi_centers: np.ndarray | None) -> float:
    """Compute mean frame-to-frame Euclidean displacement of normalized ROI centers."""
    if roi_centers is None or roi_centers.size == 0:
        return 0.0
    pts = np.asarray(roi_centers, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 2 or pts.shape[1] != 2:
        return 0.0
    valid = np.all(np.isfinite(pts), axis=1)
    if np.sum(valid) < 2:
        return 1.0  # high uncertainty when tracking is lost
    diffs = np.diff(pts, axis=0)
    pair_valid = valid[:-1] & valid[1:]
    if not np.any(pair_valid):
        return 1.0
    dists = np.linalg.norm(diffs[pair_valid], axis=1)
    return float(np.mean(dists))


def compute_window_sqi_features(
    bvp: np.ndarray,
    fps: float,
    hr_pos: float | None = None,
    hr_neural: float | None = None,
    face_confidence: np.ndarray | float | None = None,
    roi_centers: np.ndarray | None = None,
    min_bpm: float = 42.0,
    max_bpm: float = 210.0,
) -> SQIFeatures:
    """Compute all 5 SQI features for a single window."""
    snr_db, dominance = compute_spectral_features(
        bvp=bvp,
        fps=fps,
        min_bpm=min_bpm,
        max_bpm=max_bpm,
    )

    if (
        hr_pos is not None
        and hr_neural is not None
        and np.isfinite(hr_pos)
        and np.isfinite(hr_neural)
    ):
        agreement_diff = float(abs(hr_pos - hr_neural))
    else:
        agreement_diff = 15.0  # neutral/penalized fallback when one method is unavailable

    if face_confidence is None:
        conf_mean = 1.0
    elif np.ndim(face_confidence) == 0:
        conf_mean = float(np.clip(face_confidence, 0.0, 1.0))
    else:
        arr = np.asarray(face_confidence, dtype=np.float64)
        conf_mean = float(np.clip(np.nanmean(arr), 0.0, 1.0)) if arr.size > 0 else 0.0

    motion = compute_motion_magnitude(roi_centers)
    return SQIFeatures(
        spectral_peak_snr=snr_db,
        peak_dominance_ratio=dominance,
        inter_method_agreement_bpm=agreement_diff,
        face_detection_confidence=conf_mean,
        motion_magnitude=motion,
    )
