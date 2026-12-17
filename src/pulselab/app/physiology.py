"""HRV (RMSSD, SDNN) and respiration rate estimation from BVP / RGB traces."""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks, welch


def compute_hrv_metrics(bvp: np.ndarray, fps: float) -> dict[str, float | None]:
    """Compute time-domain HRV (RMSSD, SDNN in ms) from a filtered BVP waveform."""
    sig = np.asarray(bvp, dtype=np.float64)
    if sig.size < max(16, int(round(6.0 * fps))) or fps <= 0:
        return {"rmssd_ms": None, "sdnn_ms": None}

    std = float(np.std(sig))
    if std < 1e-10:
        return {"rmssd_ms": None, "sdnn_ms": None}
    norm = (sig - np.mean(sig)) / std

    min_dist = max(1, int(round(0.35 * fps)))  # <= 171 BPM
    peaks, _ = find_peaks(norm, distance=min_dist, prominence=0.45)
    if peaks.size < 4:
        return {"rmssd_ms": None, "sdnn_ms": None}

    ibis_ms = np.diff(peaks) / fps * 1000.0
    valid = ibis_ms[(ibis_ms >= 350.0) & (ibis_ms <= 1400.0)]
    if valid.size < 3:
        return {"rmssd_ms": None, "sdnn_ms": None}

    med_ibi = float(np.median(valid))
    clean = valid[np.abs(valid - med_ibi) <= 0.25 * med_ibi]
    if clean.size < 3:
        return {"rmssd_ms": None, "sdnn_ms": None}

    sdnn = float(np.std(clean, ddof=1))
    diff_ibis = np.diff(clean)
    rmssd = float(np.sqrt(np.mean(diff_ibis**2))) if diff_ibis.size > 0 else None
    return {"rmssd_ms": round(rmssd, 1) if rmssd is not None else None, "sdnn_ms": round(sdnn, 1)}


def estimate_respiration_rate(
    green_trace: np.ndarray,
    fps: float,
    min_rpm: float = 6.0,
    max_rpm: float = 30.0,
) -> float | None:
    """Estimate respiration rate (breaths/min) from low-frequency skin-color modulation."""
    sig = np.asarray(green_trace, dtype=np.float64)
    if sig.size < max(32, int(round(12.0 * fps))) or fps <= 0:
        return None
    sig = sig - np.mean(sig)
    if np.std(sig) < 1e-10:
        return None

    nperseg = min(sig.size, max(32, int(round(12.0 * fps))))
    nfft = max(2048, int(2 ** np.ceil(np.log2(sig.size) + 2)))
    freqs, psd = welch(sig, fs=fps, nperseg=nperseg, nfft=nfft)

    low_hz = min_rpm / 60.0
    high_hz = max_rpm / 60.0
    mask = (freqs >= low_hz) & (freqs <= high_hz)
    if not np.any(mask):
        return None

    peak_freq = float(freqs[mask][int(np.argmax(psd[mask]))])
    return round(peak_freq * 60.0, 1)
