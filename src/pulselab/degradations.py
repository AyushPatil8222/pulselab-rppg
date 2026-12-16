"""Seeded, reproducible video degradations for robustness benchmarking."""

from __future__ import annotations

import io
from fractions import Fraction

import av
import cv2
import numpy as np


def degrade_brightness(frames_rgb: np.ndarray, factor: float) -> np.ndarray:
    """Scale pixel intensities by `factor` (e.g., 0.7, 0.4, 0.2) and clip to [0, 255]."""
    if factor < 0:
        raise ValueError(f"Brightness factor must be non-negative, got {factor}")
    scaled = frames_rgb.astype(np.float32) * float(factor)
    return np.clip(np.round(scaled), 0, 255).astype(np.uint8)


def degrade_gaussian_noise(
    frames_rgb: np.ndarray,
    sigma: float,
    seed: int = 42,
) -> np.ndarray:
    """Add seeded zero-mean Gaussian noise with standard deviation `sigma` (0-255 scale)."""
    if sigma < 0:
        raise ValueError(f"Noise sigma must be non-negative, got {sigma}")
    if sigma == 0:
        return frames_rgb.copy()
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=float(sigma), size=frames_rgb.shape)
    noisy = frames_rgb.astype(np.float32) + noise
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)


def degrade_h264_crf(
    frames_rgb: np.ndarray,
    crf: int,
    fps: float = 30.0,
) -> np.ndarray:
    """Compress and decompress RGB frames via H.264 (libx264) at the given CRF."""
    crf_int = int(crf)
    if not (0 <= crf_int <= 51):
        raise ValueError(f"H.264 CRF must be in [0, 51], got {crf_int}")

    n, h, w, _ = frames_rgb.shape
    pad_h = h % 2
    pad_w = w % 2

    buf = io.BytesIO()
    rate = Fraction(max(1, int(round(fps))), 1)
    with av.open(buf, mode="w", format="mp4") as out_container:
        stream = out_container.add_stream("libx264", rate=rate)
        stream.width = w + pad_w
        stream.height = h + pad_h
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": str(crf_int), "preset": "fast"}

        for i in range(n):
            frame_arr = frames_rgb[i]
            if pad_h or pad_w:
                frame_arr = np.pad(frame_arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
            vf = av.VideoFrame.from_ndarray(frame_arr, format="rgb24")
            for packet in stream.encode(vf):
                out_container.mux(packet)
        for packet in stream.encode():
            out_container.mux(packet)

    buf.seek(0)
    decoded: list[np.ndarray] = []
    with av.open(buf, mode="r", format="mp4") as in_container:
        for frame in in_container.decode(video=0):
            arr = frame.to_ndarray(format="rgb24")
            decoded.append(arr[:h, :w, :])

    if not decoded:
        raise RuntimeError("H.264 round-trip decoded 0 frames")
    return np.asarray(decoded[:n], dtype=np.uint8)


def degrade_resolution(frames_rgb: np.ndarray, scale: float) -> np.ndarray:
    """Downscale frames by `scale` (e.g., 0.5, 0.25) and upsample back to original size."""
    if not (0.0 < scale <= 1.0):
        raise ValueError(f"Resolution scale must be in (0, 1], got {scale}")
    if scale == 1.0:
        return frames_rgb.copy()

    n, h, w, _ = frames_rgb.shape
    low_w = max(8, int(round(w * scale)))
    low_h = max(8, int(round(h * scale)))
    out = np.empty_like(frames_rgb)
    for i in range(n):
        small = cv2.resize(frames_rgb[i], (low_w, low_h), interpolation=cv2.INTER_AREA)
        out[i] = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return out


def degrade_fps(
    frames_rgb: np.ndarray,
    orig_fps: float,
    target_fps: float,
) -> tuple[np.ndarray, float]:
    """Subsample frames to `target_fps` and return (subsampled_frames, effective_fps)."""
    if target_fps <= 0 or target_fps > orig_fps:
        raise ValueError(f"target_fps ({target_fps}) must be in (0, orig_fps ({orig_fps})]")
    if abs(target_fps - orig_fps) < 1e-6:
        return frames_rgb.copy(), float(orig_fps)

    n = frames_rgb.shape[0]
    duration = n / orig_fps
    n_out = max(2, int(round(duration * target_fps)))
    indices = np.linspace(0, n - 1, num=n_out).round().astype(int)
    effective_fps = n_out / duration
    return frames_rgb[indices].copy(), float(effective_fps)


def apply_degradation(
    frames_rgb: np.ndarray,
    fps: float,
    kind: str,
    level: float | int,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Apply a named degradation uniformly and return (degraded_frames, effective_fps)."""
    k = kind.lower().strip()
    if k == "clean":
        return frames_rgb.copy(), float(fps)
    if k == "brightness":
        return degrade_brightness(frames_rgb, float(level)), float(fps)
    if k == "gaussian_noise":
        return degrade_gaussian_noise(frames_rgb, float(level), seed=seed), float(fps)
    if k == "h264_crf":
        return degrade_h264_crf(frames_rgb, int(level), fps=fps), float(fps)
    if k == "resolution":
        return degrade_resolution(frames_rgb, float(level)), float(fps)
    if k == "fps_reduction":
        return degrade_fps(frames_rgb, orig_fps=fps, target_fps=float(level))
    raise ValueError(f"Unknown degradation kind '{kind}'")
