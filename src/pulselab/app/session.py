"""Live webcam session processor (ROI, POS/CHROM, HRV, respiration, SQI, local record)."""

from __future__ import annotations

import json
import threading
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import cv2
import mediapipe as mp
import numpy as np
from scipy.signal import detrend as scipy_detrend

from pulselab.app.physiology import compute_hrv_metrics, estimate_respiration_rate
from pulselab.methods.classical import chrom_rppg, pos_rppg
from pulselab.methods.neural import OpenRPPGWrapper
from pulselab.metrics import estimate_hr_welch
from pulselab.roi import (
    EXCLUDE_POLYGONS,
    ROI_POLYGONS,
    compute_polygon_mean_rgb,
    ensure_face_landmarker_model,
)
from pulselab.sqi import (
    compute_spectral_features,
    compute_window_sqi_features,
    score_sqi_rules,
)


class LiveSessionProcessor:
    """Stateful rolling-window processor for live webcam rPPG frames."""

    def __init__(
        self,
        model_path: str | Path = "models/face_landmarker.task",
        max_buffer_sec: float = 20.0,
        recordings_dir: str | Path = "results/recordings",
    ) -> None:
        resolved = ensure_face_landmarker_model(model_path)
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(resolved)),
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self._max_buffer_sec = max_buffer_sec
        self._recordings_dir = Path(recordings_dir)

        self._ts: deque[float] = deque()
        self._rgb: deque[np.ndarray] = deque()
        self._faces: deque[np.ndarray] = deque()
        self._conf: deque[float] = deque()
        self._centers: deque[np.ndarray] = deque()

        self.mode: Literal["classical", "neural"] = "classical"
        self._neural_wrapper = OpenRPPGWrapper()
        self._neural_loading: bool = False
        self._neural_ready: bool = False
        self._neural_lock = threading.Lock()

        self.recording: bool = False
        self._recorded_samples: list[dict[str, Any]] = []
        self._last_metrics_ts: float = -1e9
        self._cached_metrics: dict[str, Any] = self._empty_metrics()

    def set_mode(self, mode: Literal["classical", "neural"]) -> dict[str, Any]:
        """Switch live estimator between 'classical' (POS+CHROM) and 'neural' (FacePhys)."""
        self.mode = mode
        if mode == "neural" and not self._neural_ready and not self._neural_loading:
            self._neural_loading = True

            def _warmup() -> None:
                try:
                    self._neural_wrapper.get_model("FacePhys.rlap")
                    self._neural_ready = True
                finally:
                    self._neural_loading = False

            threading.Thread(target=_warmup, daemon=True).start()
        return {
            "mode": self.mode,
            "neural_ready": self._neural_ready,
            "neural_loading": self._neural_loading,
        }

    @staticmethod
    def _empty_metrics() -> dict[str, Any]:
        return {
            "bpm": None,
            "rmssd_ms": None,
            "sdnn_ms": None,
            "respiration_rpm": None,
            "waveform": [],
            "spectrum": [],
            "sqi": {
                "score": 0.0,
                "label": "POOR",
                "reasons": ["Buffering signal..."],
            },
        }

    def reset(self) -> None:
        """Clear rolling buffers when a new camera session starts."""
        self._ts.clear()
        self._rgb.clear()
        self._faces.clear()
        self._conf.clear()
        self._centers.clear()
        self._last_metrics_ts = -1e9
        self._cached_metrics = self._empty_metrics()

    def close(self) -> None:
        self._landmarker.close()

    def start_recording(self) -> None:
        self.recording = True
        self._recorded_samples = []

    def stop_recording(self) -> Path | None:
        self.recording = False
        if not self._recorded_samples:
            return None
        self._recordings_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        out_path = self._recordings_dir / f"session_{stamp}.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(self._recorded_samples, f, indent=2)
        self._recorded_samples = []
        return out_path

    def process_frame(self, frame_rgb: np.ndarray, ts_sec: float) -> dict[str, Any]:
        """Process a single RGB frame and return live telemetry payload."""
        if self._ts and ts_sec <= self._ts[-1]:
            self.reset()

        h, w = frame_rgb.shape[:2]
        mp_img = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(frame_rgb),
        )
        result = self._landmarker.detect(mp_img)

        roi_polygons_norm: list[list[list[float]]] = []
        mesh_points: list[list[float]] = []
        face_detected = False
        conf = 0.0
        center = np.array([np.nan, np.nan], dtype=np.float64)
        mean_rgb: np.ndarray | None = None

        if result.face_landmarks:
            landmarks = result.face_landmarks[0]
            mesh_points = [[round(float(lm.x), 4), round(float(lm.y), 4)] for lm in landmarks[:468]]
            polygons_px: list[np.ndarray] = []
            exclude_px: list[np.ndarray] = []
            xs: list[float] = []
            ys: list[float] = []
            for idx_group in ROI_POLYGONS:
                poly_norm = [
                    [float(landmarks[idx].x), float(landmarks[idx].y)] for idx in idx_group
                ]
                roi_polygons_norm.append(poly_norm)
                pts = np.array(
                    [
                        [
                            np.clip(landmarks[idx].x * w, 0, w - 1),
                            np.clip(landmarks[idx].y * h, 0, h - 1),
                        ]
                        for idx in idx_group
                    ],
                    dtype=np.int32,
                )
                polygons_px.append(pts)
                xs.extend([landmarks[idx].x for idx in idx_group])
                ys.extend([landmarks[idx].y for idx in idx_group])

            for idx_group in EXCLUDE_POLYGONS:
                poly_norm = [
                    [float(landmarks[idx].x), float(landmarks[idx].y)] for idx in idx_group
                ]
                roi_polygons_norm.append(poly_norm)
                pts = np.array(
                    [
                        [
                            np.clip(landmarks[idx].x * w, 0, w - 1),
                            np.clip(landmarks[idx].y * h, 0, h - 1),
                        ]
                        for idx in idx_group
                    ],
                    dtype=np.int32,
                )
                exclude_px.append(pts)

            mean_rgb = compute_polygon_mean_rgb(frame_rgb, polygons_px, exclude_px)
            if mean_rgb is not None:
                face_detected = True
                conf = 1.0
                center = np.array([float(np.mean(xs)), float(np.mean(ys))], dtype=np.float64)

        if mean_rgb is None:
            mean_rgb = self._rgb[-1].copy() if self._rgb else np.zeros(3, dtype=np.float64)

        # Store 128x128 face crop (or resized frame) for optional FacePhys neural mode
        if result.face_landmarks:
            xs_lm = [lm.x for lm in result.face_landmarks[0]]
            ys_lm = [lm.y for lm in result.face_landmarks[0]]
            x0 = max(0, int(min(xs_lm) * w) - 8)
            y0 = max(0, int(min(ys_lm) * h) - 8)
            x1 = min(w, int(max(xs_lm) * w) + 8)
            y1 = min(h, int(max(ys_lm) * h) + 8)
            crop = frame_rgb[y0:y1, x0:x1] if (x1 > x0 and y1 > y0) else frame_rgb
        else:
            crop = frame_rgb
        face_128 = cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA)

        self._ts.append(float(ts_sec))
        self._rgb.append(mean_rgb)
        self._faces.append(face_128)
        self._conf.append(conf)
        self._centers.append(center)

        while len(self._ts) > 2 and (self._ts[-1] - self._ts[0]) > self._max_buffer_sec:
            self._ts.popleft()
            self._rgb.popleft()
            self._faces.popleft()
            self._conf.popleft()
            self._centers.popleft()

        buf_sec = (self._ts[-1] - self._ts[0]) if len(self._ts) >= 2 else 0.0

        bpm: float | None = None
        rmssd_ms: float | None = None
        sdnn_ms: float | None = None
        resp_rpm: float | None = None
        waveform: list[float] = []
        spectrum: list[float] = []
        sqi_payload: dict[str, Any] = {
            "score": 0.0,
            "label": "POOR",
            "reasons": ["Buffering signal..."],
        }

        if len(self._rgb) >= 40 and buf_sec >= 4.0 and (ts_sec - self._last_metrics_ts) >= 0.5:
            self._last_metrics_ts = ts_sec
            ts_arr = np.asarray(self._ts, dtype=np.float64)
            rgb_raw = np.asarray(self._rgb, dtype=np.float64)

            # Resample irregular WebSocket frame timestamps onto a uniform 30 Hz grid
            target_fps = 30.0
            n_uniform = max(60, int(round(buf_sec * target_fps)))
            uniform_ts = np.linspace(ts_arr[0], ts_arr[-1], n_uniform)
            rgb_arr = np.column_stack(
                [np.interp(uniform_ts, ts_arr, rgb_raw[:, ch]) for ch in range(3)]
            )
            # Remove slow auto-exposure / illumination drift while preserving channel means
            ch_means = np.mean(rgb_arr, axis=0, keepdims=True)
            rgb_arr = scipy_detrend(rgb_arr, axis=0, type="linear") + ch_means

            bvp_pos = pos_rppg(rgb_arr, fps=target_fps, low_hz=0.75, high_hz=2.5)
            bvp_chrom = chrom_rppg(rgb_arr, fps=target_fps, low_hz=0.75, high_hz=2.5)

            hr_pos = estimate_hr_welch(bvp_pos, fps=target_fps, min_bpm=45.0, max_bpm=150.0)
            hr_chrom = estimate_hr_welch(bvp_chrom, fps=target_fps, min_bpm=45.0, max_bpm=150.0)
            snr_pos, _ = compute_spectral_features(
                bvp_pos, fps=target_fps, min_bpm=45.0, max_bpm=150.0
            )
            snr_chrom, _ = compute_spectral_features(
                bvp_chrom, fps=target_fps, min_bpm=45.0, max_bpm=150.0
            )

            hr_neural: float | None = None
            bvp_neural: np.ndarray | None = None
            snr_neural = -20.0
            if self.mode == "neural" and self._neural_ready and len(self._faces) >= 40:
                with self._neural_lock:
                    model = self._neural_wrapper.get_model("FacePhys.rlap")
                    idx_map = np.linspace(0, len(self._faces) - 1, n_uniform).round().astype(int)
                    face_arr = np.asarray([self._faces[i] for i in idx_map], dtype=np.uint8)
                    model.process_faces_tensor(face_arr, fps=target_fps)
                    bvp_n, _ = model.bvp(raw=False)
                    bvp_n = np.asarray(bvp_n, dtype=np.float64)
                    if bvp_n.size >= 60:
                        bvp_neural = bvp_n
                        hr_neural = estimate_hr_welch(
                            bvp_neural, fps=target_fps, min_bpm=45.0, max_bpm=150.0
                        )
                        snr_neural, _ = compute_spectral_features(
                            bvp_neural, fps=target_fps, min_bpm=45.0, max_bpm=150.0
                        )

            if bvp_neural is not None and snr_neural >= max(snr_pos, snr_chrom) - 2.0:
                best_bvp = bvp_neural
                raw_hr = hr_neural
            else:
                best_bvp = bvp_pos if snr_pos >= snr_chrom else bvp_chrom
                raw_hr = None
                if np.isfinite(hr_pos) and np.isfinite(hr_chrom):
                    if abs(hr_pos - hr_chrom) <= 8.0:
                        w_pos = float(np.exp(np.clip(snr_pos, -10.0, 15.0) * 0.5))
                        w_chr = float(np.exp(np.clip(snr_chrom, -10.0, 15.0) * 0.5))
                        raw_hr = (w_pos * hr_pos + w_chr * hr_chrom) / (w_pos + w_chr)
                    else:
                        raw_hr = hr_pos if snr_pos >= snr_chrom else hr_chrom
                elif np.isfinite(hr_pos):
                    raw_hr = hr_pos
                elif np.isfinite(hr_chrom):
                    raw_hr = hr_chrom

            if raw_hr is not None:
                prev_bpm = self._cached_metrics["bpm"]
                if prev_bpm is not None and abs(raw_hr - prev_bpm) < 15.0:
                    bpm = round(float(0.65 * prev_bpm + 0.35 * raw_hr), 1)
                else:
                    bpm = round(float(raw_hr), 1)

            trim = min(int(round(0.8 * target_fps)), best_bvp.size // 6)
            clean_bvp = best_bvp[:-trim] if trim > 0 else best_bvp

            hrv = compute_hrv_metrics(clean_bvp, fps=target_fps)
            rmssd_ms = hrv["rmssd_ms"]
            sdnn_ms = hrv["sdnn_ms"]
            resp_rpm = estimate_respiration_rate(rgb_arr[:, 1], fps=target_fps)

            sqi_feat = compute_window_sqi_features(
                bvp=clean_bvp,
                fps=target_fps,
                hr_pos=hr_pos,
                hr_neural=hr_neural if hr_neural is not None else hr_chrom,
                face_confidence=np.asarray(self._conf, dtype=np.float64),
                roi_centers=np.asarray(self._centers, dtype=np.float64),
                min_bpm=45.0,
                max_bpm=150.0,
            )
            sqi_res = score_sqi_rules(sqi_feat)
            sqi_payload = {
                "score": sqi_res.score,
                "label": sqi_res.label,
                "reasons": list(sqi_res.reasons),
            }

            tail = clean_bvp[-min(180, clean_bvp.size) :]
            std = float(np.std(tail))
            if std > 1e-10:
                tail = (tail - np.mean(tail)) / std
            waveform = [round(float(x), 4) for x in tail]

            # Compute 24 normalized frequency spectrum bars in [0.75, 2.5] Hz
            from scipy.signal import welch as scipy_welch

            freqs, psd = scipy_welch(
                best_bvp,
                fs=target_fps,
                nperseg=min(best_bvp.size, 256),
                nfft=1024,
            )
            band = (freqs >= 0.75) & (freqs <= 2.5)
            bp = psd[band]
            if bp.size > 0 and np.max(bp) > 0:
                bins = np.array_split(bp / np.max(bp), 24)
                spectrum = [round(float(np.max(b)), 3) if b.size > 0 else 0.0 for b in bins]

            self._cached_metrics = {
                "bpm": bpm,
                "rmssd_ms": rmssd_ms,
                "sdnn_ms": sdnn_ms,
                "respiration_rpm": resp_rpm,
                "waveform": waveform,
                "spectrum": spectrum,
                "sqi": sqi_payload,
            }
        else:
            bpm = self._cached_metrics["bpm"]
            rmssd_ms = self._cached_metrics["rmssd_ms"]
            sdnn_ms = self._cached_metrics["sdnn_ms"]
            resp_rpm = self._cached_metrics["respiration_rpm"]
            waveform = self._cached_metrics["waveform"]
            spectrum = self._cached_metrics["spectrum"]
            sqi_payload = self._cached_metrics["sqi"]

        payload = {
            "bpm": bpm,
            "rmssd_ms": rmssd_ms,
            "sdnn_ms": sdnn_ms,
            "respiration_rpm": resp_rpm,
            "sqi": sqi_payload,
            "waveform": waveform,
            "spectrum": spectrum,
            "roi_polygons": roi_polygons_norm,
            "mesh_points": mesh_points,
            "face_detected": face_detected,
            "buffer_seconds": round(float(buf_sec), 1),
            "recording": self.recording,
            "mode": self.mode,
            "neural_ready": self._neural_ready,
            "neural_loading": self._neural_loading,
        }
        if self.recording:
            self._recorded_samples.append(
                {
                    "ts_sec": float(ts_sec),
                    "bpm": bpm,
                    "rmssd_ms": rmssd_ms,
                    "sdnn_ms": sdnn_ms,
                    "respiration_rpm": resp_rpm,
                    "sqi_score": sqi_payload["score"],
                    "sqi_label": sqi_payload["label"],
                }
            )
        return payload
