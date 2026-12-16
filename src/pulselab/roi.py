"""MediaPipe Face Mesh ROI extraction (forehead + both cheeks)."""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

# Standard 468-point Face Mesh polygon indices for forehead and malar cheeks
FOREHEAD_IDX = [
    10, 338, 297, 332, 284, 251, 301, 298, 333, 299, 337,
    151, 108, 69, 104, 68, 71, 21, 54, 103, 67, 109,
]
LEFT_CHEEK_IDX = [330, 347, 346, 352, 376, 411, 425, 280, 348]
RIGHT_CHEEK_IDX = [101, 118, 117, 123, 147, 187, 205, 50, 119]
ROI_POLYGONS = (FOREHEAD_IDX, LEFT_CHEEK_IDX, RIGHT_CHEEK_IDX)


@dataclass(frozen=True)
class ROISequence:
    """Per-frame ROI RGB trace and tracking metadata."""

    rgb_trace: np.ndarray  # (N, 3) float64
    detected_mask: np.ndarray  # (N,) bool
    confidence: np.ndarray  # (N,) float64
    roi_centers: np.ndarray  # (N, 2) float64 normalized [cx, cy]


def ensure_face_landmarker_model(model_path: str | Path) -> Path:
    """Ensure the MediaPipe FaceLandmarker .task file exists locally."""
    path = Path(model_path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(FACE_LANDMARKER_URL, str(path))
    return path


def compute_polygon_mean_rgb(
    frame_rgb: np.ndarray,
    polygons_px: list[np.ndarray],
) -> np.ndarray | None:
    """Compute mean RGB across one or more (K, 2) integer polygon masks."""
    h, w = frame_rgb.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    for poly in polygons_px:
        if poly.shape[0] >= 3:
            cv2.fillPoly(mask, [poly.astype(np.int32)], 1)
    pixels = frame_rgb[mask == 1]
    if pixels.size == 0:
        return None
    return pixels.mean(axis=0).astype(np.float64)


class FaceMeshROIExtractor:
    """Extracts forehead + cheek spatial-mean RGB traces using MediaPipe FaceLandmarker."""

    def __init__(self, model_path: str | Path = "models/face_landmarker.task") -> None:
        resolved = ensure_face_landmarker_model(model_path)
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(resolved)),
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)

    def close(self) -> None:
        """Release MediaPipe resources."""
        self._landmarker.close()

    def __enter__(self) -> FaceMeshROIExtractor:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def extract(self, frames_rgb: np.ndarray) -> ROISequence:
        """Extract per-frame RGB trace from (N, H, W, 3) uint8 RGB frames."""
        n_frames, h, w = frames_rgb.shape[:3]
        rgb_trace = np.zeros((n_frames, 3), dtype=np.float64)
        detected = np.zeros(n_frames, dtype=bool)
        confidence = np.zeros(n_frames, dtype=np.float64)
        centers = np.full((n_frames, 2), np.nan, dtype=np.float64)

        last_rgb: np.ndarray | None = None
        for i in range(n_frames):
            mp_img = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(frames_rgb[i]),
            )
            result = self._landmarker.detect(mp_img)
            if not result.face_landmarks:
                if last_rgb is not None:
                    rgb_trace[i] = last_rgb
                continue

            landmarks = result.face_landmarks[0]
            polygons: list[np.ndarray] = []
            xs_all: list[float] = []
            ys_all: list[float] = []
            for idx_group in ROI_POLYGONS:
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
                polygons.append(pts)
                xs_all.extend([landmarks[idx].x for idx in idx_group])
                ys_all.extend([landmarks[idx].y for idx in idx_group])

            mean_rgb = compute_polygon_mean_rgb(frames_rgb[i], polygons)
            if mean_rgb is not None:
                rgb_trace[i] = mean_rgb
                last_rgb = mean_rgb
                detected[i] = True
                confidence[i] = 1.0
                centers[i] = [float(np.mean(xs_all)), float(np.mean(ys_all))]
            elif last_rgb is not None:
                rgb_trace[i] = last_rgb

        return ROISequence(
            rgb_trace=rgb_trace,
            detected_mask=detected,
            confidence=confidence,
            roi_centers=centers,
        )
