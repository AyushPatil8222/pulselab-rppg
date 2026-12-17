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

# Standard 468-point Face Mesh contour indices for full-face skin mask (minus eyes/mouth)
FACE_OVAL_IDX = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
]
LEFT_EYE_IDX = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
RIGHT_EYE_IDX = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
MOUTH_IDX = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
]

FOREHEAD_IDX = [109, 10, 338, 297, 299, 9, 69, 67]
LEFT_CHEEK_IDX = [330, 347, 346, 352, 411, 425, 266]
RIGHT_CHEEK_IDX = [101, 118, 117, 123, 187, 205, 36]
ROI_POLYGONS = (FACE_OVAL_IDX,)
EXCLUDE_POLYGONS = (LEFT_EYE_IDX, RIGHT_EYE_IDX, MOUTH_IDX)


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
    exclude_polygons_px: list[np.ndarray] | None = None,
    skin_filter: bool = True,
) -> np.ndarray | None:
    """Compute mean RGB across `polygons_px`, excluding `exclude_polygons_px` and non-skin."""
    h, w = frame_rgb.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    for poly in polygons_px:
        if poly.shape[0] >= 3:
            cv2.fillPoly(mask, [poly.astype(np.int32)], 1)
    if exclude_polygons_px:
        for poly in exclude_polygons_px:
            if poly.shape[0] >= 3:
                cv2.fillPoly(mask, [poly.astype(np.int32)], 0)

    if skin_filter and np.any(mask == 1):
        ycrcb = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2YCrCb)
        y_ch, cr_ch, cb_ch = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]
        skin = (y_ch > 30) & (cr_ch >= 133) & (cr_ch <= 175) & (cb_ch >= 77) & (cb_ch <= 130)
        skin_mask = (mask == 1) & skin
        if int(np.sum(skin_mask)) >= 100:
            return frame_rgb[skin_mask].mean(axis=0).astype(np.float64)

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
            exclude_polygons: list[np.ndarray] = []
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

            for idx_group in EXCLUDE_POLYGONS:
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
                exclude_polygons.append(pts)

            mean_rgb = compute_polygon_mean_rgb(frames_rgb[i], polygons, exclude_polygons)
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
