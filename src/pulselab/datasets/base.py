"""Base types and video loading helpers for rPPG datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


class DatasetNotFoundError(FileNotFoundError):
    """Raised when a dataset directory or required subject files are missing."""


@dataclass(frozen=True)
class DatasetSample:
    """Single recording session from an rPPG dataset."""

    subject_id: str
    video_path: Path | None
    frames_dir: Path | None
    gt_bvp: np.ndarray
    gt_hr: np.ndarray | None
    gt_timestamps: np.ndarray
    fps: float

    def load_frames_rgb(self) -> tuple[np.ndarray, float]:
        """Load video frames as (N, H, W, 3) uint8 RGB array and return (frames, fps)."""
        if self.video_path is not None:
            cap = cv2.VideoCapture(str(self.video_path))
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open video: {self.video_path}")
            fps = float(cap.get(cv2.CAP_PROP_FPS) or self.fps)
            frames: list[np.ndarray] = []
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            cap.release()
            if not frames:
                raise RuntimeError(f"Video contained 0 frames: {self.video_path}")
            return np.asarray(frames, dtype=np.uint8), fps

        if self.frames_dir is not None:
            image_paths = sorted(self.frames_dir.glob("*.png"))
            if not image_paths:
                raise RuntimeError(f"No PNG frames found in {self.frames_dir}")
            frames = []
            for p in image_paths:
                img_bgr = cv2.imread(str(p))
                if img_bgr is None:
                    raise RuntimeError(f"Failed to read image: {p}")
                frames.append(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
            return np.asarray(frames, dtype=np.uint8), self.fps

        raise ValueError(f"Sample {self.subject_id} has neither video_path nor frames_dir")
