"""MMPD dataset loader."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat

from pulselab.datasets.base import DatasetNotFoundError, DatasetSample

MMPD_INSTRUCTIONS = (
    "MMPD dataset not found at '{root}'.\n"
    "Please download MMPD from https://github.com/McJackTang/MMPD_rPPG_dataset\n"
    "and place subject folders under '{root}/subject*/'. See data/README.md."
)


class MMPDLoader:
    """Loader for the MMPD rPPG dataset (.mat + video pairs)."""

    def __init__(self, data_dir: str | Path) -> None:
        self.root = Path(data_dir) / "mmpd"

    def load(self, max_subjects: int | None = None) -> list[DatasetSample]:
        """Discover and load MMPD recording metadata."""
        if not self.root.exists():
            raise DatasetNotFoundError(MMPD_INSTRUCTIONS.format(root=self.root))

        mat_files = sorted(self.root.rglob("*.mat"))
        if not mat_files:
            raise DatasetNotFoundError(MMPD_INSTRUCTIONS.format(root=self.root))

        if max_subjects is not None:
            mat_files = mat_files[:max_subjects]

        samples: list[DatasetSample] = []
        for mat_path in mat_files:
            vid_path: Path | None = None
            for ext in (".mp4", ".avi"):
                candidate = mat_path.with_suffix(ext)
                if candidate.exists():
                    vid_path = candidate
                    break
            if vid_path is None:
                raise DatasetNotFoundError(
                    f"No matching .mp4/.avi video found for '{mat_path}'."
                )

            mat = loadmat(str(mat_path))
            gt_bvp = np.asarray(mat.get("GT_ppg", mat.get("ppg", [])), dtype=np.float64).ravel()
            if gt_bvp.size == 0:
                raise ValueError(f"Could not find 'GT_ppg' or 'ppg' in {mat_path}")

            cap = cv2.VideoCapture(str(vid_path))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            cap.release()
            gt_ts = np.arange(gt_bvp.size, dtype=np.float64) / fps

            samples.append(
                DatasetSample(
                    subject_id=f"{mat_path.parent.name}_{mat_path.stem}",
                    video_path=vid_path,
                    frames_dir=None,
                    gt_bvp=gt_bvp,
                    gt_hr=None,
                    gt_timestamps=gt_ts,
                    fps=fps,
                )
            )
        return samples
