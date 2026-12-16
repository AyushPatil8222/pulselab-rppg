"""UBFC-rPPG dataset loader."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from pulselab.datasets.base import DatasetNotFoundError, DatasetSample

UBFC_INSTRUCTIONS = (
    "UBFC-rPPG dataset not found at '{root}'.\n"
    "Please download UBFC-rPPG manually from:\n"
    "  https://sites.google.com/view/ybenezeth/ubfcrppg\n"
    "and extract subjects into:\n"
    "  {root}/subject1/vid.avi\n"
    "  {root}/subject1/ground_truth.txt\n"
    "See data/README.md for full instructions."
)


class UBFCLoader:
    """Loader for UBFC-rPPG (Dataset 2 layout: subject*/vid.avi + ground_truth.txt)."""

    def __init__(self, data_dir: str | Path) -> None:
        self.root = Path(data_dir) / "ubfc_rppg"

    def load(self, max_subjects: int | None = None) -> list[DatasetSample]:
        """Discover and load UBFC-rPPG subject metadata."""
        if not self.root.exists():
            raise DatasetNotFoundError(UBFC_INSTRUCTIONS.format(root=self.root))

        subject_dirs = sorted(
            p for p in self.root.iterdir() if p.is_dir() and p.name.lower().startswith("subject")
        )
        if not subject_dirs:
            raise DatasetNotFoundError(
                f"No 'subject*' folders found in '{self.root}'.\n"
                + UBFC_INSTRUCTIONS.format(root=self.root)
            )

        if max_subjects is not None:
            subject_dirs = subject_dirs[:max_subjects]

        samples: list[DatasetSample] = []
        for sdir in subject_dirs:
            vid_path = sdir / "vid.avi"
            gt_path = sdir / "ground_truth.txt"
            if not vid_path.exists() or not gt_path.exists():
                raise DatasetNotFoundError(
                    f"Missing vid.avi or ground_truth.txt in '{sdir}'.\n"
                    + UBFC_INSTRUCTIONS.format(root=self.root)
                )
            gt_data = np.loadtxt(gt_path, dtype=np.float64)
            if gt_data.ndim != 2 or gt_data.shape[0] < 3:
                raise ValueError(
                    f"Unexpected ground_truth.txt shape {gt_data.shape} in '{gt_path}'; "
                    "expected 3 rows (BVP, HR, timestamps)."
                )
            gt_bvp = gt_data[0]
            gt_hr = gt_data[1]
            gt_ts = gt_data[2]
            gt_ts = gt_ts - gt_ts[0]

            cap = cv2.VideoCapture(str(vid_path))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            cap.release()

            samples.append(
                DatasetSample(
                    subject_id=sdir.name,
                    video_path=vid_path,
                    frames_dir=None,
                    gt_bvp=gt_bvp,
                    gt_hr=gt_hr,
                    gt_timestamps=gt_ts,
                    fps=fps,
                )
            )
        return samples
