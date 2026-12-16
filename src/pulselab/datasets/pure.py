"""PURE dataset loader."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pulselab.datasets.base import DatasetNotFoundError, DatasetSample

PURE_INSTRUCTIONS = (
    "PURE dataset not found at '{root}'.\n"
    "Please download PURE from TU Ilmenau and place sessions as:\n"
    "  {root}/01-01/01-01.json\n"
    "  {root}/01-01/01-01/Image-*.png\n"
    "See data/README.md for details."
)


class PURELoader:
    """Loader for the PURE rPPG dataset."""

    def __init__(self, data_dir: str | Path) -> None:
        self.root = Path(data_dir) / "pure"

    def load(self, max_subjects: int | None = None) -> list[DatasetSample]:
        """Discover and load PURE session metadata."""
        if not self.root.exists():
            raise DatasetNotFoundError(PURE_INSTRUCTIONS.format(root=self.root))

        session_dirs = sorted(p for p in self.root.iterdir() if p.is_dir())
        if not session_dirs:
            raise DatasetNotFoundError(PURE_INSTRUCTIONS.format(root=self.root))

        if max_subjects is not None:
            session_dirs = session_dirs[:max_subjects]

        samples: list[DatasetSample] = []
        for sdir in session_dirs:
            json_path = sdir / f"{sdir.name}.json"
            frames_dir = sdir / sdir.name
            if not json_path.exists() or not frames_dir.exists():
                raise DatasetNotFoundError(
                    f"Missing '{json_path.name}' or '{frames_dir.name}/' in '{sdir}'.\n"
                    + PURE_INSTRUCTIONS.format(root=self.root)
                )
            with json_path.open("r", encoding="utf-8") as f:
                meta = json.load(f)

            full_pack = meta.get("/FullPackage", [])
            if not full_pack:
                raise ValueError(f"No '/FullPackage' entries in {json_path}")

            gt_ts = np.array([item["Timestamp"] for item in full_pack], dtype=np.float64) * 1e-9
            gt_ts = gt_ts - gt_ts[0]
            gt_bvp = np.array(
                [item["Value"]["waveform"] for item in full_pack], dtype=np.float64
            )
            gt_hr = np.array(
                [item["Value"]["pulseRate"] for item in full_pack], dtype=np.float64
            )

            img_pack = meta.get("/Image", [])
            if len(img_pack) > 1:
                img_ts = np.array([item["Timestamp"] for item in img_pack], dtype=np.float64) * 1e-9
                fps = float(1.0 / np.median(np.diff(img_ts)))
            else:
                fps = 30.0

            samples.append(
                DatasetSample(
                    subject_id=sdir.name,
                    video_path=None,
                    frames_dir=frames_dir,
                    gt_bvp=gt_bvp,
                    gt_hr=gt_hr,
                    gt_timestamps=gt_ts,
                    fps=fps,
                )
            )
        return samples
