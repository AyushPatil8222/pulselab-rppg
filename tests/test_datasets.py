"""Unit tests for dataset loaders and missing-dataset error handling."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from pulselab.datasets import DatasetNotFoundError, load_dataset


@pytest.mark.parametrize("name", ["ubfc_rppg", "pure", "mmpd"])
def test_missing_dataset_raises_helpful_error(tmp_path: Path, name: str) -> None:
    with pytest.raises(DatasetNotFoundError) as exc_info:
        load_dataset(name, data_dir=tmp_path)
    assert "not found" in str(exc_info.value).lower()


def test_ubfc_loader_reads_valid_subject(tmp_path: Path) -> None:
    subj_dir = tmp_path / "ubfc_rppg" / "subject1"
    subj_dir.mkdir(parents=True)

    # Create tiny 10-frame AVI
    vid_path = subj_dir / "vid.avi"
    writer = cv2.VideoWriter(
        str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (32, 32)
    )
    for _ in range(10):
        writer.write(np.zeros((32, 32, 3), dtype=np.uint8))
    writer.release()

    # Create 3-row ground_truth.txt (BVP, HR, timestamps)
    bvp = np.sin(np.linspace(0, 2 * np.pi, 10))
    hr = np.full(10, 72.0)
    ts = np.arange(10, dtype=np.float64) / 30.0
    np.savetxt(subj_dir / "ground_truth.txt", np.vstack([bvp, hr, ts]))

    samples = load_dataset("ubfc_rppg", data_dir=tmp_path)
    assert len(samples) == 1
    assert samples[0].subject_id == "subject1"
    frames, fps = samples[0].load_frames_rgb()
    assert frames.shape == (10, 32, 32, 3)
    assert fps == pytest.approx(30.0)
