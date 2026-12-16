"""Dataset loader factory."""

from __future__ import annotations

from pathlib import Path

from pulselab.datasets.base import DatasetNotFoundError, DatasetSample
from pulselab.datasets.mmpd import MMPDLoader
from pulselab.datasets.pure import PURELoader
from pulselab.datasets.ubfc import UBFCLoader

__all__ = [
    "DatasetNotFoundError",
    "DatasetSample",
    "MMPDLoader",
    "PURELoader",
    "UBFCLoader",
    "load_dataset",
]


def load_dataset(
    name: str,
    data_dir: str | Path,
    max_subjects: int | None = None,
) -> list[DatasetSample]:
    """Load dataset samples by name ('ubfc_rppg', 'pure', or 'mmpd')."""
    key = name.lower().strip()
    if key in ("ubfc", "ubfc_rppg"):
        return UBFCLoader(data_dir).load(max_subjects=max_subjects)
    if key == "pure":
        return PURELoader(data_dir).load(max_subjects=max_subjects)
    if key == "mmpd":
        return MMPDLoader(data_dir).load(max_subjects=max_subjects)
    raise ValueError(f"Unsupported dataset '{name}'. Expected one of: ubfc_rppg, pure, mmpd.")
