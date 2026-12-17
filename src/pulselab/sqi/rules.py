"""Transparent rule-based Signal Quality Index (0-100 + GOOD/FAIR/POOR)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from pulselab.sqi.features import SQIFeatures

SQILabel = Literal["GOOD", "FAIR", "POOR"]


@dataclass(frozen=True)
class SQIResult:
    """Rule-based SQI output for a window."""

    score: float
    label: SQILabel
    reasons: tuple[str, ...]


def _linear_score(value: float, low: float, high: float, max_pts: float) -> float:
    if not np.isfinite(value):
        return 0.0
    ratio = float(np.clip((value - low) / (high - low), 0.0, 1.0))
    return ratio * max_pts


def score_sqi_rules(features: SQIFeatures) -> SQIResult:
    """Compute a transparent 0-100 SQI score and GOOD/FAIR/POOR label."""
    reasons: list[str] = []

    snr_pts = _linear_score(features.spectral_peak_snr, low=-6.0, high=6.0, max_pts=30.0)
    dom_pts = _linear_score(features.peak_dominance_ratio, low=1.0, high=4.0, max_pts=20.0)
    agree_pts = _linear_score(
        15.0 - features.inter_method_agreement_bpm, low=0.0, high=15.0, max_pts=25.0
    )
    face_pts = _linear_score(features.face_detection_confidence, low=0.0, high=1.0, max_pts=15.0)
    motion_pts = _linear_score(
        0.045 - features.motion_magnitude, low=0.0, high=0.045, max_pts=10.0
    )

    score = snr_pts + dom_pts + agree_pts + face_pts + motion_pts

    if features.spectral_peak_snr < 0.0:
        reasons.append("Low spectral peak SNR")
    if features.peak_dominance_ratio < 1.5:
        reasons.append("Ambiguous spectral peaks")
    if features.inter_method_agreement_bpm > 8.0:
        reasons.append("POS vs neural disagreement")
    if features.motion_magnitude > 0.015:
        reasons.append("Excessive ROI motion")
    if features.face_detection_confidence < 0.5:
        reasons.append("Low face detection confidence")
        score = min(score, 35.0)

    score = float(np.clip(round(score, 1), 0.0, 100.0))
    if score >= 70.0:
        label: SQILabel = "GOOD"
    elif score >= 40.0:
        label = "FAIR"
    else:
        label = "POOR"

    return SQIResult(score=score, label=label, reasons=tuple(reasons))
