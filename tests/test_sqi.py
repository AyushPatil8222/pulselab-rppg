"""Unit tests for Phase 2 Signal Quality Index (SQI)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from pulselab.sqi import (
    SQIClassifier,
    SQIFeatures,
    compute_motion_magnitude,
    compute_spectral_features,
    compute_window_sqi_features,
    evaluate_sqi_subject_split,
    plot_coverage_vs_mae,
    score_sqi_rules,
)


def test_spectral_features_clean_vs_noise() -> None:
    fps = 30.0
    t = np.arange(900) / fps
    clean_bvp = np.sin(2.0 * np.pi * 1.2 * t)
    rng = np.random.default_rng(42)
    noisy_bvp = rng.normal(0.0, 1.0, size=900)

    snr_clean, dom_clean = compute_spectral_features(clean_bvp, fps=fps)
    snr_noisy, dom_noisy = compute_spectral_features(noisy_bvp, fps=fps)
    assert snr_clean > snr_noisy
    assert dom_clean > dom_noisy


def test_motion_magnitude_static_vs_moving() -> None:
    static = np.tile([0.5, 0.5], (30, 1))
    moving = np.column_stack([np.linspace(0.4, 0.7, 30), np.full(30, 0.5)])
    assert compute_motion_magnitude(static) == 0.0
    assert compute_motion_magnitude(moving) > 0.005


def test_rule_based_sqi_labels_and_face_gate() -> None:
    good_feat = SQIFeatures(
        spectral_peak_snr=8.0,
        peak_dominance_ratio=4.5,
        inter_method_agreement_bpm=1.0,
        face_detection_confidence=1.0,
        motion_magnitude=0.002,
    )
    good_res = score_sqi_rules(good_feat)
    assert good_res.label == "GOOD"
    assert good_res.score >= 70.0

    # Low face confidence must force POOR even if other metrics look decent
    no_face = SQIFeatures(
        spectral_peak_snr=8.0,
        peak_dominance_ratio=4.5,
        inter_method_agreement_bpm=1.0,
        face_detection_confidence=0.2,
        motion_magnitude=0.002,
    )
    poor_res = score_sqi_rules(no_face)
    assert poor_res.label == "POOR"
    assert poor_res.score <= 35.0


def test_compute_window_sqi_features_end_to_end() -> None:
    fps = 30.0
    t = np.arange(300) / fps
    bvp = np.sin(2.0 * np.pi * 1.2 * t)
    feat = compute_window_sqi_features(
        bvp=bvp,
        fps=fps,
        hr_pos=72.0,
        hr_neural=73.0,
        face_confidence=np.ones(300),
        roi_centers=np.tile([0.5, 0.5], (300, 1)),
    )
    assert feat.inter_method_agreement_bpm == 1.0
    assert feat.face_detection_confidence == 1.0
    assert feat.motion_magnitude == 0.0


def test_subject_split_sqi_evaluation_reduces_mae(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    rows = []
    for s_idx in range(10):
        subj = f"subject_{s_idx}"
        for w in range(30):
            is_bad = w >= 15
            snr = rng.normal(-3.0 if is_bad else 7.0, 1.0)
            dom = rng.uniform(1.0, 1.4) if is_bad else rng.uniform(3.0, 6.0)
            agree = rng.uniform(10.0, 20.0) if is_bad else rng.uniform(0.5, 2.5)
            conf = rng.uniform(0.3, 0.6) if is_bad else rng.uniform(0.9, 1.0)
            motion = rng.uniform(0.02, 0.05) if is_bad else rng.uniform(0.001, 0.004)
            err = rng.uniform(7.0, 18.0) if is_bad else rng.uniform(0.5, 3.0)
            feat = SQIFeatures(snr, dom, agree, conf, motion)
            res = score_sqi_rules(feat)
            rows.append(
                {
                    "subject_id": subj,
                    "spectral_peak_snr": snr,
                    "peak_dominance_ratio": dom,
                    "inter_method_agreement_bpm": agree,
                    "face_detection_confidence": conf,
                    "motion_magnitude": motion,
                    "sqi_score": res.score,
                    "sqi_label": res.label,
                    "abs_error": err,
                }
            )
    df = pd.DataFrame(rows)
    ev = evaluate_sqi_subject_split(df, seed=42, test_size=0.3)
    assert ev.n_train_subjects + ev.n_test_subjects == 10
    assert ev.accepted_mae_non_poor < ev.overall_mae
    assert ev.classifier_roc_auc > 0.9

    plot_path = plot_coverage_vs_mae(ev.coverage_curve, tmp_path / "cov.png")
    assert plot_path.exists()

    # Also verify SQIClassifier direct API
    clf = SQIClassifier(seed=42).fit(
        df[
            [
                "spectral_peak_snr",
                "peak_dominance_ratio",
                "inter_method_agreement_bpm",
                "face_detection_confidence",
                "motion_magnitude",
            ]
        ].to_numpy(),
        df["abs_error"].to_numpy(),
    )
    scores = clf.predict_quality_score(
        df[
            [
                "spectral_peak_snr",
                "peak_dominance_ratio",
                "inter_method_agreement_bpm",
                "face_detection_confidence",
                "motion_magnitude",
            ]
        ].to_numpy()
    )
    assert np.all((scores >= 0.0) & (scores <= 100.0))
