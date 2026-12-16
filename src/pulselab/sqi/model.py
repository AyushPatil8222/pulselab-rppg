"""Learned SQI classifier and subject-split coverage-vs-MAE evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pulselab.sqi.features import FEATURE_NAMES


@dataclass(frozen=True)
class SQIEvaluationResult:
    """Evaluation summary on held-out subjects."""

    n_train_windows: int
    n_test_windows: int
    n_train_subjects: int
    n_test_subjects: int
    overall_mae: float
    accepted_mae_non_poor: float
    accepted_mae_good_only: float
    non_poor_coverage: float
    good_coverage: float
    classifier_accuracy: float
    classifier_roc_auc: float
    coverage_curve: pd.DataFrame


class SQIClassifier:
    """Predicts probability that HR error exceeds `error_threshold_bpm`."""

    def __init__(self, seed: int = 42, error_threshold_bpm: float = 5.0) -> None:
        self.seed = seed
        self.error_threshold_bpm = error_threshold_bpm
        self.pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=seed,
                    ),
                ),
            ]
        )
        self._fitted = False

    def fit(self, X: np.ndarray, abs_error: np.ndarray) -> SQIClassifier:
        """Fit classifier on feature matrix X and target (abs_error > threshold)."""
        y = (np.asarray(abs_error, dtype=np.float64) > self.error_threshold_bpm).astype(int)
        if np.unique(y).size < 2:
            raise ValueError("Need both positive (error > 5 BPM) and negative samples to fit SQI.")
        self.pipeline.fit(np.asarray(X, dtype=np.float64), y)
        self._fitted = True
        return self

    def predict_bad_proba(self, X: np.ndarray) -> np.ndarray:
        """Return P(abs_error > error_threshold_bpm)."""
        if not self._fitted:
            raise RuntimeError("SQIClassifier must be fitted before calling predict_bad_proba.")
        return self.pipeline.predict_proba(np.asarray(X, dtype=np.float64))[:, 1]

    def predict_quality_score(self, X: np.ndarray) -> np.ndarray:
        """Return learned quality score in [0, 100] = 100 * (1 - P(bad))."""
        return 100.0 * (1.0 - self.predict_bad_proba(X))


def compute_coverage_vs_mae(
    quality_scores: np.ndarray,
    abs_errors: np.ndarray,
    n_points: int = 21,
) -> pd.DataFrame:
    """Compute MAE across rejection thresholds (coverage from 1.0 down to ~0.1)."""
    scores = np.asarray(quality_scores, dtype=np.float64)
    errs = np.asarray(abs_errors, dtype=np.float64)
    valid = np.isfinite(scores) & np.isfinite(errs)
    scores = scores[valid]
    errs = errs[valid]

    quantiles = np.linspace(0.0, 0.9, n_points)
    rows: list[dict[str, float]] = []
    for q in quantiles:
        thresh = float(np.quantile(scores, q))
        keep = scores >= thresh
        cov = float(np.mean(keep))
        mae = float(np.mean(errs[keep])) if np.any(keep) else float("nan")
        rows.append(
            {
                "threshold": thresh,
                "coverage": cov,
                "mae": mae,
                "n_kept": int(np.sum(keep)),
            }
        )
    return pd.DataFrame(rows)


def evaluate_sqi_subject_split(
    df: pd.DataFrame,
    seed: int = 42,
    test_size: float = 0.3,
    error_threshold_bpm: float = 5.0,
) -> SQIEvaluationResult:
    """Train & evaluate SQI using an honest subject-level split (never split by window)."""
    required = {*FEATURE_NAMES, "subject_id", "abs_error", "sqi_label", "sqi_score"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for SQI evaluation: {sorted(missing)}")

    clean_df = df.dropna(subset=[*FEATURE_NAMES, "abs_error", "subject_id"]).reset_index(drop=True)
    n_subjects = clean_df["subject_id"].nunique()
    if n_subjects < 2:
        raise ValueError(f"Need at least 2 subjects for subject-level split, got {n_subjects}.")

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(
        splitter.split(clean_df, groups=clean_df["subject_id"])
    )
    train_df = clean_df.iloc[train_idx].reset_index(drop=True)
    test_df = clean_df.iloc[test_idx].reset_index(drop=True)

    X_train = train_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    y_train_err = train_df["abs_error"].to_numpy(dtype=np.float64)
    X_test = test_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    y_test_err = test_df["abs_error"].to_numpy(dtype=np.float64)
    y_test_bad = (y_test_err > error_threshold_bpm).astype(int)

    clf = SQIClassifier(seed=seed, error_threshold_bpm=error_threshold_bpm)
    clf.fit(X_train, y_train_err)

    bad_proba = clf.predict_bad_proba(X_test)
    pred_bad = (bad_proba >= 0.5).astype(int)
    acc = float(accuracy_score(y_test_bad, pred_bad))
    roc_auc = (
        float(roc_auc_score(y_test_bad, bad_proba))
        if np.unique(y_test_bad).size == 2
        else float("nan")
    )

    overall_mae = float(np.mean(y_test_err))
    non_poor_mask = test_df["sqi_label"].to_numpy() != "POOR"
    good_mask = test_df["sqi_label"].to_numpy() == "GOOD"

    accepted_mae_non_poor = (
        float(np.mean(y_test_err[non_poor_mask])) if np.any(non_poor_mask) else float("nan")
    )
    accepted_mae_good_only = (
        float(np.mean(y_test_err[good_mask])) if np.any(good_mask) else float("nan")
    )

    learned_scores = clf.predict_quality_score(X_test)
    curve_df = compute_coverage_vs_mae(learned_scores, y_test_err)

    return SQIEvaluationResult(
        n_train_windows=len(train_df),
        n_test_windows=len(test_df),
        n_train_subjects=int(train_df["subject_id"].nunique()),
        n_test_subjects=int(test_df["subject_id"].nunique()),
        overall_mae=overall_mae,
        accepted_mae_non_poor=accepted_mae_non_poor,
        accepted_mae_good_only=accepted_mae_good_only,
        non_poor_coverage=float(np.mean(non_poor_mask)),
        good_coverage=float(np.mean(good_mask)),
        classifier_accuracy=acc,
        classifier_roc_auc=roc_auc,
        coverage_curve=curve_df,
    )


def plot_coverage_vs_mae(curve_df: pd.DataFrame, out_path: str | Path) -> Path:
    """Save coverage vs MAE trade-off plot."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=150)
    ax.plot(curve_df["coverage"] * 100.0, curve_df["mae"], marker="o", linewidth=2)
    ax.set_title("SQI Coverage vs HR Error (Held-Out Subjects)")
    ax.set_xlabel("Coverage (% of windows retained)")
    ax.set_ylabel("MAE (BPM)")
    ax.invert_xaxis()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def evaluation_to_dict(res: SQIEvaluationResult) -> dict[str, Any]:
    """Serialize SQIEvaluationResult summary fields to JSON-compatible dict."""
    return {
        "n_train_windows": res.n_train_windows,
        "n_test_windows": res.n_test_windows,
        "n_train_subjects": res.n_train_subjects,
        "n_test_subjects": res.n_test_subjects,
        "overall_mae": res.overall_mae,
        "accepted_mae_non_poor": res.accepted_mae_non_poor,
        "accepted_mae_good_only": res.accepted_mae_good_only,
        "non_poor_coverage": res.non_poor_coverage,
        "good_coverage": res.good_coverage,
        "classifier_accuracy": res.classifier_accuracy,
        "classifier_roc_auc": res.classifier_roc_auc,
    }
