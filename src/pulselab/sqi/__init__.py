"""Signal Quality Index (SQI) features, rule-based scorer, and learned classifier."""

from pulselab.sqi.features import (
    FEATURE_NAMES,
    SQIFeatures,
    compute_motion_magnitude,
    compute_spectral_features,
    compute_window_sqi_features,
)
from pulselab.sqi.model import (
    SQIClassifier,
    SQIEvaluationResult,
    compute_coverage_vs_mae,
    evaluate_sqi_subject_split,
    evaluation_to_dict,
    plot_coverage_vs_mae,
)
from pulselab.sqi.rules import SQILabel, SQIResult, score_sqi_rules

__all__ = [
    "FEATURE_NAMES",
    "SQIClassifier",
    "SQIEvaluationResult",
    "SQIFeatures",
    "SQILabel",
    "SQIResult",
    "compute_coverage_vs_mae",
    "compute_motion_magnitude",
    "compute_spectral_features",
    "compute_window_sqi_features",
    "evaluate_sqi_subject_split",
    "evaluation_to_dict",
    "plot_coverage_vs_mae",
    "score_sqi_rules",
]
