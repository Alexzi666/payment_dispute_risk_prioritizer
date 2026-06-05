"""Improved lightweight ML model for dispute risk scoring."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import f1_score, precision_recall_curve
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor


def build_ml_pipeline(random_state: int = 42) -> Pipeline:
    """Build the improved scikit-learn pipeline.

    Gradient Boosting is used because it handles nonlinear interactions while
    remaining lightweight enough for laptop-scale experimentation.
    """
    model = GradientBoostingClassifier(
        n_estimators=160,
        learning_rate=0.045,
        max_depth=3,
        subsample=0.92,
        random_state=random_state,
    )
    return Pipeline(steps=[("preprocessor", build_preprocessor()), ("classifier", model)])


def select_threshold_by_f1(y_true: np.ndarray, risk_scores: np.ndarray) -> float:
    """Choose a classification threshold using F1 on available scores."""
    precision, recall, thresholds = precision_recall_curve(y_true, risk_scores)
    if len(thresholds) == 0:
        return 0.5
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.nanargmax(f1))])


def select_threshold_by_capacity(risk_scores: np.ndarray, review_capacity: float) -> float:
    """Choose threshold so approximately a fixed share of cases is reviewed."""
    if not 0 < review_capacity < 1:
        raise ValueError("review_capacity must be between 0 and 1")
    return float(np.quantile(risk_scores, 1.0 - review_capacity))
