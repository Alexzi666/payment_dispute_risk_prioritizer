"""Evaluation metrics for dispute prioritization experiments."""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score


@dataclass
class Metrics:
    """Model performance and operational prioritization metrics."""

    model_name: str
    roc_auc: float
    average_precision: float
    precision: float
    recall: float
    f1: float
    recall_at_capacity: float
    avoided_loss_at_capacity: float
    review_efficiency_lift: float

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_scores(
    model_name: str,
    y_true: np.ndarray,
    risk_scores: np.ndarray,
    estimated_loss: np.ndarray,
    threshold: float = 0.5,
    review_capacity: float = 0.20,
) -> Metrics:
    """Compute standard and operations-oriented metrics."""
    y_pred = (risk_scores >= threshold).astype(int)
    capacity_count = max(1, int(len(risk_scores) * review_capacity))
    ranked_indices = np.argsort(risk_scores)[::-1]
    selected = ranked_indices[:capacity_count]

    positives = max(1, int(y_true.sum()))
    recall_at_capacity = float(y_true[selected].sum() / positives)
    avoided_loss = float(np.sum(estimated_loss[selected] * y_true[selected]))

    random_expected_loss = float(np.mean(estimated_loss * y_true) * capacity_count)
    lift = avoided_loss / max(random_expected_loss, 1e-9)

    return Metrics(
        model_name=model_name,
        roc_auc=float(roc_auc_score(y_true, risk_scores)),
        average_precision=float(average_precision_score(y_true, risk_scores)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        recall_at_capacity=recall_at_capacity,
        avoided_loss_at_capacity=avoided_loss,
        review_efficiency_lift=float(lift),
    )


def metrics_to_frame(metrics: list[Metrics]) -> pd.DataFrame:
    """Convert metric objects to a tidy DataFrame."""
    return pd.DataFrame([m.to_dict() for m in metrics])


def build_capacity_curve(y_true: np.ndarray, risk_scores: np.ndarray, estimated_loss: np.ndarray) -> pd.DataFrame:
    """Compute avoided loss and recall as review capacity increases."""
    rows = []
    n = len(y_true)
    ranked = np.argsort(risk_scores)[::-1]
    positives = max(1, int(y_true.sum()))
    for capacity in np.linspace(0.05, 0.50, 10):
        k = max(1, int(n * capacity))
        selected = ranked[:k]
        rows.append(
            {
                "review_capacity": capacity,
                "recall": float(y_true[selected].sum() / positives),
                "avoided_loss": float(np.sum(estimated_loss[selected] * y_true[selected])),
            }
        )
    return pd.DataFrame(rows)
