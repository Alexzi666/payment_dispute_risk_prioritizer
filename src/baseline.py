"""Transparent rule-based baseline for payment dispute prioritization."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin


class RuleBasedDisputePrioritizer(BaseEstimator, ClassifierMixin):
    """A deterministic operations-style baseline.

    The baseline converts a small set of intuitive signals into a normalized
    score. It is intentionally simple and auditable.
    """

    def fit(self, x: pd.DataFrame, y: pd.Series | None = None):
        self.classes_ = np.array([0, 1])
        return self

    def score_cases(self, x: pd.DataFrame) -> np.ndarray:
        """Compute baseline risk scores between 0 and 1."""
        score = np.zeros(len(x), dtype=float)
        score += np.where(x["amount"] > 120, 0.18, 0.0)
        score += np.where(x["amount"] > 260, 0.12, 0.0)
        score += np.where(x["account_age_days"] < 60, 0.14, 0.0)
        score += np.minimum(x["prior_disputes_180d"].to_numpy() * 0.08, 0.22)
        score += x["login_anomaly_score"].to_numpy() * 0.22
        score += np.where(x["dispute_reason"] == "fraud_no_auth", 0.14, 0.0)
        score += np.where(x["channel"].isin(["email", "sftp"]), 0.08, 0.0)
        score += np.where(x["has_receipt"] == 0, 0.06, 0.0)
        score += np.where(x["has_delivery_confirmation"] == 0, 0.06, 0.0)
        score += np.minimum(x["contradiction_count"].to_numpy() * 0.05, 0.15)
        return np.clip(score, 0.0, 1.0)

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        risk = self.score_cases(x)
        return np.column_stack([1.0 - risk, risk])

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return (self.score_cases(x) >= 0.5).astype(int)
