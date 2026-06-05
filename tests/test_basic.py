"""Basic tests for the payment dispute risk prioritizer."""

from __future__ import annotations

import numpy as np

from src.baseline import RuleBasedDisputePrioritizer
from src.data_generator import generate_synthetic_disputes
from src.evaluation import evaluate_scores
from src.model import build_ml_pipeline
from src.preprocessing import TARGET, split_dataset


def test_data_generator_has_expected_columns() -> None:
    df = generate_synthetic_disputes(n_samples=100, random_state=7)
    assert len(df) == 100
    assert TARGET in df.columns
    assert "estimated_loss" in df.columns
    assert set(df[TARGET].unique()).issubset({0, 1})


def test_baseline_scores_are_probabilities() -> None:
    df = generate_synthetic_disputes(n_samples=120, random_state=7)
    split = split_dataset(df, test_size=0.25, random_state=7)
    baseline = RuleBasedDisputePrioritizer().fit(split.x_train, split.y_train)
    scores = baseline.predict_proba(split.x_test)[:, 1]
    assert np.all(scores >= 0)
    assert np.all(scores <= 1)


def test_ml_pipeline_runs_end_to_end() -> None:
    df = generate_synthetic_disputes(n_samples=240, random_state=11)
    split = split_dataset(df, test_size=0.30, random_state=11)
    model = build_ml_pipeline(random_state=11)
    model.fit(split.x_train, split.y_train)
    scores = model.predict_proba(split.x_test)[:, 1]
    metrics = evaluate_scores(
        "test model",
        split.y_test.to_numpy(),
        scores,
        split.loss_test.to_numpy(),
        threshold=0.5,
        review_capacity=0.2,
    )
    assert 0 <= metrics.roc_auc <= 1
    assert metrics.avoided_loss_at_capacity >= 0
