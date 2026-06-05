"""Run the reproducible payment dispute risk prioritization experiment."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow `python experiments/run_experiment.py` from the repository root.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from src.baseline import RuleBasedDisputePrioritizer
from src.data_generator import generate_synthetic_disputes
from src.evaluation import build_capacity_curve, evaluate_scores, metrics_to_frame
from src.model import build_ml_pipeline, select_threshold_by_f1
from src.preprocessing import get_feature_names, split_dataset
from src.visualization import plot_capacity_curve, plot_feature_importance, plot_risk_score_distribution


def main() -> None:
    """Execute data generation, training, evaluation, and output writing."""
    output_dir = ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    data = generate_synthetic_disputes(n_samples=6500, random_state=42)
    split = split_dataset(data, test_size=0.30, random_state=42)

    baseline = RuleBasedDisputePrioritizer().fit(split.x_train, split.y_train)
    baseline_scores = baseline.predict_proba(split.x_test)[:, 1]

    model = build_ml_pipeline(random_state=42)
    model.fit(split.x_train, split.y_train)
    ml_scores = model.predict_proba(split.x_test)[:, 1]
    ml_threshold = select_threshold_by_f1(split.y_test.to_numpy(), ml_scores)

    baseline_metrics = evaluate_scores(
        "Baseline rule score",
        split.y_test.to_numpy(),
        baseline_scores,
        split.loss_test.to_numpy(),
        threshold=0.50,
        review_capacity=0.20,
    )
    ml_metrics = evaluate_scores(
        "Improved ML risk model",
        split.y_test.to_numpy(),
        ml_scores,
        split.loss_test.to_numpy(),
        threshold=ml_threshold,
        review_capacity=0.20,
    )

    metrics = metrics_to_frame([baseline_metrics, ml_metrics])
    metrics.to_csv(output_dir / "metrics_summary.csv", index=False)

    baseline_curve = build_capacity_curve(split.y_test.to_numpy(), baseline_scores, split.loss_test.to_numpy())
    ml_curve = build_capacity_curve(split.y_test.to_numpy(), ml_scores, split.loss_test.to_numpy())
    baseline_curve.to_csv(output_dir / "baseline_capacity_curve.csv", index=False)
    ml_curve.to_csv(output_dir / "ml_capacity_curve.csv", index=False)

    plot_risk_score_distribution(
        {"Baseline rule score": baseline_scores, "Improved ML risk model": ml_scores},
        output_dir / "risk_score_distribution.png",
    )
    plot_capacity_curve(
        {"Baseline rule score": baseline_curve, "Improved ML risk model": ml_curve},
        output_dir / "capacity_curve.png",
    )

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    feature_names = get_feature_names(preprocessor)
    plot_feature_importance(feature_names, classifier.feature_importances_, output_dir / "feature_importance.png")

    print("=== Payment Dispute Risk Prioritization Results ===")
    for _, row in metrics.iterrows():
        print(row["model_name"])
        print(f"  ROC-AUC: {row['roc_auc']:.3f}")
        print(f"  Average precision: {row['average_precision']:.3f}")
        print(f"  Precision: {row['precision']:.3f}")
        print(f"  Recall: {row['recall']:.3f}")
        print(f"  F1: {row['f1']:.3f}")
        print(f"  Recall@20% review capacity: {row['recall_at_capacity']:.3f}")
        print(f"  Estimated avoided loss at capacity: ${row['avoided_loss_at_capacity']:,.0f}")
        print(f"  Review efficiency lift: {row['review_efficiency_lift']:.2f}x")
        print()

    print(f"Outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
