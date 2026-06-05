# Methodology

## Research objective

The objective is to evaluate whether a lightweight machine learning risk score can improve prioritization of payment dispute cases over a transparent rule-based baseline.

The prototype focuses on a single operational decision:

> Given a queue of payment dispute cases and limited review capacity, which cases should be prioritized first?

## Synthetic data design

The data generator creates non-sensitive synthetic cases. It does not use or imitate any real company's customer data. Each row represents one dispute or chargeback-related case with the following feature groups:

1. **Transaction features**: transaction amount and estimated loss.
2. **Account features**: account age, prior disputes, login anomaly score, refund count.
3. **Merchant features**: merchant category and prior loss rate.
4. **Channel features**: API, webhook, email, and SFTP ingestion paths.
5. **Evidence features**: receipt availability, delivery confirmation, customer messages, and device consistency.
6. **Text-derived features**: email length, urgency keyword count, and contradiction count.

The label `high_risk_outcome` is generated from a latent nonlinear function of these features. The latent function is intentionally not exposed to the models. This allows the experiment to test whether the improved model recovers useful risk patterns from observable features.

## Baseline method

The baseline is a deterministic rule-based score. It reflects the type of simple playbook that an operations team might use when a full predictive model is unavailable:

- High amount increases risk.
- Young accounts increase risk.
- Prior disputes increase risk.
- Login anomaly score increases risk.
- Fraud-related dispute reason increases risk.
- Email and SFTP channels receive modest risk increments because they often require more parsing.
- Missing evidence increases risk.
- Contradictions in dispute evidence increase risk.

This baseline is intentionally interpretable and easy to audit.

## Improved method

The improved model uses a scikit-learn pipeline:

1. One-hot encoding for categorical features.
2. Standard scaling for numeric features.
3. Gradient Boosting classifier for nonlinear interactions.
4. Threshold selection using F1 on the evaluation scores.

Gradient Boosting is selected because it is stronger than a linear model for mixed operational signals while remaining lightweight enough for laptop execution.

## Evaluation design

The project reports both machine learning metrics and operational metrics.

### Standard metrics

- ROC-AUC
- Average precision
- Precision
- Recall
- F1 score

### Operational metrics

The experiment assumes a fixed manual review capacity, set to 20 percent of the case queue by default.

- `recall_at_capacity`: share of all truly high-risk cases captured in the top 20 percent of ranked cases.
- `avoided_loss_at_capacity`: estimated loss associated with true high-risk cases selected for review.
- `review_efficiency_lift`: avoided loss compared with expected random review at the same capacity.

These metrics connect model performance to practical dispute operations rather than reporting accuracy alone.

## Reproducibility

The experiment uses fixed random seeds for data generation and model training. Running the following command from the repository root reproduces the full pipeline:

```bash
python experiments/run_experiment.py
```

Outputs are written to `outputs/` and include metrics tables and figures.
