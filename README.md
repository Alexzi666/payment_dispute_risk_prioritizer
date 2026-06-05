# Payment Dispute Risk Prioritizer

## Project overview

This repository is a focused research prototype for **risk-aware payment dispute prioritization**. It simulates a realistic post-payment dispute environment where a platform receives chargeback or account-takeover-related cases from multiple payment channels, extracts structured risk signals, and decides which cases should be prioritized for auto-representment or manual review.

The prototype is intentionally narrow: it does **not** attempt to build a full fraud platform. It studies one technical problem: whether a lightweight, interpretable machine learning pipeline can improve dispute triage over a simple rule-based baseline while staying reproducible on a laptop.

## Research problem

Digital commerce platforms process large volumes of payment disputes, chargebacks, and suspected account takeover cases. Operations teams cannot review every case with equal urgency, while poor prioritization can increase financial loss, customer harm, and downstream operational burden.

This project asks:

> Can a lightweight risk scoring model prioritize high-loss, high-likelihood payment dispute cases more effectively than a transparent rule-based baseline?

The experiment compares:

1. **Baseline method:** deterministic rules based on transaction amount, dispute reason, channel type, account age, and evidence completeness.
2. **Improved method:** a scikit-learn Gradient Boosting classifier with calibrated threshold selection and cost-aware evaluation.

## Why the topic matters

Payment fraud, chargeback abuse, and account takeover disputes affect consumer trust, merchant sustainability, and the reliability of digital commerce infrastructure. Better prioritization can help teams focus limited review capacity on cases where intervention is most likely to reduce avoidable loss.

The project is designed as an applied analytics research prototype: small enough to run locally, but structured enough to demonstrate data generation, preprocessing, modeling, evaluation, visualization, and methodology documentation.

## Repository structure

```text
payment_dispute_risk_prioritizer/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    __init__.py
    data_generator.py
    preprocessing.py
    baseline.py
    model.py
    evaluation.py
    visualization.py
  experiments/
    run_experiment.py
  docs/
    methodology.md
    limitations.md
    research_positioning.md
  tests/
    test_basic.py
```

## Installation

```bash
git clone <your-repo-url>
cd payment_dispute_risk_prioritizer
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

## Quick start

Run the full reproducible experiment:

```bash
python experiments/run_experiment.py
```

Run tests:

```bash
pytest
```

## Methodology summary

The experiment generates synthetic payment dispute records with realistic feature groups:

- Transaction and merchant signals: amount, merchant category, region, refund history.
- Account signals: account age, prior disputes, login anomaly score.
- Channel signals: webhook, email, SFTP, and API ingestion paths.
- Evidence signals: receipt availability, delivery confirmation, customer communication, device consistency.
- Text-derived signals: dispute email length, urgency keywords, contradiction count.

The baseline uses fixed rules that mimic a transparent operations playbook. The improved model uses a Gradient Boosting classifier trained on the synthetic features. Evaluation focuses on both standard machine learning metrics and operational metrics:

- ROC-AUC
- Average precision
- F1 score
- Recall at top review capacity
- Estimated avoided loss among reviewed cases
- Review efficiency lift over random selection

## Example output

After running the experiment, the console prints a comparison similar to:

```text
=== Payment Dispute Risk Prioritization Results ===
Baseline rule score
  ROC-AUC: 0.74
  Average precision: 0.52
  F1: 0.49
  Recall@20% review capacity: 0.42
  Estimated avoided loss at capacity: $83,000

Improved ML risk model
  ROC-AUC: 0.88
  Average precision: 0.71
  F1: 0.63
  Recall@20% review capacity: 0.66
  Estimated avoided loss at capacity: $129,000
```

Exact values may vary slightly depending on Python and library versions, but the experiment uses a fixed random seed for reproducibility.

Generated outputs are saved under `outputs/`:

```text
outputs/
  metrics_summary.csv
  risk_score_distribution.png
  capacity_curve.png
  feature_importance.png
```

## Limitations

This is a research prototype using synthetic data. It is not a production fraud system, does not connect to payment processors, and should not be used to make real customer decisions. The synthetic data is designed to support reproducible experimentation, not to represent any specific company, platform, or protected population.

## Future work

Potential extensions include:

- Replace synthetic data with properly governed public or internal benchmark data.
- Add fairness and adverse-impact checks across regions or merchant categories.
- Add time-based validation to simulate model drift across shopping seasons.
- Add human-in-the-loop review simulation for analyst feedback.
- Extend the pipeline to parse real dispute evidence documents under privacy-preserving constraints.

## Disclaimer

This repository is a research prototype for applied software engineering and risk analytics. It is not legal, financial, compliance, or production fraud-detection advice.
