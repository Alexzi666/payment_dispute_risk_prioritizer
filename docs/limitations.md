# Limitations

## Synthetic data only

This project uses synthetic data. The generated data is useful for reproducible experimentation, but it does not prove that the same performance would appear on real dispute data.

## Simplified operational workflow

The prototype studies prioritization only. A real payment dispute system would also include identity verification, policy engines, evidence retrieval, processor-specific integrations, analyst tooling, audit trails, and compliance controls.

## No customer-level decisioning

The model is designed to rank dispute cases for research purposes. It should not be used to deny service, determine eligibility, or make real decisions about customers or merchants.

## Limited feature set

The synthetic features are plausible but simplified. Real systems may include richer device intelligence, graph features, payment processor response codes, merchant history, delivery records, and analyst notes.

## No fairness or drift analysis yet

The current prototype does not include fairness checks, adverse impact analysis, or time-based model drift evaluation. These would be necessary before any serious applied deployment.

## No privacy-preserving evidence parsing

The project includes text-derived synthetic features but does not parse real dispute emails, attachments, receipts, or customer communications. Future versions could explore privacy-preserving document processing with carefully governed data.
