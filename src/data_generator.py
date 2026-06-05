"""Synthetic data generator for payment dispute risk prioritization.

The generator creates reproducible records that resemble operational payment
dispute cases without using real customer, merchant, or platform data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


CHANNELS = ["api", "webhook", "email", "sftp"]
REASONS = [
    "fraud_no_auth",
    "product_not_received",
    "duplicate_charge",
    "credit_not_processed",
    "service_not_as_described",
]
MERCHANT_CATEGORIES = ["electronics", "fashion", "marketplace", "digital_goods", "home"]
REGIONS = ["US", "EU", "LATAM", "JP"]


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def generate_synthetic_disputes(n_samples: int = 6000, random_state: int = 42) -> pd.DataFrame:
    """Generate synthetic payment dispute cases.

    Parameters
    ----------
    n_samples:
        Number of synthetic dispute records to generate.
    random_state:
        Seed for reproducible output.

    Returns
    -------
    pandas.DataFrame
        A dataset with structured risk signals, an outcome label, and an
        estimated financial loss amount.
    """
    rng = np.random.default_rng(random_state)

    channel = rng.choice(CHANNELS, size=n_samples, p=[0.38, 0.32, 0.18, 0.12])
    reason = rng.choice(REASONS, size=n_samples, p=[0.34, 0.24, 0.15, 0.13, 0.14])
    merchant_category = rng.choice(MERCHANT_CATEGORIES, size=n_samples)
    region = rng.choice(REGIONS, size=n_samples, p=[0.55, 0.22, 0.13, 0.10])

    amount = rng.lognormal(mean=4.1, sigma=0.75, size=n_samples).round(2)
    account_age_days = rng.gamma(shape=2.0, scale=170, size=n_samples).astype(int)
    prior_disputes_180d = rng.poisson(lam=0.45, size=n_samples)
    login_anomaly_score = rng.beta(a=1.7, b=4.0, size=n_samples)
    refund_count_90d = rng.poisson(lam=0.8, size=n_samples)
    merchant_prior_loss_rate = rng.beta(a=1.3, b=8.0, size=n_samples)

    has_receipt = rng.binomial(1, 0.74, size=n_samples)
    has_delivery_confirmation = rng.binomial(1, 0.67, size=n_samples)
    has_customer_messages = rng.binomial(1, 0.52, size=n_samples)
    device_consistency = rng.beta(a=5.5, b=1.8, size=n_samples)

    email_length = np.where(
        channel == "email",
        rng.normal(loc=900, scale=330, size=n_samples),
        rng.normal(loc=260, scale=120, size=n_samples),
    )
    email_length = np.maximum(email_length, 40).round().astype(int)
    urgency_keyword_count = rng.poisson(lam=np.where(channel == "email", 2.2, 0.7), size=n_samples)
    contradiction_count = rng.poisson(lam=0.45 + 1.2 * login_anomaly_score, size=n_samples)

    # Latent risk model used only to generate labels. It intentionally mixes
    # financial, account, channel, and evidence signals.
    risk_logit = (
        -2.2
        + 0.012 * np.minimum(amount, 500)
        - 0.0022 * np.minimum(account_age_days, 900)
        + 0.62 * prior_disputes_180d
        + 2.3 * login_anomaly_score
        + 0.38 * refund_count_90d
        + 2.8 * merchant_prior_loss_rate
        - 0.75 * has_receipt
        - 0.55 * has_delivery_confirmation
        - 0.42 * device_consistency
        + 0.22 * urgency_keyword_count
        + 0.48 * contradiction_count
        + np.where(reason == "fraud_no_auth", 0.85, 0.0)
        + np.where(reason == "duplicate_charge", -0.28, 0.0)
        + np.where(channel == "email", 0.34, 0.0)
        + np.where(channel == "sftp", 0.18, 0.0)
        + np.where(merchant_category == "digital_goods", 0.35, 0.0)
    )

    true_loss_probability = sigmoid(risk_logit)
    high_risk_outcome = rng.binomial(1, true_loss_probability, size=n_samples)

    base_loss = amount * rng.uniform(0.6, 1.35, size=n_samples)
    operational_cost = rng.normal(loc=22, scale=6, size=n_samples).clip(5, 50)
    estimated_loss = np.where(high_risk_outcome == 1, base_loss + operational_cost, base_loss * 0.18)

    return pd.DataFrame(
        {
            "case_id": [f"case_{i:06d}" for i in range(n_samples)],
            "channel": channel,
            "dispute_reason": reason,
            "merchant_category": merchant_category,
            "region": region,
            "amount": amount,
            "account_age_days": account_age_days,
            "prior_disputes_180d": prior_disputes_180d,
            "login_anomaly_score": login_anomaly_score.round(4),
            "refund_count_90d": refund_count_90d,
            "merchant_prior_loss_rate": merchant_prior_loss_rate.round(4),
            "has_receipt": has_receipt,
            "has_delivery_confirmation": has_delivery_confirmation,
            "has_customer_messages": has_customer_messages,
            "device_consistency": device_consistency.round(4),
            "email_length": email_length,
            "urgency_keyword_count": urgency_keyword_count,
            "contradiction_count": contradiction_count,
            "high_risk_outcome": high_risk_outcome,
            "estimated_loss": estimated_loss.round(2),
        }
    )


if __name__ == "__main__":
    data = generate_synthetic_disputes()
    print(data.head())
    print(data["high_risk_outcome"].mean())
