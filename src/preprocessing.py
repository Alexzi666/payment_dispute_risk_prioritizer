"""Preprocessing helpers for payment dispute risk experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET = "high_risk_outcome"
LOSS = "estimated_loss"
ID_COL = "case_id"

CATEGORICAL_FEATURES: List[str] = [
    "channel",
    "dispute_reason",
    "merchant_category",
    "region",
]

NUMERIC_FEATURES: List[str] = [
    "amount",
    "account_age_days",
    "prior_disputes_180d",
    "login_anomaly_score",
    "refund_count_90d",
    "merchant_prior_loss_rate",
    "has_receipt",
    "has_delivery_confirmation",
    "has_customer_messages",
    "device_consistency",
    "email_length",
    "urgency_keyword_count",
    "contradiction_count",
]


@dataclass
class SplitData:
    """Container for train/test splits and metadata."""

    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    loss_test: pd.Series


def build_preprocessor() -> ColumnTransformer:
    """Create a reusable sklearn preprocessing object."""
    return ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ]
    )


def split_dataset(df: pd.DataFrame, test_size: float = 0.30, random_state: int = 42) -> SplitData:
    """Split data into train/test partitions with stratified labels."""
    features = CATEGORICAL_FEATURES + NUMERIC_FEATURES
    x = df[features]
    y = df[TARGET]
    loss = df[LOSS]

    x_train, x_test, y_train, y_test, _, loss_test = train_test_split(
        x,
        y,
        loss,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return SplitData(x_train=x_train, x_test=x_test, y_train=y_train, y_test=y_test, loss_test=loss_test)


def get_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    """Return transformed feature names for fitted preprocessors."""
    names = preprocessor.get_feature_names_out()
    return [name.replace("categorical__", "").replace("numeric__", "") for name in names]
