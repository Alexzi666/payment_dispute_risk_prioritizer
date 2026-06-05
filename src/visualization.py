"""Visualization utilities for experiment outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_risk_score_distribution(scores: dict[str, np.ndarray], output_path: str | Path) -> None:
    """Plot risk score distributions for competing methods."""
    plt.figure(figsize=(8, 5))
    for name, values in scores.items():
        plt.hist(values, bins=35, alpha=0.45, label=name, density=True)
    plt.xlabel("Risk score")
    plt.ylabel("Density")
    plt.title("Risk score distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_capacity_curve(curves: dict[str, pd.DataFrame], output_path: str | Path) -> None:
    """Plot recall as manual review capacity increases."""
    plt.figure(figsize=(8, 5))
    for name, frame in curves.items():
        plt.plot(frame["review_capacity"], frame["recall"], marker="o", label=name)
    plt.xlabel("Review capacity share")
    plt.ylabel("Recall of high-risk cases")
    plt.title("Capacity-constrained prioritization curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_feature_importance(feature_names: list[str], importances: np.ndarray, output_path: str | Path, top_n: int = 15) -> None:
    """Plot top feature importances from the improved model."""
    order = np.argsort(importances)[::-1][:top_n]
    selected_names = [feature_names[i] for i in order]
    selected_values = importances[order]

    plt.figure(figsize=(9, 6))
    plt.barh(range(len(selected_names)), selected_values)
    plt.yticks(range(len(selected_names)), selected_names)
    plt.gca().invert_yaxis()
    plt.xlabel("Importance")
    plt.title("Top model feature importances")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()
