"""Paired forecast comparison tests."""

from __future__ import annotations

from itertools import combinations

import numpy as np
from numpy.typing import NDArray
from scipy import stats


def diebold_mariano(
    loss_model_a: NDArray[np.floating],
    loss_model_b: NDArray[np.floating],
    *,
    max_lag: int = 0,
) -> dict[str, float]:
    """Two-sided Diebold-Mariano test with a Newey-West HAC variance."""

    loss_a = np.asarray(loss_model_a, dtype=float)
    loss_b = np.asarray(loss_model_b, dtype=float)
    if loss_a.shape != loss_b.shape or loss_a.ndim != 1:
        raise ValueError("loss arrays must be one-dimensional and equally shaped")
    if max_lag < 0:
        raise ValueError("max_lag must be non-negative")
    difference = loss_a - loss_b
    n = difference.size
    if n < 3:
        raise ValueError("at least three paired losses are required")
    mean_difference = float(difference.mean())
    centered = difference - mean_difference
    long_run_variance = float(np.dot(centered, centered) / n)
    for lag in range(1, min(max_lag, n - 1) + 1):
        weight = 1.0 - lag / (max_lag + 1.0)
        covariance = float(np.dot(centered[lag:], centered[:-lag]) / n)
        long_run_variance += 2.0 * weight * covariance
    variance_of_mean = max(long_run_variance / n, np.finfo(float).eps)
    statistic = mean_difference / np.sqrt(variance_of_mean)
    p_value = float(2.0 * stats.t.sf(abs(statistic), df=n - 1))
    return {
        "mean_loss_difference": mean_difference,
        "statistic": float(statistic),
        "p_value": p_value,
        "n_origins": float(n),
    }


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjustment for a family of p-values."""

    if not p_values:
        return {}
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    count = len(ordered)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (name, p_value) in enumerate(ordered):
        corrected = min(1.0, (count - rank) * p_value)
        running_max = max(running_max, corrected)
        adjusted[name] = running_max
    return adjusted


def pairwise_diebold_mariano(
    per_origin_losses: dict[str, NDArray[np.floating]],
    *,
    max_lag: int = 0,
) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    for model_a, model_b in combinations(sorted(per_origin_losses), 2):
        result = diebold_mariano(
            per_origin_losses[model_a],
            per_origin_losses[model_b],
            max_lag=max_lag,
        )
        rows.append({"model_a": model_a, "model_b": model_b, **result})
    return rows
