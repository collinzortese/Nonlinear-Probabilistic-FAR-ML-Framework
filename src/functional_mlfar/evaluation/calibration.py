"""Calibration summaries and reliability tables for PIT values."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray


def reliability_table(
    pit: NDArray[np.floating],
    *,
    n_bins: int = 10,
) -> pd.DataFrame:
    values = np.asarray(pit, dtype=float).reshape(-1)
    if values.size == 0:
        raise ValueError("pit values must not be empty")
    if np.any((values < 0) | (values > 1)):
        raise ValueError("pit values must lie in [0, 1]")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.clip(np.digitize(values, edges[1:-1], right=False), 0, n_bins - 1)
    counts = np.bincount(bins, minlength=n_bins)
    observed = counts / counts.sum()
    nominal = np.full(n_bins, 1.0 / n_bins)
    return pd.DataFrame(
        {
            "bin_lower": edges[:-1],
            "bin_upper": edges[1:],
            "observation_frequency": observed,
            "nominal_frequency": nominal,
            "absolute_error": np.abs(observed - nominal),
        }
    )


def calibration_summary(pit: NDArray[np.floating], *, n_bins: int = 10) -> dict[str, float]:
    values = np.asarray(pit, dtype=float)
    table = reliability_table(values, n_bins=n_bins)
    return {
        "pit_mean": float(values.mean()),
        "pit_std": float(values.std()),
        "central_90_coverage": float(np.mean((values >= 0.05) & (values <= 0.95))),
        "reliability_mean_absolute_error": float(table["absolute_error"].mean()),
    }
