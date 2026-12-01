"""Synthetic daily electricity-style panel used for smoke tests and demos."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_demo_panel(
    *,
    days: int = 420,
    points_per_day: int = 24,
    seed: int = 42,
    start: str = "2021-01-01",
) -> pd.DataFrame:
    """Create a regular hourly panel with trend, seasonality and dependent noise."""

    if days < 1:
        raise ValueError("days must be positive")
    if points_per_day < 4:
        raise ValueError("points_per_day must be at least 4")

    rng = np.random.default_rng(seed)
    timestamps = pd.date_range(start, periods=days * points_per_day, freq="h")
    hour = timestamps.hour.to_numpy() * (24.0 / points_per_day)
    day_index = np.arange(len(timestamps)) / points_per_day
    weekday = timestamps.dayofweek.to_numpy()

    morning_peak = 16.0 * np.exp(-0.5 * ((hour - 7.5) / 1.6) ** 2)
    evening_peak = 23.0 * np.exp(-0.5 * ((hour - 18.0) / 2.0) ** 2)
    base = 55.0 + 10.0 * np.sin(2.0 * np.pi * (hour - 6.0) / 24.0)
    weekly_factor = np.array([1.0, 1.02, 1.0, 0.99, 0.97, 0.84, 0.80])[weekday]
    annual = 7.0 * np.sin(2.0 * np.pi * day_index / 365.25)
    trend = 0.018 * day_index

    innovations = rng.normal(0.0, 2.2, size=len(timestamps))
    ar_noise = np.zeros_like(innovations)
    for index in range(1, len(ar_noise)):
        ar_noise[index] = 0.72 * ar_noise[index - 1] + innovations[index]

    temperature = (
        14.0
        + 9.0 * np.sin(2.0 * np.pi * (day_index - 100.0) / 365.25)
        + 3.0 * np.sin(2.0 * np.pi * (hour - 3.0) / 24.0)
        + rng.normal(0.0, 0.7, size=len(timestamps))
    )
    load = weekly_factor * (base + morning_peak + evening_peak + annual + trend) + ar_noise

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "demand_mw": np.round(load, 4),
            "temperature_c": np.round(temperature, 4),
        }
    )


def write_demo_panel(path: str | Path, **kwargs: object) -> pd.DataFrame:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame = generate_demo_panel(**kwargs)
    frame.to_csv(destination, index=False)
    return frame
