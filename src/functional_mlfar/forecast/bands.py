"""Pointwise and simultaneous functional prediction bands."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def pointwise_quantiles(
    curves: NDArray[np.floating],
    quantiles: tuple[float, ...] = (0.025, 0.1, 0.5, 0.9, 0.975),
) -> dict[float, NDArray[np.floating]]:
    samples = np.asarray(curves, dtype=float)
    if samples.ndim != 3:
        raise ValueError("curves must have shape (n_samples, horizon, n_grid_points)")
    return {quantile: np.quantile(samples, quantile, axis=0) for quantile in quantiles}


def simultaneous_bands(
    curves: NDArray[np.floating],
    *,
    target_coverage: float = 0.95,
    search_max: float = 5.0,
    n_grid: int = 81,
) -> tuple[NDArray[np.floating], NDArray[np.floating], float]:
    """Scale pointwise 95% half-widths until whole-curve coverage is reached."""

    samples = np.asarray(curves, dtype=float)
    if samples.ndim != 3:
        raise ValueError("curves must have shape (n_samples, horizon, n_grid_points)")
    if not 0 < target_coverage < 1:
        raise ValueError("target_coverage must be in (0, 1)")
    center = np.median(samples, axis=0)
    lower = np.quantile(samples, (1.0 - target_coverage) / 2.0, axis=0)
    upper = np.quantile(samples, 1.0 - (1.0 - target_coverage) / 2.0, axis=0)
    half_width = np.maximum(center - lower, upper - center)
    deviations = np.abs(samples - center[None, :, :])
    factors = np.linspace(1.0, search_max, n_grid)
    chosen = search_max
    for factor in factors:
        covered = np.all(deviations <= factor * half_width[None, :, :], axis=2)
        if float(covered.mean()) >= target_coverage:
            chosen = float(factor)
            break
    return center - chosen * half_width, center + chosen * half_width, chosen
