"""Sample-based probabilistic forecast scores."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def _validate_samples(
    samples: NDArray[np.floating],
    observed: NDArray[np.floating],
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    draws = np.asarray(samples, dtype=float)
    truth = np.asarray(observed, dtype=float)
    if draws.ndim != 3:
        raise ValueError("samples must have shape (n_samples, horizon, n_grid_points)")
    if truth.shape != draws.shape[1:]:
        raise ValueError("observed must have shape (horizon, n_grid_points)")
    if not np.all(np.isfinite(draws)):
        raise ValueError("samples must be finite")
    return draws, truth


def sample_crps(
    samples: NDArray[np.floating],
    observed: NDArray[np.floating],
    *,
    reduce_grid: bool = True,
) -> NDArray[np.floating]:
    """Compute the unbiased sample CRPS with shape ``(horizon,)``."""

    draws, truth = _validate_samples(samples, observed)
    ordered = np.sort(draws, axis=0)
    n_samples = ordered.shape[0]
    absolute_error = np.mean(np.abs(ordered - truth[None, :, :]), axis=0)
    indices = np.arange(n_samples, dtype=float)
    pair_term = np.sum(
        (2.0 * indices - n_samples + 1.0)[:, None, None] * ordered,
        axis=0,
    ) / (n_samples**2)
    crps = absolute_error - pair_term
    return np.mean(crps, axis=1) if reduce_grid else crps


def energy_score(
    samples: NDArray[np.floating],
    observed: NDArray[np.floating],
) -> NDArray[np.floating]:
    """Compute the energy score independently at each forecast horizon."""

    draws, truth = _validate_samples(samples, observed)
    horizon = draws.shape[1]
    result = np.empty(horizon, dtype=float)
    for step in range(horizon):
        step_samples = draws[:, step, :]
        first_term = np.mean(np.linalg.norm(step_samples - truth[step][None, :], axis=1))
        pairwise = np.linalg.norm(step_samples[:, None, :] - step_samples[None, :, :], axis=2)
        second_term = 0.5 * float(pairwise.mean())
        result[step] = first_term - second_term
    return result


def interval_coverage(
    samples: NDArray[np.floating],
    observed: NDArray[np.floating],
    *,
    lower_quantile: float,
    upper_quantile: float,
) -> NDArray[np.floating]:
    draws, truth = _validate_samples(samples, observed)
    lower = np.quantile(draws, lower_quantile, axis=0)
    upper = np.quantile(draws, upper_quantile, axis=0)
    covered = (truth >= lower) & (truth <= upper)
    return np.mean(covered, axis=1)


def mean_interval_width(
    samples: NDArray[np.floating],
    *,
    lower_quantile: float,
    upper_quantile: float,
) -> NDArray[np.floating]:
    draws = np.asarray(samples, dtype=float)
    if draws.ndim != 3:
        raise ValueError("samples must have shape (n_samples, horizon, n_grid_points)")
    lower = np.quantile(draws, lower_quantile, axis=0)
    upper = np.quantile(draws, upper_quantile, axis=0)
    return np.mean(upper - lower, axis=1)


def winkler_score(
    samples: NDArray[np.floating],
    observed: NDArray[np.floating],
    *,
    alpha: float = 0.05,
) -> NDArray[np.floating]:
    """Mean Winkler interval score at each horizon for a central ``1-alpha`` band."""

    draws, truth = _validate_samples(samples, observed)
    lower = np.quantile(draws, alpha / 2.0, axis=0)
    upper = np.quantile(draws, 1.0 - alpha / 2.0, axis=0)
    width = upper - lower
    penalty_low = (2.0 / alpha) * np.maximum(lower - truth, 0.0)
    penalty_high = (2.0 / alpha) * np.maximum(truth - upper, 0.0)
    return np.mean(width + penalty_low + penalty_high, axis=1)


def pit_values(
    samples: NDArray[np.floating],
    observed: NDArray[np.floating],
) -> NDArray[np.floating]:
    draws, truth = _validate_samples(samples, observed)
    return np.mean(draws <= truth[None, :, :], axis=0)
