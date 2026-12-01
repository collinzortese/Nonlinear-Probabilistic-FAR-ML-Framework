"""Point-forecast metrics on a common functional grid."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def _paired(
    observed: NDArray[np.floating], predicted: NDArray[np.floating]
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    truth = np.asarray(observed, dtype=float)
    forecast = np.asarray(predicted, dtype=float)
    if truth.shape != forecast.shape:
        raise ValueError("observed and predicted arrays must have identical shapes")
    if truth.ndim == 1:
        truth = truth[None, :]
        forecast = forecast[None, :]
    if truth.ndim != 2:
        raise ValueError("expected arrays with shape (horizon, n_grid_points)")
    return truth, forecast


def rmse(observed: NDArray[np.floating], predicted: NDArray[np.floating]) -> float:
    truth, forecast = _paired(observed, predicted)
    return float(np.sqrt(np.mean((truth - forecast) ** 2)))


def mae(observed: NDArray[np.floating], predicted: NDArray[np.floating]) -> float:
    truth, forecast = _paired(observed, predicted)
    return float(np.mean(np.abs(truth - forecast)))


def integrated_squared_error(
    observed: NDArray[np.floating],
    predicted: NDArray[np.floating],
    grid: NDArray[np.floating],
) -> NDArray[np.floating]:
    truth, forecast = _paired(observed, predicted)
    points = np.asarray(grid, dtype=float)
    if points.ndim != 1 or points.size != truth.shape[1]:
        raise ValueError("grid must be one-dimensional and match the forecast width")
    squared_error = (truth - forecast) ** 2
    widths = np.diff(points)
    trapezoids = 0.5 * (squared_error[:, :-1] + squared_error[:, 1:]) * widths[None, :]
    return np.sum(trapezoids, axis=1)


def functional_ise(
    observed: NDArray[np.floating],
    predicted: NDArray[np.floating],
    grid: NDArray[np.floating],
) -> NDArray[np.floating]:
    return integrated_squared_error(observed, predicted, grid)


def mise(
    observed: NDArray[np.floating],
    predicted: NDArray[np.floating],
    grid: NDArray[np.floating],
) -> float:
    return float(np.mean(integrated_squared_error(observed, predicted, grid)))


def root_mise(
    observed: NDArray[np.floating],
    predicted: NDArray[np.floating],
    grid: NDArray[np.floating],
) -> float:
    return float(np.sqrt(mise(observed, predicted, grid)))


def skill_score(
    reference_loss: float,
    candidate_loss: float,
) -> float:
    """Positive values indicate improvement over the reference loss."""

    if reference_loss <= 0:
        raise ValueError("reference_loss must be positive")
    return float(1.0 - candidate_loss / reference_loss)
