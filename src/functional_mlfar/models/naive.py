"""Seasonal naive score-space benchmark."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from functional_mlfar.models.base import ScoreForecaster


class NaiveScoreForecaster(ScoreForecaster):
    """Repeat the latest observed scores and bootstrap historical differences."""

    def __init__(self, *, name: str = "naive", seasonal_lag: int = 1):
        if seasonal_lag < 1:
            raise ValueError("seasonal_lag must be positive")
        self.name = name
        self.seasonal_lag = int(seasonal_lag)
        self.residuals_: NDArray[np.floating] | None = None

    def fit(
        self,
        scores: NDArray[np.floating],
        validation_scores: NDArray[np.floating] | None = None,
    ) -> NaiveScoreForecaster:
        data = np.asarray(scores, dtype=float)
        if data.ndim != 2 or len(data) <= self.seasonal_lag:
            raise ValueError("naive model needs more scores than seasonal_lag")
        differences = data[self.seasonal_lag :] - data[: -self.seasonal_lag]
        self.residuals_ = differences.copy()
        if validation_scores is not None and len(validation_scores):
            previous = np.concatenate([data[-self.seasonal_lag :], validation_scores[:-1]], axis=0)
            if len(validation_scores) <= len(previous):
                holdout_error = validation_scores - previous[-len(validation_scores) :]
                self.residuals_ = np.concatenate([self.residuals_, holdout_error], axis=0)
        return self

    def _require_fit(self) -> NDArray[np.floating]:
        if self.residuals_ is None:
            raise RuntimeError("fit must be called before prediction")
        return self.residuals_

    def predict(self, history: NDArray[np.floating], *, horizon: int) -> NDArray[np.floating]:
        residuals = self._require_fit()
        data = np.asarray(history, dtype=float)
        if len(data) < self.seasonal_lag:
            raise ValueError("history is shorter than seasonal_lag")
        base = data[-self.seasonal_lag].copy()
        return np.repeat(base[None, :], horizon, axis=0) + residuals.mean(axis=0)[None, :]

    def predict_samples(
        self,
        history: NDArray[np.floating],
        *,
        horizon: int,
        n_samples: int,
        rng: np.random.Generator,
    ) -> NDArray[np.floating]:
        residuals = self._require_fit()
        data = np.asarray(history, dtype=float)
        if len(data) < self.seasonal_lag:
            raise ValueError("history is shorter than seasonal_lag")
        base = data[-self.seasonal_lag].copy()
        current = np.repeat(base[None, :], n_samples, axis=0)
        output = np.empty((n_samples, horizon, data.shape[1]), dtype=float)
        for step in range(horizon):
            current = current + residuals[rng.integers(0, len(residuals), size=n_samples)]
            output[:, step] = current
        return output
