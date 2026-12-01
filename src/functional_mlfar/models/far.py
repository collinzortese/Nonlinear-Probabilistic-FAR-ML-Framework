"""Regularised functional autoregressive score models (FAR(1) and FAR(p))."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from functional_mlfar.models.base import ScoreForecaster


class FARScoreForecaster(ScoreForecaster):
    """Multivariate ridge regression on lagged FPCA scores.

    The model implements the statistical FAR(1)/FAR(p) benchmark in score
    space and uses empirical multivariate residual bootstrap for probabilistic
    scoring under a common interface.
    """

    def __init__(
        self,
        *,
        name: str = "far1",
        lag: int = 1,
        alpha: float = 0.1,
        include_intercept: bool = True,
    ):
        if lag < 1:
            raise ValueError("lag must be positive")
        if alpha < 0:
            raise ValueError("alpha must be non-negative")
        self.name = name
        self.lag = int(lag)
        self.alpha = float(alpha)
        self.include_intercept = bool(include_intercept)
        self.coefficients_: NDArray[np.floating] | None = None
        self.residuals_: NDArray[np.floating] | None = None
        self.n_components_: int | None = None

    def _design(
        self, scores: NDArray[np.floating]
    ) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
        data = np.asarray(scores, dtype=float)
        rows = [data[end - self.lag : end].reshape(-1) for end in range(self.lag, len(data))]
        design = np.vstack(rows)
        if self.include_intercept:
            design = np.column_stack([np.ones(len(design)), design])
        return design, data[self.lag :]

    def fit(
        self,
        scores: NDArray[np.floating],
        validation_scores: NDArray[np.floating] | None = None,
    ) -> FARScoreForecaster:
        data = np.asarray(scores, dtype=float)
        if data.ndim != 2 or len(data) <= self.lag:
            raise ValueError("FAR model needs more scores than the configured lag")
        design, target = self._design(data)
        penalties = np.full(design.shape[1], self.alpha, dtype=float)
        if self.include_intercept:
            penalties[0] = 0.0
        system = design.T @ design + np.diag(penalties)
        coefficients = np.linalg.solve(system, design.T @ target)
        self.coefficients_ = coefficients
        self.n_components_ = data.shape[1]
        self.residuals_ = target - design @ coefficients
        return self

    def _require_fit(self) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
        if self.coefficients_ is None or self.residuals_ is None:
            raise RuntimeError("fit must be called before prediction")
        return self.coefficients_, self.residuals_

    def _one_step(self, history: NDArray[np.floating]) -> NDArray[np.floating]:
        coefficients, _ = self._require_fit()
        data = np.asarray(history, dtype=float)
        if len(data) < self.lag:
            raise ValueError("history is shorter than the configured lag")
        vector = data[-self.lag :].reshape(-1)
        if self.include_intercept:
            vector = np.concatenate([[1.0], vector])
        return vector @ coefficients

    def predict(self, history: NDArray[np.floating], *, horizon: int) -> NDArray[np.floating]:
        data = np.asarray(history, dtype=float).copy()
        output = np.empty((horizon, data.shape[1]), dtype=float)
        for step in range(horizon):
            next_scores = self._one_step(data)
            output[step] = next_scores
            data = np.vstack([data, next_scores])
        return output

    def predict_samples(
        self,
        history: NDArray[np.floating],
        *,
        horizon: int,
        n_samples: int,
        rng: np.random.Generator,
    ) -> NDArray[np.floating]:
        _, residuals = self._require_fit()
        data = np.asarray(history, dtype=float)
        sample_histories = np.repeat(data[None, :, :], n_samples, axis=0)
        output = np.empty((n_samples, horizon, data.shape[1]), dtype=float)
        for step in range(horizon):
            means = np.vstack(
                [self._one_step(sample_histories[index]) for index in range(n_samples)]
            )
            noise = residuals[rng.integers(0, len(residuals), size=n_samples)]
            next_scores = means + noise
            output[:, step] = next_scores
            sample_histories = np.concatenate(
                [sample_histories, next_scores[:, None, :]],
                axis=1,
            )
        return output
