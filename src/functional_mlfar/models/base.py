"""Common score-space forecaster contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(slots=True)
class ScoreForecast:
    """Sampled and summarised forecasts in FPCA score space."""

    samples: NDArray[np.floating]
    point: NDArray[np.floating]
    quantiles: dict[float, NDArray[np.floating]]


class ScoreForecaster(ABC):
    """Interface implemented by all score-space models."""

    name: str

    @abstractmethod
    def fit(
        self,
        scores: NDArray[np.floating],
        validation_scores: NDArray[np.floating] | None = None,
    ) -> ScoreForecaster:
        """Fit model parameters using chronological training scores only."""

    @abstractmethod
    def predict_samples(
        self,
        history: NDArray[np.floating],
        *,
        horizon: int,
        n_samples: int,
        rng: np.random.Generator,
    ) -> NDArray[np.floating]:
        """Return samples with shape ``(n_samples, horizon, n_components)``."""

    @abstractmethod
    def predict(self, history: NDArray[np.floating], *, horizon: int) -> NDArray[np.floating]:
        """Return the deterministic mean forecast with shape ``(horizon, n_components)``."""

    def forecast(
        self,
        history: NDArray[np.floating],
        *,
        horizon: int,
        n_samples: int,
        quantiles: tuple[float, ...],
        rng: np.random.Generator,
    ) -> ScoreForecast:
        samples = np.asarray(
            self.predict_samples(
                history,
                horizon=horizon,
                n_samples=n_samples,
                rng=rng,
            ),
            dtype=float,
        )
        if samples.ndim != 3:
            raise ValueError("predict_samples must return (n_samples, horizon, n_components)")
        point = np.asarray(self.predict(history, horizon=horizon), dtype=float)
        quantile_map = {quantile: np.quantile(samples, quantile, axis=0) for quantile in quantiles}
        return ScoreForecast(samples=samples, point=point, quantiles=quantile_map)
