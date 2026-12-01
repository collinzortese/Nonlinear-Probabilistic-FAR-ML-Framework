from __future__ import annotations

import numpy as np

from functional_mlfar.models.far import FARScoreForecaster
from functional_mlfar.models.naive import NaiveScoreForecaster


def test_far_forecast_shapes_and_reproducibility():
    rng = np.random.default_rng(7)
    scores = rng.normal(size=(120, 4)).cumsum(axis=0)
    model = FARScoreForecaster(lag=3, alpha=0.2).fit(scores[:-10])
    history = scores[:-10]

    point = model.predict(history, horizon=3)
    samples_a = model.predict_samples(
        history,
        horizon=3,
        n_samples=30,
        rng=np.random.default_rng(8),
    )
    samples_b = model.predict_samples(
        history,
        horizon=3,
        n_samples=30,
        rng=np.random.default_rng(8),
    )

    assert point.shape == (3, 4)
    assert samples_a.shape == (30, 3, 4)
    assert np.allclose(samples_a, samples_b)


def test_naive_model_bootstraps_historical_differences():
    rng = np.random.default_rng(2)
    scores = rng.normal(size=(50, 3))
    model = NaiveScoreForecaster(seasonal_lag=7).fit(scores)

    forecast = model.forecast(
        scores,
        horizon=2,
        n_samples=25,
        quantiles=(0.1, 0.5, 0.9),
        rng=np.random.default_rng(3),
    )

    assert forecast.point.shape == (2, 3)
    assert forecast.samples.shape == (25, 2, 3)
    assert set(forecast.quantiles) == {0.1, 0.5, 0.9}
