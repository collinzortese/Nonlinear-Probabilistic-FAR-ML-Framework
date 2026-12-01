from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch")

from functional_mlfar.models.neural import NeuralScoreForecaster


def test_neural_mlp_trains_and_samples_forecasts():
    rng = np.random.default_rng(12)
    components = 4
    length = 90
    coefficients = np.array(
        [
            [0.55, 0.10, 0.00, 0.00],
            [-0.15, 0.45, 0.12, 0.00],
            [0.05, -0.10, 0.40, 0.05],
            [0.00, 0.08, -0.05, 0.35],
        ]
    )
    scores = np.zeros((length, components))
    for index in range(3, length):
        scores[index] = (
            0.60 * coefficients @ scores[index - 1]
            + 0.25 * coefficients @ scores[index - 2]
            + 0.10 * coefficients @ scores[index - 3]
        )
        scores[index] = scores[index] + rng.normal(0, 0.1, size=components)

    model = NeuralScoreForecaster(
        name="test_prob_mlp",
        encoder="mlp",
        lag=3,
        hidden_size=12,
        num_layers=1,
        dropout=0.0,
        epochs=3,
        patience=2,
        val_fraction=0.2,
        seed=5,
        device="cpu",
    ).fit(scores[:75])
    forecast = model.forecast(
        scores[:75],
        horizon=2,
        n_samples=20,
        quantiles=(0.1, 0.5, 0.9),
        rng=np.random.default_rng(2),
    )

    assert forecast.point.shape == (2, components)
    assert forecast.samples.shape == (20, 2, components)
    assert np.isfinite(forecast.samples).all()
    assert model.best_epoch_ is not None
