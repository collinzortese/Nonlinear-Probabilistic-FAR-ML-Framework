"""Score-space model factory."""

from __future__ import annotations

from functional_mlfar.config import ModelConfig
from functional_mlfar.models.base import ScoreForecast, ScoreForecaster
from functional_mlfar.models.far import FARScoreForecaster
from functional_mlfar.models.naive import NaiveScoreForecaster


def create_model(config: ModelConfig) -> ScoreForecaster:
    """Instantiate a model from its experiment configuration block."""

    params = dict(config.params)
    if config.type == "naive":
        return NaiveScoreForecaster(name=config.name, **params)
    if config.type == "far":
        return FARScoreForecaster(name=config.name, **params)
    if config.type == "neural":
        try:
            from functional_mlfar.models.neural import NeuralScoreForecaster
        except ImportError as exc:
            raise ImportError(
                "Neural models require the optional 'neural' dependency. "
                "Install with `uv sync --extra neural`."
            ) from exc
        return NeuralScoreForecaster(name=config.name, **params)
    raise ValueError(f"unknown model type: {config.type!r}")


__all__ = [
    "FARScoreForecaster",
    "NaiveScoreForecaster",
    "ScoreForecast",
    "ScoreForecaster",
    "create_model",
]
