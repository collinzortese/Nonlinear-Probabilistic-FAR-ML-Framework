# Extending Models

Every model operates on FPCA scores and implements `ScoreForecaster` from `models/base.py`.

## Required contract

- `fit(scores, validation_scores=None)` must learn only from the supplied chronological training window.
- `predict(history, horizon)` must return a deterministic array with shape `(horizon, n_components)`.
- `predict_samples(history, horizon, n_samples, rng)` must return `(n_samples, horizon, n_components)`.
- `name` is used in result tables and artifact names.

## Adding a model

1. Add an implementation under `models/`.
2. Add its constructor to `create_model`.
3. Add a reusable template under `configs/model/`.
4. Add shape and reproducibility tests.
5. Document whether it requires an optional dependency.

The runner handles FPCA fitting, reconstruction, scoring and artifact creation, so a new model does not need to know about the original data grid.

## Probabilistic heads

The neural module currently exposes a diagonal Gaussian head. Low-rank plus diagonal, full Cholesky, Student-t, MDN and quantile heads can be added by changing the network output and loss while preserving the sampling contract.
