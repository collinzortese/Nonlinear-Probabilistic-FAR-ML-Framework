"""Reconstruction of sampled score paths into functional curves."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from functional_mlfar.forecast.sampling import sample_residual_rows
from functional_mlfar.functional.fpca import WeightedFPCA


def reconstruct_curves(
    fpca: WeightedFPCA,
    score_samples: NDArray[np.floating],
    *,
    include_truncation_residual: bool,
    rng: np.random.Generator,
) -> NDArray[np.floating]:
    """Return sampled curves with shape ``(n_samples, horizon, n_grid_points)``."""

    scores = np.asarray(score_samples, dtype=float)
    if scores.ndim != 3 or scores.shape[2] != fpca.n_components_:
        raise ValueError("score_samples must have shape (n_samples, horizon, n_components)")
    n_samples, horizon, _ = scores.shape
    flat_curves = fpca.inverse(scores.reshape(-1, scores.shape[2]))
    curves = flat_curves.reshape(n_samples, horizon, -1)
    if include_truncation_residual:
        curves = curves + sample_residual_rows(
            fpca.residuals_,
            n_samples=n_samples,
            horizon=horizon,
            rng=rng,
        )
    return curves
