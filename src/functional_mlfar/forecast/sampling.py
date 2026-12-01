"""Residual sampling for truncation-error-aware reconstruction."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def sample_residual_rows(
    residuals: NDArray[np.floating],
    *,
    n_samples: int,
    horizon: int,
    rng: np.random.Generator,
) -> NDArray[np.floating]:
    """Bootstrap complete residual curves, preserving cross-grid dependence."""

    matrix = np.asarray(residuals, dtype=float)
    if matrix.ndim != 2 or len(matrix) == 0:
        raise ValueError("residuals must be a non-empty two-dimensional array")
    indices = rng.integers(0, len(matrix), size=(n_samples, horizon))
    return matrix[indices]
