"""Weighted functional PCA with leakage-safe transform/inverse semantics."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from functional_mlfar.functional.basis import quadrature_weights


@dataclass(slots=True)
class WeightedFPCA:
    """Functional PCA using L2 quadrature on a common discrete grid.

    The fitted object stores all quantities needed to project later curves
    without refitting: ``mean_``, ``components_``, ``explained_variance_ratio_``
    and the retained truncation residuals.
    """

    n_components: int | None = 5
    fve: float = 0.95
    mean_: NDArray[np.floating] = field(init=False, repr=False)
    components_: NDArray[np.floating] = field(init=False, repr=False)
    scores_: NDArray[np.floating] = field(init=False, repr=False)
    explained_variance_ratio_: NDArray[np.floating] = field(init=False, repr=False)
    residuals_: NDArray[np.floating] = field(init=False, repr=False)
    weights_: NDArray[np.floating] = field(init=False, repr=False)
    grid_: NDArray[np.floating] = field(init=False, repr=False)
    singular_values_: NDArray[np.floating] = field(init=False, repr=False)
    n_components_: int = field(init=False, repr=False)

    def fit(self, values: NDArray[np.floating], grid: NDArray[np.floating]) -> WeightedFPCA:
        data = np.asarray(values, dtype=float)
        points = np.asarray(grid, dtype=float)
        if data.ndim != 2 or data.shape[1] != points.size:
            raise ValueError("values must have shape (n_curves, n_grid_points)")
        if data.shape[0] < 2:
            raise ValueError("FPCA requires at least two training curves")
        if not np.all(np.isfinite(data)):
            raise ValueError("FPCA input must be finite")
        if self.n_components is not None and self.n_components < 1:
            raise ValueError("n_components must be positive or None")
        if not 0 < self.fve <= 1:
            raise ValueError("fve must be in (0, 1]")

        self.grid_ = points.copy()
        self.weights_ = quadrature_weights(points)
        self.mean_ = np.sum(data * self.weights_[None, :], axis=0)
        centered = data - self.mean_
        weighted = centered * np.sqrt(self.weights_)[None, :]
        _, singular_values, right_vectors = np.linalg.svd(weighted, full_matrices=False)
        singular_values = singular_values[: max(0, min(data.shape) - 1)]

        explained = singular_values**2
        total = float(explained.sum())
        if total <= np.finfo(float).eps:
            raise ValueError("FPCA input has zero variance")
        self.explained_variance_ratio_ = explained / total
        if self.n_components is None:
            cumulative = np.cumsum(self.explained_variance_ratio_)
            selected = int(np.searchsorted(cumulative, self.fve, side="left") + 1)
        else:
            selected = int(self.n_components)
        selected = min(selected, len(explained), right_vectors.shape[0], points.size)

        components = right_vectors[:selected] / np.sqrt(self.weights_)[None, :]
        self.components_ = components
        self.n_components_ = selected
        self.singular_values_ = singular_values[:selected]
        self.scores_ = self.transform(data)
        self.residuals_ = data - self.inverse(self.scores_)
        return self

    def transform(self, values: NDArray[np.floating]) -> NDArray[np.floating]:
        data = np.asarray(values, dtype=float)
        if data.ndim == 1:
            data = data[None, :]
        if data.ndim != 2 or data.shape[1] != self.mean_.size:
            raise ValueError("values must have shape (n_curves, n_grid_points)")
        projection = self.components_.T * self.weights_[:, None]
        return (data - self.mean_) @ projection

    def inverse(self, scores: NDArray[np.floating]) -> NDArray[np.floating]:
        coefficients = np.asarray(scores, dtype=float)
        if coefficients.ndim == 1:
            coefficients = coefficients[None, :]
        if coefficients.ndim != 2 or coefficients.shape[1] != self.n_components_:
            raise ValueError("scores must have shape (n_curves, n_components)")
        return self.mean_ + coefficients @ self.components_

    @property
    def variance_explained(self) -> float:
        return float(self.explained_variance_ratio_[: self.n_components_].sum())

    @property
    def residual_variance(self) -> NDArray[np.floating]:
        return np.mean(self.residuals_**2, axis=0)
