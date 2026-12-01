"""Per-curve smoothing with explicit basis and roughness penalties."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from functional_mlfar.config import SmoothingConfig
from functional_mlfar.functional.basis import bspline_design, fourier_design


def _penalty_matrix(n_basis: int, method: str) -> NDArray[np.floating]:
    if method == "bspline":
        identity = np.eye(n_basis)
        difference = np.diff(identity, n=2, axis=0)
        return difference.T @ difference
    if method == "fourier":
        frequencies = np.arange(n_basis, dtype=float) // 2
        frequencies[0] = 0.0
        return np.diag(frequencies**4)
    raise ValueError(f"unsupported penalty for method {method!r}")


def smooth_curves(
    values: NDArray[np.floating],
    grid: NDArray[np.floating],
    config: SmoothingConfig,
) -> NDArray[np.floating]:
    """Smooth each row independently.

    Smoothing is curve-local. It therefore cannot leak future cross-sectional
    information into an earlier training window.
    """

    data = np.asarray(values, dtype=float)
    points = np.asarray(grid, dtype=float)
    if data.ndim != 2 or data.shape[1] != points.size:
        raise ValueError("values must have shape (n_curves, n_grid_points)")
    if config.method == "none":
        return data.copy()
    if config.method == "bspline":
        design = bspline_design(points, n_basis=config.n_basis, degree=config.degree)
    elif config.method == "fourier":
        design = fourier_design(points, n_basis=config.n_basis)
    else:
        raise ValueError(f"unknown smoothing method: {config.method}")

    penalty = _penalty_matrix(config.n_basis, config.method)
    system = design.T @ design + config.smoothing_parameter * penalty
    right_hand_side = design.T @ data.T
    try:
        coefficients = np.linalg.solve(system, right_hand_side).T
    except np.linalg.LinAlgError:
        coefficients = np.linalg.lstsq(system, right_hand_side, rcond=None)[0].T
    return coefficients @ design.T
