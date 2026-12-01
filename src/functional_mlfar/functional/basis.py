"""Basis construction and quadrature helpers."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import BSpline


def quadrature_weights(grid: NDArray[np.floating]) -> NDArray[np.floating]:
    """Return trapezoidal L2 weights normalised to sum to one."""

    points = np.asarray(grid, dtype=float)
    if points.ndim != 1 or points.size < 2:
        raise ValueError("grid must contain at least two points")
    if np.any(np.diff(points) <= 0):
        raise ValueError("grid must be strictly increasing")
    weights = np.empty_like(points)
    weights[0] = 0.5 * (points[1] - points[0])
    weights[-1] = 0.5 * (points[-1] - points[-2])
    if points.size > 2:
        weights[1:-1] = 0.5 * (points[2:] - points[:-2])
    weights /= weights.sum()
    return weights


def bspline_design(
    grid: NDArray[np.floating],
    *,
    n_basis: int,
    degree: int,
) -> NDArray[np.floating]:
    """Construct a clamped B-spline design matrix on the observed grid."""

    points = np.asarray(grid, dtype=float)
    if n_basis <= degree:
        raise ValueError("n_basis must exceed degree")
    if n_basis > points.size:
        raise ValueError("n_basis cannot exceed the number of grid points")
    n_internal = n_basis - degree - 1
    if n_internal > 0:
        interior = np.linspace(points[0], points[-1], n_internal + 2)[1:-1]
    else:
        interior = np.empty(0, dtype=float)
    knots = np.concatenate(
        [
            np.repeat(points[0], degree + 1),
            interior,
            np.repeat(points[-1], degree + 1),
        ]
    )
    return BSpline.design_matrix(points, knots, degree, extrapolate=False).toarray()


def fourier_design(grid: NDArray[np.floating], *, n_basis: int) -> NDArray[np.floating]:
    """Construct a constant-plus-Fourier basis on the observed grid."""

    points = np.asarray(grid, dtype=float)
    if n_basis < 1:
        raise ValueError("n_basis must be positive")
    scaled = (points - points[0]) / (
        points[-1] - points[0] + (points[-1] - points[0]) / points.size
    )
    columns = [np.ones_like(scaled)]
    order = 1
    while len(columns) < n_basis:
        angle = 2.0 * np.pi * order * scaled
        columns.append(np.sin(angle))
        if len(columns) < n_basis:
            columns.append(np.cos(angle))
        order += 1
    return np.column_stack(columns)
