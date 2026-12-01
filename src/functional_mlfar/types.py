"""Shared data contracts for the functional forecasting pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass(slots=True)
class FunctionalDataset:
    """A regular panel of observed curves on a common functional domain.

    Attributes:
        values: Array with shape ``(n_curves, n_grid_points)``.
        grid: Strictly increasing evaluation grid with shape ``(n_grid_points,)``.
        origins: Period labels aligned with the first axis of ``values``.
        metadata: Per-curve metadata with the same length as ``origins``.
    """

    values: np.ndarray
    grid: np.ndarray
    origins: pd.DatetimeIndex
    metadata: pd.DataFrame = field(default_factory=pd.DataFrame)

    def __post_init__(self) -> None:
        self.values = np.asarray(self.values, dtype=float)
        self.grid = np.asarray(self.grid, dtype=float)
        if self.values.ndim != 2:
            raise ValueError("values must be a two-dimensional array")
        if self.grid.ndim != 1:
            raise ValueError("grid must be one-dimensional")
        if self.values.shape[1] != self.grid.shape[0]:
            raise ValueError("values and grid must share the same number of columns")
        if self.values.shape[0] != len(self.origins):
            raise ValueError("origins must contain one label per curve")
        if not np.all(np.isfinite(self.grid)):
            raise ValueError("grid must contain only finite values")
        if np.any(np.diff(self.grid) <= 0):
            raise ValueError("grid must be strictly increasing")
        if not np.all(np.isfinite(self.values)):
            raise ValueError("values must not contain missing or infinite entries")
        if not self.metadata.empty and len(self.metadata) != len(self.origins):
            raise ValueError("metadata must contain one row per curve")

    @property
    def n_curves(self) -> int:
        return int(self.values.shape[0])

    @property
    def n_points(self) -> int:
        return int(self.values.shape[1])


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    """A single data-quality finding."""

    code: str
    message: str
    severity: str = "warning"


@dataclass(slots=True)
class ValidationReport:
    """Result of validating a long-form panel dataset."""

    is_valid: bool
    issues: list[ValidationIssue]
    summary: dict[str, float | int | str]
    curve_quality: pd.DataFrame

    def to_frame(self) -> pd.DataFrame:
        rows = [
            {
                "code": issue.code,
                "severity": issue.severity,
                "message": issue.message,
            }
            for issue in self.issues
        ]
        if not rows:
            rows = [{"code": "ok", "severity": "info", "message": "No blocking issues found"}]
        return pd.DataFrame(rows)
