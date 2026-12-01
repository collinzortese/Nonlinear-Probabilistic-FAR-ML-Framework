"""Construction of regular functional observations from long-form data."""

from __future__ import annotations

import numpy as np
import pandas as pd

from functional_mlfar.config import DataConfig
from functional_mlfar.data.validate import _fixed_delta, validate_panel
from functional_mlfar.types import FunctionalDataset


def _expected_steps(frequency: str, curve_period: str) -> int:
    frequency_delta = _fixed_delta(frequency, label="frequency")
    period_delta = _fixed_delta(curve_period, label="curve_period")
    ratio = period_delta / frequency_delta
    expected = int(round(ratio))
    if expected < 2 or not np.isclose(ratio, expected):
        raise ValueError("curve_period must contain at least two regular frequency intervals")
    return expected


def build_curves(frame: pd.DataFrame, config: DataConfig) -> FunctionalDataset:
    """Reshape a regular long-form panel into ``(n_curves, n_points)`` curves."""

    report = validate_panel(
        frame,
        timestamp_col=config.timestamp_col,
        value_col=config.value_col,
        frequency=config.frequency,
        curve_period=config.curve_period,
        min_completeness=config.min_completeness,
    )
    if not report.is_valid:
        fatal = [issue.message for issue in report.issues if issue.severity == "error"]
        raise ValueError("input validation failed: " + "; ".join(fatal))

    expected_points = _expected_steps(config.frequency, config.curve_period)
    frequency_delta = _fixed_delta(config.frequency, label="frequency")
    working = frame.copy()
    working["_period"] = working[config.timestamp_col].dt.floor(config.curve_period)
    working["_offset_seconds"] = (
        working[config.timestamp_col] - working["_period"]
    ).dt.total_seconds()
    working["_step"] = np.rint(working["_offset_seconds"] / frequency_delta.total_seconds()).astype(
        int
    )
    working = working[(working["_step"] >= 0) & (working["_step"] < expected_points)]

    values = (
        working.pivot_table(
            index="_period",
            columns="_step",
            values=config.value_col,
            aggfunc="last",
            dropna=False,
        )
        .reindex(columns=range(expected_points))
        .sort_index()
    )
    completeness = values.notna().sum(axis=1) / expected_points

    if config.drop_incomplete:
        keep = completeness >= config.min_completeness
        values = values.loc[keep]
        completeness = completeness.loc[keep]
    if values.empty:
        raise ValueError("curve construction produced no complete-enough curves")

    if values.isna().any().any():
        if config.missing_policy == "raise":
            raise ValueError("curves contain missing grid points and missing_policy is 'raise'")
        if config.missing_policy != "interpolate_short":
            raise ValueError("missing_policy must be 'interpolate_short' or 'raise'")
        values = values.interpolate(
            axis=1, method="linear", limit=config.max_gap, limit_direction="both"
        )
        values = values.ffill(axis=1).bfill(axis=1)
    if values.isna().any().any():
        bad_periods = values.index[values.isna().any(axis=1)].astype(str).tolist()
        raise ValueError(
            f"missing values remain after interpolation for periods: {bad_periods[:5]}"
        )

    covariate_columns = [
        column
        for column in working.columns
        if column
        not in {
            config.timestamp_col,
            config.value_col,
            "_period",
            "_offset_seconds",
            "_step",
        }
    ]
    metadata = pd.DataFrame(index=values.index)
    metadata.index.name = "period"
    if covariate_columns:
        covariates = (
            working.groupby("_period", sort=True)[covariate_columns]
            .mean(numeric_only=True)
            .reindex(values.index)
        )
        metadata = metadata.join(covariates)
    metadata["completeness"] = completeness.to_numpy(dtype=float)
    metadata["day_of_week"] = metadata.index.dayofweek

    grid = np.linspace(config.domain[0], config.domain[1], expected_points, endpoint=False)
    return FunctionalDataset(
        values=values.to_numpy(dtype=float),
        grid=grid,
        origins=pd.DatetimeIndex(values.index),
        metadata=metadata.reset_index(drop=True),
    )
