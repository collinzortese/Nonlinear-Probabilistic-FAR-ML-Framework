"""Input validation without crossing any train/evaluation boundary."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from functional_mlfar.types import ValidationIssue, ValidationReport


def _fixed_delta(value: str, *, label: str) -> pd.Timedelta:
    try:
        delta = pd.Timedelta(pd.tseries.frequencies.to_offset(value))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a fixed pandas duration, got {value!r}") from exc
    if delta <= pd.Timedelta(0):
        raise ValueError(f"{label} must be positive")
    return delta


def validate_panel(
    frame: pd.DataFrame,
    *,
    timestamp_col: str,
    value_col: str,
    frequency: str,
    curve_period: str,
    min_completeness: float = 0.8,
) -> ValidationReport:
    """Check timestamp regularity, completeness and missingness.

    The report is intentionally non-destructive. Callers decide whether a
    failed validation blocks the pipeline.
    """

    if timestamp_col not in frame or value_col not in frame:
        raise ValueError("timestamp_col and value_col must exist in the data frame")

    issues: list[ValidationIssue] = []
    timestamps = pd.to_datetime(frame[timestamp_col], errors="coerce")
    values = pd.to_numeric(frame[value_col], errors="coerce")

    n_rows = len(frame)
    n_missing_timestamps = int(timestamps.isna().sum())
    n_null_values = int(values.isna().sum())
    if n_missing_timestamps:
        issues.append(
            ValidationIssue(
                "timestamp_unparseable",
                f"{n_missing_timestamps} timestamps could not be parsed",
                "error",
            )
        )
    if n_null_values:
        issues.append(
            ValidationIssue("value_missing", f"{n_null_values} observations have missing values")
        )

    duplicates = int(timestamps.duplicated(keep=False).sum())
    if duplicates:
        issues.append(
            ValidationIssue(
                "duplicate_timestamps",
                f"{duplicates} rows participate in duplicate timestamps",
                "error",
            )
        )

    if n_missing_timestamps:
        is_monotonic = False
    else:
        is_monotonic = bool(timestamps.is_monotonic_increasing)
        if not is_monotonic:
            issues.append(
                ValidationIssue("timestamp_order", "timestamps are not monotonic", "error")
            )

    frequency_delta = _fixed_delta(frequency, label="frequency")
    period_delta = _fixed_delta(curve_period, label="curve_period")
    expected_points_float = period_delta / frequency_delta
    expected_points = int(round(expected_points_float))
    if not math.isclose(expected_points_float, expected_points, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("curve_period must be an integer multiple of frequency")

    unique_timestamps = timestamps.dropna().drop_duplicates().sort_values()
    irregular_steps = 0
    max_gap_curves = 0.0
    if len(unique_timestamps) > 1:
        differences = unique_timestamps.diff().dropna()
        irregular_steps = int((differences != frequency_delta).sum())
        missing_steps = np.maximum((differences / frequency_delta).to_numpy() - 1.0, 0.0)
        max_gap_curves = float(missing_steps.max()) if len(missing_steps) else 0.0
        if irregular_steps:
            issues.append(
                ValidationIssue(
                    "irregular_spacing",
                    f"{irregular_steps} timestamp intervals differ from {frequency}",
                )
            )

    period = timestamps.dt.floor(curve_period) if not timestamps.isna().any() else None
    if period is not None:
        counts = (
            pd.DataFrame({"period": period, "value": values})
            .groupby("period", sort=True)["value"]
            .count()
        )
    else:
        counts = pd.Series(dtype="int64")
    completeness = (
        (counts / expected_points).clip(upper=1.0) if len(counts) else pd.Series(dtype=float)
    )
    low_quality = completeness[completeness < min_completeness]
    if len(low_quality):
        issues.append(
            ValidationIssue(
                "low_curve_completeness",
                f"{len(low_quality)} curves are below {min_completeness:.0%} completeness",
            )
        )

    curve_quality = pd.DataFrame(
        {
            "period": counts.index.astype(str),
            "observed_points": counts.to_numpy(dtype=int),
            "expected_points": expected_points,
            "completeness": completeness.to_numpy(dtype=float),
        }
    )

    fatal_codes = {issue.code for issue in issues if issue.severity == "error"}
    summary: dict[str, Any] = {
        "rows": n_rows,
        "curves": int(counts.size),
        "expected_points_per_curve": expected_points,
        "missing_values": n_null_values,
        "duplicate_rows": duplicates,
        "irregular_intervals": irregular_steps,
        "max_gap_steps": max_gap_curves,
        "mean_completeness": float(completeness.mean()) if len(completeness) else 0.0,
        "min_completeness": float(completeness.min()) if len(completeness) else 0.0,
        "start": str(unique_timestamps.min()) if len(unique_timestamps) else "",
        "end": str(unique_timestamps.max()) if len(unique_timestamps) else "",
    }
    return ValidationReport(
        is_valid=not fatal_codes and len(unique_timestamps) > 0,
        issues=issues,
        summary=summary,
        curve_quality=curve_quality,
    )
