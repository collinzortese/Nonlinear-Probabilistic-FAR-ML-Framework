"""Long-form time-series ingestion."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def read_panel(
    path: str | Path,
    *,
    timestamp_col: str,
    value_col: str,
) -> pd.DataFrame:
    """Read CSV or Parquet and normalise the timestamp column.

    The original columns are retained so optional covariates can flow through
    curve construction. Sorting is stable and does not remove observations.
    """

    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"input data not found: {source}")
    suffix = source.suffix.lower()
    if suffix == ".csv":
        frame = pd.read_csv(source)
    elif suffix in {".parquet", ".pq"}:
        frame = pd.read_parquet(source)
    else:
        raise ValueError(f"unsupported input format: {suffix} (expected .csv or .parquet)")

    missing = {timestamp_col, value_col}.difference(frame.columns)
    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}")

    frame = frame.copy()
    frame[timestamp_col] = pd.to_datetime(frame[timestamp_col], errors="raise")
    frame[value_col] = pd.to_numeric(frame[value_col], errors="coerce")
    frame = frame.sort_values(timestamp_col, kind="stable").reset_index(drop=True)
    if frame[timestamp_col].isna().any():
        raise ValueError("timestamp column contains unparseable values")
    return frame
