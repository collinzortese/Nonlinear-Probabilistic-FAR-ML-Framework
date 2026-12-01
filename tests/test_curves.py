from __future__ import annotations

import numpy as np
from pandas import DataFrame

from functional_mlfar.config import DataConfig
from functional_mlfar.data.curves import build_curves
from functional_mlfar.utils.demo import generate_demo_panel


def make_config(tmp_path, **overrides) -> DataConfig:
    payload = {
        "source": tmp_path / "demo.csv",
        "timestamp_col": "timestamp",
        "value_col": "demand_mw",
        "frequency": "1h",
        "curve_period": "1D",
        "domain": (0.0, 24.0),
        "missing_policy": "interpolate_short",
        "min_completeness": 0.8,
        "max_gap": 2,
        "drop_incomplete": False,
    }
    payload.update(overrides)
    return DataConfig(**payload)


def test_build_curves_shapes_and_grid(tmp_path):
    frame = generate_demo_panel(days=16, points_per_day=24, seed=2)
    dataset = build_curves(frame, make_config(tmp_path))

    assert dataset.values.shape == (16, 24)
    assert dataset.grid.shape == (24,)
    assert np.allclose(dataset.grid, np.arange(24))
    assert dataset.metadata["completeness"].eq(1.0).all()
    assert np.isfinite(dataset.values).all()


def test_short_gap_is_interpolated(tmp_path):
    frame = generate_demo_panel(days=8, points_per_day=24, seed=3)
    frame = frame.drop(index=10).reset_index(drop=True)
    dataset = build_curves(frame, make_config(tmp_path))

    assert dataset.values.shape == (8, 24)
    assert np.isfinite(dataset.values).all()
    assert dataset.metadata.loc[0, "completeness"] < 1.0


def test_calendar_covariates_are_retained(tmp_path):
    frame = generate_demo_panel(days=4, points_per_day=24, seed=4)
    dataset = build_curves(frame, make_config(tmp_path))

    assert "temperature_c" in dataset.metadata
    assert "day_of_week" in dataset.metadata
    assert isinstance(dataset.metadata, DataFrame)
