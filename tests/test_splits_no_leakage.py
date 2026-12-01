from __future__ import annotations

import numpy as np

from functional_mlfar.config import SplitConfig
from functional_mlfar.splits.rolling import RollingOriginSplitter


def test_initial_partitions_are_chronological():
    splitter = RollingOriginSplitter(
        SplitConfig(initial_train=10, validation_size=3, horizon=2, step=1)
    )
    train, validation = splitter.initial_partitions(25)

    assert train.min() >= 0
    assert train.max() < validation.min()
    assert np.intersect1d(train, validation).size == 0


def test_test_origins_are_strictly_after_history():
    splitter = RollingOriginSplitter(
        SplitConfig(initial_train=10, validation_size=3, horizon=2, step=2)
    )
    folds = splitter.split(26)

    assert folds
    for fold in folds:
        assert fold.train_indices.max() < fold.test_indices.min()
        assert fold.validation_indices.max() < fold.test_indices.min()
        assert np.array_equal(fold.test_indices, np.arange(fold.origin, fold.origin + 2))


def test_rolling_window_has_expected_size():
    splitter = RollingOriginSplitter(
        SplitConfig(
            initial_train=20,
            validation_size=5,
            horizon=1,
            step=5,
            mode="rolling",
            window_size=12,
        )
    )
    folds = splitter.split(50)

    assert any(len(fold.train_indices) == 12 for fold in folds)
    assert all(len(fold.train_indices) <= 12 for fold in folds)
