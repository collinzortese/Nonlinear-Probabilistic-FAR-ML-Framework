"""Chronological rolling-origin splits with explicit leakage guards."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from functional_mlfar.config import SplitConfig


@dataclass(frozen=True, slots=True)
class RollingOrigin:
    """One forecast origin and its temporally ordered data partitions."""

    origin: int
    train_indices: NDArray[np.integer]
    validation_indices: NDArray[np.integer]
    test_indices: NDArray[np.integer]

    @property
    def horizon(self) -> int:
        return int(self.test_indices.size)


class RollingOriginSplitter:
    """Generate expanding or fixed-window forecast origins.

    ``origin`` is the first forecast target index. Every training and
    validation index is strictly earlier than every test index.
    """

    def __init__(self, config: SplitConfig):
        self.config = config

    def _train_indices(self, origin: int) -> NDArray[np.integer]:
        if self.config.mode == "expanding":
            start = 0
        else:
            window = int(self.config.window_size or 0)
            start = max(0, origin - window)
        return np.arange(start, origin, dtype=int)

    def initial_partitions(
        self, n_observations: int
    ) -> tuple[NDArray[np.integer], NDArray[np.integer]]:
        """Return the initial fit and validation blocks used for tuning."""

        config = self.config
        validation_end = config.initial_train + config.validation_size
        if validation_end > n_observations - config.horizon:
            raise ValueError("initial training and validation blocks exceed the data length")
        train = np.arange(0, config.initial_train, dtype=int)
        validation = np.arange(config.initial_train, validation_end, dtype=int)
        if validation.size and train.max() >= validation.min():
            raise AssertionError("initial training and validation blocks overlap")
        return train, validation

    def split(self, n_observations: int) -> list[RollingOrigin]:
        config = self.config
        first_test = config.initial_train + config.validation_size
        last_test = n_observations - config.horizon
        if first_test > last_test:
            raise ValueError(
                "not enough observations for the configured training, validation and horizon"
            )
        validation_indices = np.arange(
            config.initial_train,
            config.initial_train + config.validation_size,
            dtype=int,
        )
        folds: list[RollingOrigin] = []
        for origin in range(first_test, last_test + 1, config.step):
            fold = RollingOrigin(
                origin=origin,
                train_indices=self._train_indices(origin),
                validation_indices=validation_indices,
                test_indices=np.arange(origin, origin + config.horizon, dtype=int),
            )
            assert_no_leakage(fold)
            folds.append(fold)
        if not folds:
            raise ValueError("split configuration produced no forecast origins")
        return folds


def assert_no_leakage(fold: RollingOrigin) -> None:
    """Raise when any training or validation observation overlaps the test set."""

    train = np.asarray(fold.train_indices)
    validation = np.asarray(fold.validation_indices)
    test = np.asarray(fold.test_indices)
    if test.size == 0:
        raise AssertionError("test set must not be empty")
    if train.size and train.max() >= test.min():
        raise AssertionError("training data overlaps or follows the test period")
    if validation.size and validation.max() >= test.min():
        raise AssertionError("validation data overlaps or follows the test period")
