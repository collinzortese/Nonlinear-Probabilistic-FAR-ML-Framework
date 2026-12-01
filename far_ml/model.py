from __future__ import annotations

from math import ceil

import numpy as np


def _as_curves(curves: np.ndarray, name: str) -> np.ndarray:
    values = np.asarray(curves, dtype=float)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2D array of curves")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must contain only finite values")
    return values


def _lagged_samples(curves: np.ndarray, lag_order: int) -> tuple[np.ndarray, np.ndarray]:
    features = np.stack(
        [curves[index - lag_order : index].reshape(-1) for index in range(lag_order, len(curves))]
    )
    targets = curves[lag_order:]
    return features, targets


class _KernelRegressor:
    def __init__(self, alpha: float, kernel: str, bandwidth: float | None = None):
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        if kernel not in {"rbf", "linear"}:
            raise ValueError("kernel must be 'rbf' or 'linear'")
        if bandwidth is not None and bandwidth <= 0:
            raise ValueError("bandwidth must be positive")
        self.alpha = alpha
        self.kernel = kernel
        self.bandwidth = bandwidth

    def _kernel_matrix(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        if self.kernel == "linear":
            return left @ right.T / left.shape[1]
        distances = (
            np.sum(left * left, axis=1)[:, None]
            + np.sum(right * right, axis=1)[None, :]
            - 2 * left @ right.T
        )
        distances = np.maximum(distances, 0)
        return np.exp(-distances / (2 * self.bandwidth**2))

    def fit(self, features: np.ndarray, targets: np.ndarray) -> _KernelRegressor:
        self.features_ = features
        if self.kernel == "rbf" and self.bandwidth is None:
            distances = (
                np.sum(features * features, axis=1)[:, None]
                + np.sum(features * features, axis=1)[None, :]
                - 2 * features @ features.T
            )
            nonzero = distances[np.triu_indices(len(features), k=1)]
            nonzero = nonzero[nonzero > 0]
            self.bandwidth = float(np.sqrt(np.median(nonzero))) if len(nonzero) else 1.0
        gram = self._kernel_matrix(features, features)
        gram.flat[:: len(gram) + 1] += self.alpha
        self.coefficients_ = np.linalg.solve(gram, targets)
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        return self._kernel_matrix(features, self.features_) @ self.coefficients_


class KernelFunctionalAR:
    """Nonlinear functional autoregression with empirically calibrated intervals.

    Curves are rows (time) and grid locations are columns. The last portion of
    the supplied series is held out chronologically to calibrate pointwise
    absolute-residual intervals; the remaining lagged curves fit the model.
    """

    def __init__(
        self,
        lag_order: int = 1,
        alpha: float = 0.1,
        bandwidth: float | None = None,
        calibration_fraction: float = 0.2,
    ):
        if not isinstance(lag_order, int) or lag_order < 1:
            raise ValueError("lag_order must be a positive integer")
        if not 0 < calibration_fraction < 1:
            raise ValueError("calibration_fraction must be between 0 and 1")
        self.lag_order = lag_order
        self.alpha = alpha
        self.bandwidth = bandwidth
        self.calibration_fraction = calibration_fraction

    def fit(self, curves: np.ndarray) -> KernelFunctionalAR:
        values = _as_curves(curves, "curves")
        if len(values) <= self.lag_order:
            raise ValueError("curves must contain more observations than lag_order")
        features, targets = _lagged_samples(values, self.lag_order)
        if len(features) < 5:
            raise ValueError("at least five lagged samples are required for calibration")

        calibration_count = max(1, ceil(len(features) * self.calibration_fraction))
        split = len(features) - calibration_count
        if split < 2:
            raise ValueError("at least two lagged samples are required to fit the model")

        self.n_grid_points_ = values.shape[1]
        self.regressor_ = _KernelRegressor(self.alpha, "rbf", self.bandwidth)
        self.regressor_.fit(features[:split], targets[:split])
        calibration_predictions = self.regressor_.predict(features[split:])
        self.calibration_residuals_ = np.abs(targets[split:] - calibration_predictions)
        return self

    def predict(self, history: np.ndarray, level: float = 0.9) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not 0 < level < 1:
            raise ValueError("level must be between 0 and 1")
        values = _as_curves(history, "history")
        if not hasattr(self, "regressor_"):
            raise RuntimeError("fit must be called before predict")
        if values.shape[1] != self.n_grid_points_:
            raise ValueError("history curves must use the same grid as training curves")
        if len(values) < self.lag_order:
            raise ValueError("history must contain at least lag_order curves")
        feature = values[-self.lag_order :].reshape(1, -1)
        mean = self.regressor_.predict(feature)[0]
        radius = np.quantile(self.calibration_residuals_, level, axis=0)
        return mean, mean - radius, mean + radius


class LinearFunctionalAR:
    """Linear-kernel functional autoregression used as a model comparator."""

    def __init__(self, lag_order: int = 1, alpha: float = 0.1):
        if not isinstance(lag_order, int) or lag_order < 1:
            raise ValueError("lag_order must be a positive integer")
        self.lag_order = lag_order
        self.alpha = alpha

    def fit(self, curves: np.ndarray) -> LinearFunctionalAR:
        values = _as_curves(curves, "curves")
        if len(values) <= self.lag_order:
            raise ValueError("curves must contain more observations than lag_order")
        features, targets = _lagged_samples(values, self.lag_order)
        if len(features) < 2:
            raise ValueError("at least two lagged samples are required to fit the model")
        self.n_grid_points_ = values.shape[1]
        self.regressor_ = _KernelRegressor(self.alpha, "linear").fit(features, targets)
        return self

    def predict(self, history: np.ndarray) -> np.ndarray:
        values = _as_curves(history, "history")
        if not hasattr(self, "regressor_"):
            raise RuntimeError("fit must be called before predict")
        if values.shape[1] != self.n_grid_points_:
            raise ValueError("history curves must use the same grid as training curves")
        if len(values) < self.lag_order:
            raise ValueError("history must contain at least lag_order curves")
        return self.regressor_.predict(values[-self.lag_order :].reshape(1, -1))[0]


class Persistence:
    """Forecast the next temperature curve as the most recently observed curve."""

    def fit(self, curves: np.ndarray) -> Persistence:
        values = _as_curves(curves, "curves")
        if not len(values):
            raise ValueError("curves must not be empty")
        self.n_grid_points_ = values.shape[1]
        return self

    def predict(self, history: np.ndarray) -> np.ndarray:
        values = _as_curves(history, "history")
        if not hasattr(self, "n_grid_points_"):
            raise RuntimeError("fit must be called before predict")
        if values.shape[1] != self.n_grid_points_:
            raise ValueError("history curves must use the same grid as training curves")
        return values[-1]


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    errors = actual - predicted
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors**2))),
    }


def evaluate_forecasts(
    training_curves: np.ndarray,
    test_curves: np.ndarray,
    lag_order: int = 1,
    level: float = 0.9,
) -> dict[str, dict[str, float]]:
    """Evaluate one-step-ahead forecasts while extending history chronologically."""
    train = _as_curves(training_curves, "training_curves")
    test = _as_curves(test_curves, "test_curves")
    if train.shape[1] != test.shape[1]:
        raise ValueError("training and test curves must use the same grid")
    if not len(test):
        raise ValueError("test_curves must not be empty")

    nonlinear = KernelFunctionalAR(lag_order=lag_order).fit(train)
    linear = LinearFunctionalAR(lag_order=lag_order).fit(train)
    persistence = Persistence().fit(train)
    history = train.copy()
    predictions: dict[str, list[np.ndarray]] = {
        "nonlinear_far": [],
        "linear_far": [],
        "persistence": [],
    }
    lower_bounds: list[np.ndarray] = []
    upper_bounds: list[np.ndarray] = []

    for actual in test:
        mean, lower, upper = nonlinear.predict(history, level=level)
        predictions["nonlinear_far"].append(mean)
        predictions["linear_far"].append(linear.predict(history))
        predictions["persistence"].append(persistence.predict(history))
        lower_bounds.append(lower)
        upper_bounds.append(upper)
        history = np.vstack((history, actual))

    actual_values = np.asarray(test)
    results = {
        name: _metrics(actual_values, np.asarray(values))
        for name, values in predictions.items()
    }
    lower_array = np.asarray(lower_bounds)
    upper_array = np.asarray(upper_bounds)
    grid_coverages = np.mean(
        (actual_values >= lower_array) & (actual_values <= upper_array), axis=0
    )
    results["nonlinear_far"].update(
        {
            "interval_coverage": float(
                np.mean(grid_coverages)
            ),
            "minimum_grid_coverage": float(np.min(grid_coverages)),
            "mean_interval_width": float(np.mean(upper_array - lower_array)),
        }
    )
    return results


def temporal_dependence(curves: np.ndarray, max_lag: int = 5) -> dict[int, float]:
    """Return lagged correlations between successive observed functional curves."""
    values = _as_curves(curves, "curves")
    if not isinstance(max_lag, int) or max_lag < 1:
        raise ValueError("max_lag must be a positive integer")
    dependence: dict[int, float] = {}
    for lag in range(1, min(max_lag, len(values) - 1) + 1):
        earlier = values[:-lag].ravel()
        later = values[lag:].ravel()
        if np.std(earlier) == 0 or np.std(later) == 0:
            dependence[lag] = 0.0
        else:
            dependence[lag] = float(np.corrcoef(earlier, later)[0, 1])
    return dependence
