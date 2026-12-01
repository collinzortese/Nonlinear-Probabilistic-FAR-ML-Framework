import unittest

import numpy as np

from far_ml import (
    KernelFunctionalAR,
    LinearFunctionalAR,
    Persistence,
    evaluate_forecasts,
    temporal_dependence,
)


def temperature_curves(count=50, grid_size=8):
    rng = np.random.default_rng(42)
    time = np.arange(count)
    grid = np.linspace(0, 2 * np.pi, grid_size, endpoint=False)
    level = np.zeros(count)
    for index in range(1, count):
        level[index] = 0.8 * level[index - 1] + 0.2 * np.sin(index / 5)
    return (
        14
        + level[:, None]
        + (5 + 0.2 * np.cos(time / 4))[:, None] * np.sin(grid)[None, :]
        + rng.normal(0, 0.2, (count, grid_size))
    )


class FunctionalModelTests(unittest.TestCase):
    def test_nonlinear_model_predicts_pointwise_intervals(self):
        curves = temperature_curves()
        model = KernelFunctionalAR(lag_order=2).fit(curves[:40])
        mean, lower, upper = model.predict(curves[:40], level=0.8)

        self.assertEqual(mean.shape, (curves.shape[1],))
        self.assertTrue(np.all(lower <= mean))
        self.assertTrue(np.all(mean <= upper))
        self.assertTrue(np.isfinite(mean).all())

    def test_model_rejects_mismatched_grid_and_invalid_level(self):
        model = KernelFunctionalAR().fit(temperature_curves()[:30])
        with self.assertRaises(ValueError):
            model.predict(np.ones((2, 3)))
        with self.assertRaises(ValueError):
            model.predict(temperature_curves()[:2], level=1)

    def test_interval_width_is_calibrated_per_grid_point(self):
        rng = np.random.default_rng(9)
        time = np.arange(100)
        curves = np.column_stack(
            (
                12 + np.sin(time / 8) + rng.normal(0, 0.1, len(time)),
                4 + rng.normal(0, 5, len(time)),
            )
        )
        model = KernelFunctionalAR().fit(curves[:80])
        _, lower, upper = model.predict(curves[:80])

        self.assertGreater((upper - lower)[1], (upper - lower)[0])

    def test_linear_and_persistence_baselines_return_curve_shapes(self):
        curves = temperature_curves()
        history = curves[:35]
        self.assertEqual(LinearFunctionalAR(lag_order=2).fit(history).predict(history).shape, (8,))
        np.testing.assert_array_equal(Persistence().fit(history).predict(history), history[-1])

    def test_chronological_evaluation_reports_metrics_and_interval_calibration(self):
        curves = temperature_curves()
        results = evaluate_forecasts(curves[:40], curves[40:], lag_order=2)

        self.assertEqual(set(results), {"nonlinear_far", "linear_far", "persistence"})
        for name in results:
            self.assertGreaterEqual(results[name]["mae"], 0)
            self.assertGreaterEqual(results[name]["rmse"], 0)
        self.assertGreaterEqual(results["nonlinear_far"]["interval_coverage"], 0)
        self.assertLessEqual(results["nonlinear_far"]["interval_coverage"], 1)
        self.assertGreaterEqual(results["nonlinear_far"]["minimum_grid_coverage"], 0)
        self.assertLessEqual(results["nonlinear_far"]["minimum_grid_coverage"], 1)
        self.assertGreater(results["nonlinear_far"]["mean_interval_width"], 0)

    def test_temporal_dependence_is_bounded_and_lagged(self):
        dependence = temporal_dependence(temperature_curves(), max_lag=3)

        self.assertEqual(set(dependence), {1, 2, 3})
        self.assertTrue(all(-1 <= value <= 1 for value in dependence.values()))

    def test_fit_requires_enough_data_for_calibration(self):
        with self.assertRaises(ValueError):
            KernelFunctionalAR(lag_order=1).fit(temperature_curves(5))


if __name__ == "__main__":
    unittest.main()
