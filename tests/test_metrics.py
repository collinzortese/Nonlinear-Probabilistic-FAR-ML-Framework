from __future__ import annotations

import numpy as np

from functional_mlfar.evaluation.calibration import calibration_summary, reliability_table
from functional_mlfar.evaluation.point_metrics import mae, mise, rmse
from functional_mlfar.evaluation.prob_metrics import (
    energy_score,
    interval_coverage,
    pit_values,
    sample_crps,
    winkler_score,
)
from functional_mlfar.evaluation.tests import diebold_mariano, holm_adjust


def test_point_metrics_on_known_example():
    observed = np.array([[0.0, 2.0]])
    predicted = np.array([[1.0, 1.0]])

    assert rmse(observed, predicted) == 1.0
    assert mae(observed, predicted) == 1.0
    assert np.isclose(mise(observed, predicted, np.array([0.0, 1.0])), 1.0)


def test_crps_known_two_sample_estimate():
    samples = np.array([[[0.0]], [[2.0]]])
    observed = np.array([[1.0]])

    assert np.isclose(sample_crps(samples, observed)[0], 0.5)


def test_probabilistic_scores_and_calibration_are_finite():
    samples = np.array(
        [
            [[0.0, 0.0], [1.0, 1.0]],
            [[1.0, 1.0], [2.0, 2.0]],
            [[2.0, 2.0], [3.0, 3.0]],
        ]
    )
    observed = np.array([[1.5, 1.0], [2.0, 2.0]])

    assert sample_crps(samples, observed).shape == (2,)
    assert np.isfinite(energy_score(samples, observed)).all()
    assert np.allclose(
        interval_coverage(samples, observed, lower_quantile=0.0, upper_quantile=1.0), 1.0
    )
    assert np.isfinite(winkler_score(samples, observed)).all()
    pit = pit_values(samples, observed)
    assert reliability_table(pit).shape[0] == 10
    assert 0 <= calibration_summary(pit)["reliability_mean_absolute_error"] <= 1


def test_dm_and_holm_helpers():
    rng = np.random.default_rng(4)
    losses_a = rng.normal(1.0, 0.2, size=30)
    losses_b = losses_a + 0.1
    result = diebold_mariano(losses_a, losses_b)

    assert 0 <= result["p_value"] <= 1
    adjusted = holm_adjust({"a": 0.01, "b": 0.04, "c": 0.03})
    assert set(adjusted) == {"a", "b", "c"}
    assert all(0 <= value <= 1 for value in adjusted.values())
