from __future__ import annotations

import json

import yaml

from functional_mlfar.config import load_experiment_config
from functional_mlfar.experiments.runner import run_experiment
from functional_mlfar.utils.demo import write_demo_panel


def test_minimal_experiment_runs_end_to_end(tmp_path):
    data_path = tmp_path / "panel.csv"
    output_path = tmp_path / "run"
    config_path = tmp_path / "experiment.yaml"
    write_demo_panel(data_path, days=150, seed=11)

    config = {
        "seed": 11,
        "data": {
            "source": str(data_path),
            "timestamp_col": "timestamp",
            "value_col": "demand_mw",
            "frequency": "1h",
            "curve_period": "1D",
            "domain": [0, 24],
            "missing_policy": "interpolate_short",
            "min_completeness": 0.9,
            "max_gap": 2,
        },
        "smoothing": {"method": "bspline", "n_basis": 8, "smoothing_parameter": 0.01},
        "fpca": {"n_components": 3, "fve": 0.95},
        "splits": {
            "initial_train": 70,
            "validation_size": 20,
            "horizon": 1,
            "step": 10,
            "mode": "expanding",
            "refit_every": 20,
        },
        "evaluation": {
            "n_samples": 40,
            "quantiles": [0.025, 0.1, 0.5, 0.9, 0.975],
        },
        "models": [
            {"name": "naive", "type": "naive", "params": {"seasonal_lag": 7}},
            {"name": "far1", "type": "far", "params": {"lag": 1, "alpha": 0.1}},
        ],
        "output": {"directory": str(output_path)},
    }
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    resolved = load_experiment_config(config_path, project_root=tmp_path)
    result = run_experiment(resolved)

    assert result.metrics_path.exists()
    assert result.summary_path.exists()
    assert (output_path / "metrics_summary.csv").exists()
    assert (output_path / "data_quality_summary.json").exists()
    assert set(result.summary) == {"far1", "naive"}
    payload = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert "calibration" in payload
    assert "fpca" in payload
