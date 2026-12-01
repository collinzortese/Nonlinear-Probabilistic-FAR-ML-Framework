from __future__ import annotations

import json

import yaml

from functional_mlfar.cli import main


def test_generate_demo_and_validate_commands(tmp_path, capsys):
    data_path = tmp_path / "panel.csv"
    report_path = tmp_path / "validation.json"
    config_path = tmp_path / "validate.yaml"
    config = {
        "data": {
            "source": str(data_path),
            "timestamp_col": "timestamp",
            "value_col": "demand_mw",
            "frequency": "1h",
            "curve_period": "1D",
            "domain": [0, 24],
            "min_completeness": 0.9,
            "max_gap": 2,
        },
        "smoothing": {"method": "bspline", "n_basis": 8, "smoothing_parameter": 0.01},
        "fpca": {"n_components": 3, "fve": 0.95},
        "splits": {"initial_train": 10, "validation_size": 2, "horizon": 1},
        "evaluation": {"n_samples": 20, "quantiles": [0.1, 0.5, 0.9]},
        "models": [{"name": "naive", "type": "naive", "params": {"seasonal_lag": 2}}],
        "output": {"directory": str(tmp_path / "run")},
    }
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    assert (
        main(
            [
                "generate-demo",
                "--output",
                str(data_path),
                "--days",
                "20",
                "--points-per-day",
                "24",
                "--seed",
                "3",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "validate",
                "--config",
                str(config_path),
                "--project-root",
                str(tmp_path),
                "--output",
                str(report_path),
            ]
        )
        == 0
    )
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["valid"] is True
    assert payload["curves"]["count"] == 20
    assert "valid" in capsys.readouterr().out
