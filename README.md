# Functional TS ML-FAR

A leakage-safe, config-driven implementation of a nonlinear probabilistic functional autoregressive forecasting framework. The repository turns daily or other regular intra-period observations into smooth functional curves, reduces them with weighted FPCA, fits classical and optional neural score-space models, reconstructs predictive curves, and scores point and distributional forecasts over chronological rolling origins.

The reference specification is retained at `docs/reference/technical-implementation-design.docx`. The implementation map in `docs/implementation_mapping.md` links each design section to its code surface.

## What works today

- CSV and Parquet ingestion with configurable timestamp and value columns.
- Regular curve construction, completeness checks, gap reporting and short-gap interpolation.
- B-spline and Fourier smoothing with roughness penalties.
- L2-weighted FPCA using trapezoidal quadrature, projection for later curves, retained truncation residuals and FVE-based component selection.
- Expanding and fixed-window rolling-origin splits with explicit no-leakage guards.
- Seasonal naive, FAR(1), FAR(p), and an optional PyTorch MLP/GRU/LSTM Gaussian ML-FAR.
- Recursive multi-step score sampling, functional reconstruction and pointwise plus simultaneous bands.
- RMSE, MAE, MISE, sample CRPS, energy score, interval coverage, interval width, Winkler score and PIT calibration.
- Pairwise Diebold-Mariano comparisons with HAC variance support.
- Resolved configuration, environment metadata, per-origin metrics, calibration tables and example forecast artifacts.

The base install is intentionally lightweight. PyTorch, scikit-fda, MLflow, Optuna and R are optional integrations rather than requirements for the core pipeline.

## Quick start

Requirements: Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev
uv run mlfar generate-demo --output data/raw/demo_panel.csv
uv run mlfar validate --config configs/experiment/quickstart.yaml
uv run mlfar run --config configs/experiment/quickstart.yaml
uv run pytest
```

Or run the full smoke sequence:

```bash
make run
```

The quickstart writes its artifacts to `results/runs/quickstart/`. Important files are:

- `metrics_summary.csv` and `metrics_summary.json`: headline point, probabilistic and calibration results.
- `forecast_metrics.csv`: one row per model and rolling origin.
- `statistical_tests.csv`: pairwise Diebold-Mariano comparisons.
- `reliability_<model>.csv`: PIT reliability table.
- `example_forecast_<model>.npz`: observed and forecast curves for the first origin.
- `resolved_config.yaml`, `run_metadata.json`, `data_quality_summary.json`: run provenance.

For the neural probabilistic model:

```bash
uv sync --extra neural
uv run mlfar generate-demo --output data/raw/demo_panel.csv
uv run mlfar run --config configs/experiment/prob_neural.yaml
```

## System flow

```mermaid
flowchart LR
    A[CSV or Parquet] --> B[Ingest and validate]
    B --> C[Build regular curves]
    C --> D[Curve-local smoothing]
    D --> E[Rolling-origin splitter]
    E --> F[Train-only weighted FPCA]
    F --> G[Lag matrices and score models]
    G --> H[Recursive score samples]
    H --> I[Curve reconstruction and residual noise]
    I --> J[Point metrics, proper scores, calibration, tests]
    J --> K[Versioned result artifacts]
```

The central invariant is that FPCA, score standardisation and model fitting occur only on data strictly earlier than the forecast target. Smoothing is curve-local and can therefore run before splitting without sharing future cross-sectional information.

## Data contract

The input is long-form data with one row per timestamp:

```csv
timestamp,demand_mw,temperature_c
2021-01-01 00:00:00,62.1,8.2
2021-01-01 01:00:00,59.4,7.9
```

`data.frequency` and `data.curve_period` must produce an integer number of grid points. The default demonstration uses hourly observations and one daily curve, giving a 24-point functional domain.

```yaml
data:
  source: data/raw/demo_panel.csv
  timestamp_col: timestamp
  value_col: demand_mw
  frequency: 1h
  curve_period: 1D
  domain: [0, 24]
  missing_policy: interpolate_short
  min_completeness: 0.95
  max_gap: 2
```

## Configuration

Each experiment declares its data contract, smoothing, FPCA, split policy, evaluation settings, model zoo and output directory. Start from `configs/experiment/quickstart.yaml`; reusable model templates are under `configs/model/`.

Current model types:

| Type | Description | Extra |
|---|---|---|
| `naive` | Seasonal score benchmark with empirical difference bootstrap | Base |
| `far` | Ridge FAR(1) or FAR(p) with multivariate residual bootstrap | Base |
| `neural` | MLP, GRU or LSTM encoder with a diagonal Gaussian head | `neural` |

The neural model supports multi-horizon recursive sampling. Direct multi-horizon heads, Student-t, low-rank covariance, full Cholesky, MDN and quantile heads are natural extensions of the same model contract.

## Tests

The test suite covers curve construction, L2 orthonormality of FPCA components, transform/inverse consistency, chronological split leakage, metric correctness, model shape contracts, and an end-to-end rolling experiment.

```bash
make test
make lint
```

## Repository layout

```text
functional-ts-mlfar/
├── configs/                  Experiment, data, FPCA and model configuration
├── data/                     Raw, interim and processed data roots
├── docs/                     Architecture, implementation map and reference design
├── R/benchmarks/             Optional R cross-check interface
├── results/                  Tables, figures, run artifacts
├── scripts/                  Reproduction helpers
├── src/functional_mlfar/
│   ├── data/                 Ingestion, validation, curve construction
│   ├── functional/           Basis smoothing and weighted FPCA
│   ├── splits/               Leakage-safe rolling origins
│   ├── models/               Naive, FAR and optional neural models
│   ├── forecast/             Sampling, reconstruction and bands
│   ├── evaluation/           Point, probabilistic, calibration and tests
│   ├── experiments/          Config-driven runner
│   └── utils/                Seeds, I/O, logging and synthetic data
└── tests/                    Unit and end-to-end tests
```

## Reproducibility

- `set_seed` seeds Python, NumPy and PyTorch and configures deterministic Torch where available.
- Every run saves its resolved configuration and package metadata.
- Data are consumed as immutable inputs; generated run artifacts live under `results/runs/`.
- `pyproject.toml` plus `uv.lock` define the Python environment; `Dockerfile` provides a CPU runtime image.
- `dvc.yaml` sketches the input-to-result lineage for environments using DVC.

## Current boundaries

This repository is a runnable MVP, not a claim that every research extension in the design document is complete. The next high-value increments are hyperparameter search over the validation block, robustness grid orchestration, R benchmark execution, MLflow logging, direct multi-horizon heads, richer covariance heads, and a complete Model Confidence Set implementation. Each has an explicit extension point in the current architecture.
