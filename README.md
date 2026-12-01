# Nonlinear-Probabilistic-FAR-ML-Framework

A small, runnable prototype for forecasting temperature curves with a nonlinear
functional autoregressive (FAR) model. Each row of the input is one observation
in time and each column is a location on the curve's shared grid (for example,
hourly temperatures during a day).

## What it includes

- A Gaussian-kernel FAR model that maps recent curves to the next curve.
- Empirically calibrated, pointwise prediction intervals from a chronological
  calibration segment.
- Linear FAR and persistence benchmarks evaluated on the same one-step-ahead
  forecasts.
- Mean absolute error, root mean squared error, average and minimum grid-point
  interval coverage, interval width, and lagged curve correlations.
- A reproducible synthetic temperature example to exercise the full workflow.

The intervals are residual-based pointwise intervals, not a full predictive
distribution or a guarantee of simultaneous coverage for an entire curve. The
included synthetic data is for demonstration only; use real temperature curves
to draw scientific conclusions. Functional statistical and machine-learning
baselines beyond the included linear FAR and persistence models remain future
work.

## Run

Python 3.10+ and NumPy are required:

```bash
python -m pip install -r requirements.txt
python -m far_ml
```

To evaluate a dataset, provide a headerless CSV with one chronological curve per
row and equally spaced grid values per row:

```bash
python -m far_ml temperature_curves.csv --lag 2 --test-size 30 --level 0.9
```

The final `test-size` curves are forecast one at a time; each realized test curve
is then added to history for the next forecast. Earlier curves are used for
training and chronological interval calibration. `--lag` controls the number
of previous curves in the autoregressive input.

## Tests

```bash
python -m unittest discover -s tests
```
