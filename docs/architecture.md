# Architecture

## Design goals

1. Preserve temporal ordering at every stage.
2. Keep FPCA and model fitting inside each training window.
3. Separate observed-curve construction, score-space modelling and curve reconstruction.
4. Make every experiment reproducible from one YAML file.
5. Keep optional research dependencies out of the base runtime.

## Processing stages

### 1. Ingestion and validation

`read_panel` normalises timestamps, sorts observations and retains optional covariates. `validate_panel` reports duplicate timestamps, missing values, irregular spacing, curve completeness and gap sizes. Fatal validation errors stop the pipeline before curve construction.

### 2. Functional observation construction

`build_curves` reshapes a regular long-form panel into a matrix with shape `(n_curves, n_grid_points)`. Short missing runs are interpolated only within a curve. The returned `FunctionalDataset` carries the common grid, period labels and per-curve metadata.

### 3. Curve-local smoothing

`BSplineSmoother` and `FourierSmoother` are represented by the same `smooth_curves` function. Smoothing uses only observations from the same curve, so it does not introduce future cross-sectional leakage when applied before the rolling splitter.

### 4. Weighted FPCA

`WeightedFPCA` uses trapezoidal L2 quadrature weights. The weighted centred matrix is decomposed with SVD:

```text
X_c(t, u) = X(t, u) - mu(u)
X_w = X_c * sqrt(w)
X_w = U S V^T
phi = V / sqrt(w)
xi = X_c * (phi^T * w)
X_hat = mu + xi phi
```

The retained residual matrix contains the truncation error. Reconstruction can bootstrap complete residual rows, preserving cross-grid dependence in predictive bands.

### 5. Rolling-origin evaluation

`RollingOriginSplitter` creates forecast origins after the initial training and validation blocks. At each origin, all training and validation indices are strictly earlier than every test target. The runner refits FPCA and the model on a configurable cadence. Between refits, new curves are projected with the existing FPCA basis; they are never used to update that basis.

### 6. Score-space models

All models implement the `ScoreForecaster` contract:

- `fit(scores)` learns from chronological training scores.
- `predict(history, horizon)` returns a deterministic score path.
- `predict_samples(history, horizon, n_samples, rng)` returns sampled score paths.
- `forecast(...)` adds point and quantile summaries.

The base package implements seasonal naive and ridge FAR models. The optional neural model uses an MLP, GRU or LSTM encoder and a diagonal Gaussian output head.

### 7. Reconstruction and scoring

`reconstruct_curves` maps sampled score paths back to the functional grid and optionally adds bootstrapped truncation residuals. `pointwise_quantiles`, `simultaneous_bands`, point metrics, proper scores and calibration summaries operate on the reconstructed curves.

## Reproducibility controls

- Split generators are deterministic and chronological.
- Model residuals and sampling use explicit NumPy generators.
- FPCA is deterministic up to sign conventions; sign does not affect reconstruction.
- Every run stores the resolved configuration, package versions, Python version and platform.
- Neural training seeds PyTorch and uses deterministic algorithms when available.

## Failure behaviour

The pipeline fails early for missing required columns, duplicate timestamps, impossible split geometry, insufficient FPCA history, missing values after configured interpolation, non-finite model output, or model-specific dependency gaps. Validation warnings that are not fatal remain visible in `data_quality_issues.csv`.
