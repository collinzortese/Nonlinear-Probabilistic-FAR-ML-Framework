# Implementation Map

| Design section | Capability | Implementation |
|---|---|---|
| 2 | Linear, config-driven pipeline | `src/functional_mlfar/experiments/runner.py`, `configs/experiment/` |
| 3 | Python-first stack, optional R bridge | `pyproject.toml`, `R/README.md` |
| 4 | Repository structure | `README.md`, `src/functional_mlfar/` |
| 5.1 | Dataset schema | `configs/data/electricity.yaml`, `config.py` |
| 5.2 | Ingestion and validation | `data/ingest.py`, `data/validate.py` |
| 5.3 | Curve construction | `data/curves.py` |
| 6.1 | Basis smoothing and penalties | `functional/basis.py`, `functional/smoothing.py` |
| 6.2 | Weighted FPCA and residual retention | `functional/fpca.py` |
| 7 | Common model interface | `models/base.py` |
| 7.1 | Naive and FAR benchmarks | `models/naive.py`, `models/far.py` |
| 7.2 | Probabilistic ML-FAR | `models/neural.py` |
| 7.3 | Recursive multi-step sampling | `models/*.py`, `models/base.py` |
| 8 | Reconstruction and prediction bands | `forecast/` |
| 9 | Rolling-origin splits and refits | `splits/rolling.py`, `experiments/runner.py` |
| 10 | Hyperparameter selection | Validation partitions and model configs are in place; Optuna orchestration is a documented extension |
| 11.1 | Point metrics | `evaluation/point_metrics.py` |
| 11.2 | Probabilistic metrics and calibration | `evaluation/prob_metrics.py`, `evaluation/calibration.py` |
| 11.3 | Statistical comparison | `evaluation/tests.py` (Diebold-Mariano and Holm) |
| 12 | Robustness and sensitivity | `configs/experiment/robustness.yaml` defines levels; grid orchestration is a documented extension |
| 13 | Reproducibility | `utils/seed.py`, resolved configs, metadata, Docker and CI |
| 14 | Delivery plan | `README.md` current-boundaries section |
| 15 | Chapter 3 traceability | This table |
| 16 | Risk mitigation | Leakage tests, residual-aware reconstruction, configurable refits, file-based R bridge |
| 17 | Thesis outputs | Metrics, reliability tables, example forecasts, result directories |
