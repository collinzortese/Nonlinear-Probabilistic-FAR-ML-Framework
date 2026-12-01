# Reproducibility

## Local environment

The primary environment uses Python 3.11 or 3.12 with `uv`. `uv.lock` should be committed after the first successful `uv sync`.

```bash
uv sync --extra dev
uv run pytest
```

## Container

```bash
docker build -t functional-ts-mlfar .
docker run --rm functional-ts-mlfar --help
```

Mount a data directory and configuration for real runs:

```bash
docker run --rm \
  -v "$PWD/data:/app/data" \
  -v "$PWD/results:/app/results" \
  functional-ts-mlfar run --config configs/experiment/quickstart.yaml
```

## Run provenance

Every run writes:

- `resolved_config.yaml`
- `run_metadata.json` with Python, platform and package versions
- `data_quality_summary.json`
- per-origin and aggregate metrics
- calibration and statistical test tables
- example forecast arrays

## Seed policy

`set_seed` controls Python, NumPy and optional PyTorch randomness. Model sampling uses per-model NumPy generators derived from the experiment seed. Re-running the same config on the same software stack should reproduce the result tables.
