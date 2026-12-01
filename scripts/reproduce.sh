#!/usr/bin/env bash
set -euo pipefail

uv sync --extra dev
uv run mlfar generate-demo --output data/raw/demo_panel.csv
uv run mlfar validate --config configs/experiment/quickstart.yaml
uv run mlfar run --config configs/experiment/quickstart.yaml
