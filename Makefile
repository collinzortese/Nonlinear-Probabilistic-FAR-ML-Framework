.PHONY: setup demo validate run run-neural test lint format clean

setup:
	uv sync --extra dev

demo:
	uv run mlfar generate-demo --output data/raw/demo_panel.csv

validate: demo
	uv run mlfar validate --config configs/experiment/quickstart.yaml

run: validate
	uv run mlfar run --config configs/experiment/quickstart.yaml

run-neural: validate
	uv run --extra neural mlfar run --config configs/experiment/prob_neural.yaml

test:
	uv run pytest

lint:
	uv run ruff check src tests

format:
	uv run ruff format src tests

clean:
	rm -rf results/runs/* .pytest_cache .ruff_cache htmlcov
