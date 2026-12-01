"""Command-line entry points for the functional ML-FAR framework."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from functional_mlfar import __version__
from functional_mlfar.config import load_experiment_config
from functional_mlfar.data import build_curves, read_panel, validate_panel
from functional_mlfar.experiments.runner import run_experiment
from functional_mlfar.utils.demo import write_demo_panel
from functional_mlfar.utils.io import write_json
from functional_mlfar.utils.logging import configure_logging

LOGGER = logging.getLogger(__name__)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mlfar",
        description="Leakage-safe probabilistic functional time-series forecasting",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("generate-demo", help="write a synthetic daily panel")
    demo.add_argument("--output", type=Path, default=Path("data/raw/demo_panel.csv"))
    demo.add_argument("--days", type=int, default=420)
    demo.add_argument("--points-per-day", type=int, default=24)
    demo.add_argument("--seed", type=int, default=42)

    validate = subparsers.add_parser("validate", help="validate configuration and input data")
    validate.add_argument("--config", type=Path, required=True)
    validate.add_argument("--project-root", type=Path, default=Path.cwd())
    validate.add_argument("--output", type=Path, help="optional path for the JSON report")

    run = subparsers.add_parser("run", help="run a complete rolling-origin experiment")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--project-root", type=Path, default=Path.cwd())

    return parser


def _command_generate_demo(args: argparse.Namespace) -> int:
    output = args.output.resolve()
    frame = write_demo_panel(
        output,
        days=args.days,
        points_per_day=args.points_per_day,
        seed=args.seed,
    )
    LOGGER.info("Wrote %s rows to %s", len(frame), output)
    return 0


def _command_validate(args: argparse.Namespace) -> int:
    config = load_experiment_config(args.config, project_root=args.project_root)
    frame = read_panel(
        config.data.source,
        timestamp_col=config.data.timestamp_col,
        value_col=config.data.value_col,
    )
    report = validate_panel(
        frame,
        timestamp_col=config.data.timestamp_col,
        value_col=config.data.value_col,
        frequency=config.data.frequency,
        curve_period=config.data.curve_period,
        min_completeness=config.data.min_completeness,
    )
    dataset = None
    if report.is_valid:
        dataset = build_curves(frame, config.data)
    payload = {
        "valid": report.is_valid,
        "source": str(config.data.source),
        "summary": report.summary,
        "curves": None
        if dataset is None
        else {
            "count": dataset.n_curves,
            "grid_points": dataset.n_points,
            "domain": [float(dataset.grid[0]), float(dataset.grid[-1])],
        },
        "issues": [asdict(issue) for issue in report.issues],
    }
    if args.output is not None:
        write_json(args.output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if report.is_valid else 1


def _command_run(args: argparse.Namespace) -> int:
    config = load_experiment_config(args.config, project_root=args.project_root)
    result = run_experiment(config)
    print(f"Artifacts: {result.output_directory}")
    print(f"Metrics: {result.summary_path}")
    print(json.dumps(result.summary, indent=2, sort_keys=True))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    if args.command == "generate-demo":
        return _command_generate_demo(args)
    if args.command == "validate":
        return _command_validate(args)
    if args.command == "run":
        return _command_run(args)
    parser.error(f"unsupported command: {args.command}")
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
