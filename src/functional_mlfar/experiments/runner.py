"""Config-driven rolling-origin experiment runner."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from functional_mlfar.config import ExperimentConfig
from functional_mlfar.data import build_curves, read_panel, validate_panel
from functional_mlfar.evaluation.calibration import calibration_summary, reliability_table
from functional_mlfar.evaluation.point_metrics import mae, mise, rmse
from functional_mlfar.evaluation.prob_metrics import (
    energy_score,
    interval_coverage,
    mean_interval_width,
    pit_values,
    sample_crps,
    winkler_score,
)
from functional_mlfar.evaluation.tests import pairwise_diebold_mariano
from functional_mlfar.forecast.bands import pointwise_quantiles, simultaneous_bands
from functional_mlfar.forecast.reconstruct import reconstruct_curves
from functional_mlfar.functional.fpca import WeightedFPCA
from functional_mlfar.functional.smoothing import smooth_curves
from functional_mlfar.models import create_model
from functional_mlfar.splits import RollingOriginSplitter
from functional_mlfar.utils.io import ensure_directory, run_metadata, write_json, write_yaml
from functional_mlfar.utils.seed import set_seed

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ExperimentResult:
    """Paths and headline metrics produced by an experiment run."""

    output_directory: Path
    summary: dict[str, dict[str, float]]
    metrics_path: Path
    summary_path: Path


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def _write_data_quality(config: ExperimentConfig, frame: pd.DataFrame, output_dir: Path) -> None:
    report = validate_panel(
        frame,
        timestamp_col=config.data.timestamp_col,
        value_col=config.data.value_col,
        frequency=config.data.frequency,
        curve_period=config.data.curve_period,
        min_completeness=config.data.min_completeness,
    )
    report.curve_quality.to_csv(output_dir / "curve_quality.csv", index=False)
    report.to_frame().to_csv(output_dir / "data_quality_issues.csv", index=False)
    write_json(output_dir / "data_quality_summary.json", report.summary)
    if not report.is_valid:
        fatal = [issue.message for issue in report.issues if issue.severity == "error"]
        raise ValueError("Input data failed validation: " + "; ".join(fatal))


def _summarise(metrics: pd.DataFrame) -> dict[str, dict[str, float]]:
    numeric = metrics.select_dtypes(include=[np.number]).columns
    summary: dict[str, dict[str, float]] = {}
    for model_name, group in metrics.groupby("model", sort=True):
        summary[str(model_name)] = {
            column: float(group[column].mean()) for column in numeric if column != "origin_index"
        }
        summary[str(model_name)].update(
            {
                f"{column}_std": float(group[column].std(ddof=0))
                for column in numeric
                if column not in {"origin_index"}
            }
        )
    return summary


def _statistical_tests(metrics: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for metric_name in ("crps", "mise"):
        losses = {
            str(name): group.sort_values("origin_index")[metric_name].to_numpy(dtype=float)
            for name, group in metrics.groupby("model", sort=True)
        }
        for row in pairwise_diebold_mariano(losses, max_lag=0):
            rows.append({"metric": metric_name, **row})
    return pd.DataFrame(rows)


def run_experiment(config: ExperimentConfig) -> ExperimentResult:
    """Run FPCA + model zoo + reconstruction + evaluation for one config."""

    output_dir = ensure_directory(config.output.directory)
    set_seed(config.seed)
    LOGGER.info("Loading %s", config.data.source)
    frame = read_panel(
        config.data.source,
        timestamp_col=config.data.timestamp_col,
        value_col=config.data.value_col,
    )
    _write_data_quality(config, frame, output_dir)
    dataset = build_curves(frame, config.data)
    dataset.metadata.to_csv(output_dir / "curves_metadata.csv", index=False)

    LOGGER.info("Smoothing %s curves on %s grid points", dataset.n_curves, dataset.n_points)
    smoothed = smooth_curves(dataset.values, dataset.grid, config.smoothing)
    splitter = RollingOriginSplitter(config.splits)
    folds = splitter.split(dataset.n_curves)
    LOGGER.info("Evaluating %s rolling origins", len(folds))

    write_yaml(output_dir / "resolved_config.yaml", config.to_dict())
    write_json(
        output_dir / "run_metadata.json",
        {
            **run_metadata(),
            "seed": config.seed,
            "n_curves": dataset.n_curves,
            "n_grid_points": dataset.n_points,
            "n_origins": len(folds),
            "horizon": config.splits.horizon,
        },
    )

    metrics_rows: list[dict[str, Any]] = []
    pit_by_model: dict[str, list[np.ndarray]] = {}
    fpca_by_model: dict[str, dict[str, Any]] = {}

    for model_index, model_config in enumerate(config.models):
        LOGGER.info("Evaluating model %s", model_config.name)
        model = create_model(model_config)
        model_rng = np.random.default_rng(config.seed + 1000 + model_index)
        fpca: WeightedFPCA | None = None
        last_fit_origin: int | None = None
        first_forecast_saved = False
        pit_by_model[model_config.name] = []

        for fold in folds:
            refit = (
                fpca is None
                or last_fit_origin is None
                or (fold.origin - last_fit_origin >= config.splits.refit_every)
            )
            if refit:
                fpca = WeightedFPCA(
                    n_components=config.fpca.n_components,
                    fve=config.fpca.fve,
                ).fit(smoothed[fold.train_indices], dataset.grid)
                scores = fpca.transform(smoothed)
                model.fit(scores[fold.train_indices])
                last_fit_origin = fold.origin
                fpca_by_model[model_config.name] = {
                    "n_components": fpca.n_components_,
                    "variance_explained": fpca.variance_explained,
                }
            elif fpca is not None:
                scores = fpca.transform(smoothed)
            else:  # defensive: impossible after the branch above
                raise RuntimeError("FPCA state is unavailable")

            history = scores[: fold.origin]
            forecast = model.forecast(
                history,
                horizon=config.splits.horizon,
                n_samples=config.evaluation.n_samples,
                quantiles=config.evaluation.quantiles,
                rng=model_rng,
            )
            curves = reconstruct_curves(
                fpca,
                forecast.samples,
                include_truncation_residual=True,
                rng=model_rng,
            )
            point_curves = fpca.inverse(forecast.point)
            target = smoothed[fold.test_indices]
            if target.shape != point_curves.shape:
                raise RuntimeError("target and forecast shapes differ")

            quantiles = pointwise_quantiles(curves, (0.025, 0.5, 0.975))
            crps_by_step = sample_crps(curves, target)
            energy_by_step = energy_score(curves, target)
            coverage_80 = interval_coverage(
                curves,
                target,
                lower_quantile=0.1,
                upper_quantile=0.9,
            )
            coverage_95 = interval_coverage(
                curves,
                target,
                lower_quantile=0.025,
                upper_quantile=0.975,
            )
            width_80 = mean_interval_width(curves, lower_quantile=0.1, upper_quantile=0.9)
            width_95 = mean_interval_width(curves, lower_quantile=0.025, upper_quantile=0.975)
            winkler = winkler_score(curves, target, alpha=0.05)
            pit = pit_values(curves, target)
            joint_lower, joint_upper, joint_scale = simultaneous_bands(curves, target_coverage=0.95)
            joint_covered = np.all((target >= joint_lower) & (target <= joint_upper), axis=1)
            pit_by_model[model_config.name].append(pit.reshape(-1))

            metrics_rows.append(
                {
                    "model": model_config.name,
                    "origin_index": fold.origin,
                    "origin_period": str(dataset.origins[fold.origin]),
                    "target_period": str(dataset.origins[fold.test_indices[0]]),
                    "rmse": rmse(target, point_curves),
                    "mae": mae(target, point_curves),
                    "mise": mise(target, point_curves, dataset.grid),
                    "crps": float(np.mean(crps_by_step)),
                    "energy_score": float(np.mean(energy_by_step)),
                    "coverage_80": float(np.mean(coverage_80)),
                    "coverage_95": float(np.mean(coverage_95)),
                    "width_80": float(np.mean(width_80)),
                    "width_95": float(np.mean(width_95)),
                    "winkler_95": float(np.mean(winkler)),
                    "joint_coverage_95": float(np.mean(joint_covered)),
                    "joint_band_scale": float(joint_scale),
                    "pit_mean": float(np.mean(pit)),
                    "fpca_components": int(fpca.n_components_),
                    "fpca_variance_explained": float(fpca.variance_explained),
                }
            )

            if not first_forecast_saved:
                np.savez_compressed(
                    output_dir / f"example_forecast_{_safe_name(model_config.name)}.npz",
                    point=point_curves,
                    target=target,
                    quantile_025=quantiles[0.025],
                    quantile_500=quantiles[0.5],
                    quantile_975=quantiles[0.975],
                    period=str(dataset.origins[fold.test_indices[0]]),
                )
                first_forecast_saved = True

    metrics = pd.DataFrame(metrics_rows)
    metrics_path = output_dir / "forecast_metrics.csv"
    metrics.to_csv(metrics_path, index=False)
    summary = _summarise(metrics)

    calibration_rows: list[dict[str, Any]] = []
    for model_name, chunks in pit_by_model.items():
        pit = np.concatenate(chunks)
        reliability_table(pit).to_csv(
            output_dir / f"reliability_{_safe_name(model_name)}.csv",
            index=False,
        )
        calibration_rows.append({"model": model_name, **calibration_summary(pit)})
    calibration = pd.DataFrame(calibration_rows)
    calibration.to_csv(output_dir / "calibration_summary.csv", index=False)

    tests = _statistical_tests(metrics)
    tests.to_csv(output_dir / "statistical_tests.csv", index=False)

    summary_frame = pd.DataFrame(summary).T.sort_index()
    summary_frame.to_csv(output_dir / "metrics_summary.csv")
    summary_path = output_dir / "metrics_summary.json"
    write_json(
        summary_path,
        {
            "summary": summary,
            "calibration": calibration.set_index("model").to_dict(orient="index"),
            "fpca": fpca_by_model,
        },
    )
    LOGGER.info("Experiment artifacts written to %s", output_dir)
    return ExperimentResult(
        output_directory=output_dir,
        summary=summary,
        metrics_path=metrics_path,
        summary_path=summary_path,
    )
