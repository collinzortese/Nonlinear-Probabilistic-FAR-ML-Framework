"""Typed configuration loading for reproducible experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when an experiment configuration is incomplete or invalid."""


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{name} must be a mapping")
    return value


def _required(mapping: dict[str, Any], key: str, parent: str) -> Any:
    if key not in mapping:
        raise ConfigError(f"missing required key: {parent}.{key}")
    return mapping[key]


@dataclass(frozen=True, slots=True)
class DataConfig:
    source: Path
    timestamp_col: str
    value_col: str
    frequency: str
    curve_period: str
    domain: tuple[float, float]
    missing_policy: str = "interpolate_short"
    min_completeness: float = 0.8
    max_gap: int = 3
    drop_incomplete: bool = False

    @classmethod
    def from_mapping(cls, raw: dict[str, Any], project_root: Path) -> DataConfig:
        domain = _required(raw, "domain", "data")
        if not isinstance(domain, (list, tuple)) or len(domain) != 2:
            raise ConfigError("data.domain must contain exactly two values")
        source = Path(str(_required(raw, "source", "data")))
        if not source.is_absolute():
            source = project_root / source
        config = cls(
            source=source,
            timestamp_col=str(_required(raw, "timestamp_col", "data")),
            value_col=str(_required(raw, "value_col", "data")),
            frequency=str(_required(raw, "frequency", "data")),
            curve_period=str(_required(raw, "curve_period", "data")),
            domain=(float(domain[0]), float(domain[1])),
            missing_policy=str(raw.get("missing_policy", "interpolate_short")),
            min_completeness=float(raw.get("min_completeness", 0.8)),
            max_gap=int(raw.get("max_gap", 3)),
            drop_incomplete=bool(raw.get("drop_incomplete", False)),
        )
        if config.domain[1] <= config.domain[0]:
            raise ConfigError("data.domain must be increasing")
        if not 0 <= config.min_completeness <= 1:
            raise ConfigError("data.min_completeness must be between 0 and 1")
        if config.max_gap < 0:
            raise ConfigError("data.max_gap must be non-negative")
        return config


@dataclass(frozen=True, slots=True)
class SmoothingConfig:
    method: str = "bspline"
    n_basis: int = 12
    smoothing_parameter: float = 1e-2
    degree: int = 3

    @classmethod
    def from_mapping(cls, raw: dict[str, Any] | None) -> SmoothingConfig:
        raw = raw or {}
        config = cls(
            method=str(raw.get("method", "bspline")),
            n_basis=int(raw.get("n_basis", 12)),
            smoothing_parameter=float(raw.get("smoothing_parameter", 1e-2)),
            degree=int(raw.get("degree", 3)),
        )
        if config.method not in {"bspline", "fourier", "none"}:
            raise ConfigError("smoothing.method must be 'bspline', 'fourier' or 'none'")
        if config.n_basis < config.degree + 1:
            raise ConfigError("smoothing.n_basis must exceed smoothing.degree")
        if config.smoothing_parameter < 0:
            raise ConfigError("smoothing.smoothing_parameter must be non-negative")
        return config


@dataclass(frozen=True, slots=True)
class FPCAConfig:
    n_components: int | None = 5
    fve: float = 0.95

    @classmethod
    def from_mapping(cls, raw: dict[str, Any] | None) -> FPCAConfig:
        raw = raw or {}
        n_components_raw = raw.get("n_components", 5)
        config = cls(
            n_components=None if n_components_raw is None else int(n_components_raw),
            fve=float(raw.get("fve", 0.95)),
        )
        if config.n_components is not None and config.n_components < 1:
            raise ConfigError("fpca.n_components must be positive or null")
        if not 0 < config.fve <= 1:
            raise ConfigError("fpca.fve must be in (0, 1]")
        return config


@dataclass(frozen=True, slots=True)
class SplitConfig:
    initial_train: int
    validation_size: int = 0
    horizon: int = 1
    step: int = 1
    mode: str = "expanding"
    window_size: int | None = None
    refit_every: int = 1

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> SplitConfig:
        config = cls(
            initial_train=int(_required(raw, "initial_train", "splits")),
            validation_size=int(raw.get("validation_size", 0)),
            horizon=int(raw.get("horizon", 1)),
            step=int(raw.get("step", 1)),
            mode=str(raw.get("mode", "expanding")),
            window_size=None if raw.get("window_size") is None else int(raw["window_size"]),
            refit_every=int(raw.get("refit_every", 1)),
        )
        if config.initial_train < 2:
            raise ConfigError("splits.initial_train must be at least 2")
        if config.validation_size < 0:
            raise ConfigError("splits.validation_size must be non-negative")
        if config.horizon < 1 or config.step < 1 or config.refit_every < 1:
            raise ConfigError("horizon, step and refit_every must be positive")
        if config.mode not in {"expanding", "rolling"}:
            raise ConfigError("splits.mode must be 'expanding' or 'rolling'")
        if config.mode == "rolling" and (config.window_size is None or config.window_size < 2):
            raise ConfigError("rolling mode requires splits.window_size >= 2")
        return config


@dataclass(frozen=True, slots=True)
class EvaluationConfig:
    n_samples: int = 200
    quantiles: tuple[float, ...] = (0.025, 0.1, 0.5, 0.9, 0.975)

    @classmethod
    def from_mapping(cls, raw: dict[str, Any] | None) -> EvaluationConfig:
        raw = raw or {}
        quantiles = tuple(
            float(value) for value in raw.get("quantiles", (0.025, 0.1, 0.5, 0.9, 0.975))
        )
        config = cls(
            n_samples=int(raw.get("n_samples", 200)),
            quantiles=quantiles,
        )
        if config.n_samples < 2:
            raise ConfigError("evaluation.n_samples must be at least 2")
        if tuple(sorted(config.quantiles)) != config.quantiles:
            raise ConfigError("evaluation.quantiles must be sorted")
        if any(not 0 < quantile < 1 for quantile in config.quantiles):
            raise ConfigError("evaluation.quantiles must lie strictly between 0 and 1")
        return config


@dataclass(frozen=True, slots=True)
class ModelConfig:
    name: str
    type: str
    params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> ModelConfig:
        config = cls(
            name=str(_required(raw, "name", "models[]")),
            type=str(_required(raw, "type", "models[]")),
            params=dict(raw.get("params", {})),
        )
        if not config.name or not config.type:
            raise ConfigError("each model requires non-empty name and type")
        return config


@dataclass(frozen=True, slots=True)
class OutputConfig:
    directory: Path

    @classmethod
    def from_mapping(cls, raw: dict[str, Any], project_root: Path) -> OutputConfig:
        directory = Path(str(raw.get("directory", "results/runs/experiment")))
        if not directory.is_absolute():
            directory = project_root / directory
        return cls(directory=directory)


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    seed: int
    data: DataConfig
    smoothing: SmoothingConfig
    fpca: FPCAConfig
    splits: SplitConfig
    evaluation: EvaluationConfig
    models: tuple[ModelConfig, ...]
    output: OutputConfig
    source_path: Path

    @classmethod
    def from_mapping(
        cls,
        raw: dict[str, Any],
        *,
        project_root: Path,
        source_path: Path,
    ) -> ExperimentConfig:
        models_raw = _required(raw, "models", "experiment")
        if not isinstance(models_raw, list) or not models_raw:
            raise ConfigError("models must be a non-empty list")
        config = cls(
            seed=int(raw.get("seed", 42)),
            data=DataConfig.from_mapping(
                _mapping(_required(raw, "data", "experiment"), "data"), project_root
            ),
            smoothing=SmoothingConfig.from_mapping(raw.get("smoothing")),
            fpca=FPCAConfig.from_mapping(raw.get("fpca")),
            splits=SplitConfig.from_mapping(
                _mapping(_required(raw, "splits", "experiment"), "splits")
            ),
            evaluation=EvaluationConfig.from_mapping(raw.get("evaluation")),
            models=tuple(ModelConfig.from_mapping(item) for item in models_raw),
            output=OutputConfig.from_mapping(dict(raw.get("output", {})), project_root),
            source_path=source_path,
        )
        names = [model.name for model in config.models]
        if len(set(names)) != len(names):
            raise ConfigError("model names must be unique")
        return config

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["data"]["source"] = str(self.data.source)
        payload["output"]["directory"] = str(self.output.directory)
        payload["source_path"] = str(self.source_path)
        return payload


def load_experiment_config(
    path: str | Path, *, project_root: str | Path | None = None
) -> ExperimentConfig:
    """Load and validate a YAML experiment configuration."""

    source_path = Path(path).expanduser().resolve()
    if not source_path.exists():
        raise ConfigError(f"configuration file not found: {source_path}")
    root = Path(project_root or Path.cwd()).expanduser().resolve()
    with source_path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict):
        raise ConfigError("the configuration root must be a mapping")
    return ExperimentConfig.from_mapping(raw, project_root=root, source_path=source_path)
