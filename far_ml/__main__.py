from __future__ import annotations

import argparse

import numpy as np

from .model import evaluate_forecasts, temporal_dependence


def _synthetic_temperature_curves(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    times = np.arange(180)
    intraday = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    level = np.zeros(len(times))
    for index in range(1, len(times)):
        level[index] = 0.85 * level[index - 1] + 0.2 * np.sin(index / 12)
    amplitudes = 7 + 0.7 * np.sin(times / 20) + 0.15 * level
    daily = (
        15
        + level[:, None]
        + amplitudes[:, None] * np.sin(intraday[None, :] - 1.1)
        + 0.8 * np.sin(2 * intraday[None, :] + times[:, None] / 18)
    )
    return daily + rng.normal(0, 0.7, daily.shape)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare functional autoregressive temperature-curve forecasts."
    )
    parser.add_argument(
        "csv",
        nargs="?",
        help="headerless CSV with one time-ordered temperature curve per row",
    )
    parser.add_argument("--lag", type=int, default=2, help="number of lagged curves")
    parser.add_argument("--test-size", type=int, default=30, help="held-out curve count")
    parser.add_argument("--level", type=float, default=0.9, help="pointwise interval level")
    args = parser.parse_args()

    if args.lag < 1:
        parser.error("--lag must be positive")
    if args.test_size < 1:
        parser.error("--test-size must be positive")
    if not 0 < args.level < 1:
        parser.error("--level must be between 0 and 1")
    curves = (
        np.loadtxt(args.csv, delimiter=",", ndmin=2)
        if args.csv
        else _synthetic_temperature_curves()
    )
    if len(curves) - args.test_size < args.lag + 5:
        parser.error("data must include at least lag + 5 training observations and one test curve")

    split = len(curves) - args.test_size
    print("Temporal dependence:", temporal_dependence(curves[:split]))
    results = evaluate_forecasts(curves[:split], curves[split:], args.lag, args.level)
    for name, metrics in results.items():
        print(f"{name}: " + ", ".join(f"{key}={value:.4f}" for key, value in metrics.items()))


if __name__ == "__main__":
    main()
