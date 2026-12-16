"""CLI to evaluate Phase 2 SQI on benchmark window outputs."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from pulselab.config import get_git_commit_hash, load_config
from pulselab.sqi.model import (
    evaluate_sqi_subject_split,
    evaluation_to_dict,
    plot_coverage_vs_mae,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PulseLab SQI on benchmark windows.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--windows-csv",
        default=None,
        help="Optional override path to benchmark_windows.csv.",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    seed = int(cfg.get("seed", 42))
    results_dir = Path(cfg["paths"]["results_dir"])
    windows_csv = (
        Path(args.windows_csv) if args.windows_csv else results_dir / "benchmark_windows.csv"
    )

    if not windows_csv.exists():
        raise FileNotFoundError(
            f"Benchmark windows file not found at '{windows_csv}'.\n"
            "Run Phase 1 benchmark first (`.\\tasks.ps1 benchmark` or `make benchmark`) "
            "with a real dataset in `data/`."
        )

    df = pd.read_csv(windows_csv)
    res = evaluate_sqi_subject_split(df, seed=seed)

    results_dir.mkdir(parents=True, exist_ok=True)
    curve_path = results_dir / "sqi_coverage_curve.csv"
    res.coverage_curve.to_csv(curve_path, index=False)

    plot_path = plot_coverage_vs_mae(res.coverage_curve, results_dir / "sqi_coverage_vs_mae.png")

    payload = {
        "git_commit": get_git_commit_hash(),
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "seed": seed,
        "source_csv": str(windows_csv),
        "metrics": evaluation_to_dict(res),
        "outputs": {
            "coverage_curve_csv": str(curve_path),
            "coverage_plot_png": str(plot_path),
        },
    }
    eval_path = results_dir / "sqi_eval.json"
    with eval_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(json.dumps(payload["metrics"], indent=2))


if __name__ == "__main__":
    main()
