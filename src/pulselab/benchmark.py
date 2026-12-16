"""Phase 1 benchmark harness: dataset -> degradations -> methods -> metrics & plots."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pulselab.config import get_git_commit_hash, load_config
from pulselab.datasets import DatasetSample, load_dataset
from pulselab.degradations import apply_degradation
from pulselab.methods import OpenRPPGWrapper, chrom_rppg, pos_rppg
from pulselab.metrics import compute_gt_window_hr, compute_metrics, sliding_window_hr
from pulselab.roi import FaceMeshROIExtractor


def _estimate_method_bvp(
    method: str,
    frames_rgb: np.ndarray,
    fps: float,
    roi_extractor: FaceMeshROIExtractor,
    neural_wrapper: OpenRPPGWrapper,
) -> tuple[np.ndarray, float]:
    """Run a classical or neural rPPG method and return (bvp, effective_fps)."""
    key = method.lower().strip()
    if key == "pos":
        roi = roi_extractor.extract(frames_rgb)
        return pos_rppg(roi.rgb_trace, fps=fps), fps
    if key == "chrom":
        roi = roi_extractor.extract(frames_rgb)
        return chrom_rppg(roi.rgb_trace, fps=fps), fps

    bvp, ts = neural_wrapper.extract_bvp(method, frames_rgb, fps=fps)
    if bvp.size == 0:
        return np.array([], dtype=np.float64), fps
    model_fps = float(neural_wrapper.get_model(method).fps)
    if ts.size > 1 and (ts[-1] - ts[0]) > 0:
        eff_fps = float((ts.size - 1) / (ts[-1] - ts[0]))
    else:
        eff_fps = model_fps
    return bvp, eff_fps


def _plot_degradation_curves(summary_df: pd.DataFrame, results_dir: Path) -> list[Path]:
    """Generate MAE vs degradation level plots per degradation type."""
    plot_paths: list[Path] = []
    for deg_kind, group in summary_df.groupby("degradation"):
        if deg_kind == "clean":
            continue
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
        for method, mgroup in group.groupby("method"):
            ordered = mgroup.sort_values("level")
            ax.plot(ordered["level"], ordered["mae"], marker="o", label=method)
        ax.set_title(f"HR Error (MAE) vs {deg_kind}")
        ax.set_xlabel(f"{deg_kind} level")
        ax.set_ylabel("MAE (BPM)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        out_path = results_dir / f"error_vs_{deg_kind}.png"
        fig.savefig(out_path)
        plt.close(fig)
        plot_paths.append(out_path)
    return plot_paths


def run_benchmark(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute full robustness benchmark and save CSV/JSON/PNG outputs."""
    seed = int(config.get("seed", 42))
    ds_cfg = config["dataset"]
    bm_cfg = config["benchmark"]
    paths_cfg = config["paths"]

    results_dir = Path(paths_cfg["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    samples: list[DatasetSample] = load_dataset(
        name=ds_cfg["name"],
        data_dir=paths_cfg["data_dir"],
        max_subjects=ds_cfg.get("max_subjects"),
    )

    window_sec = float(bm_cfg.get("window_sec", 30.0))
    stride_sec = float(bm_cfg.get("stride_sec", 1.0))
    min_bpm = float(bm_cfg.get("min_bpm", 42.0))
    max_bpm = float(bm_cfg.get("max_bpm", 210.0))
    methods: list[str] = list(bm_cfg["methods"])
    degradations: dict[str, list[Any]] = dict(bm_cfg["degradations"])

    neural_wrapper = OpenRPPGWrapper()
    window_rows: list[dict[str, Any]] = []

    with FaceMeshROIExtractor(paths_cfg["face_landmarker_model"]) as roi_extractor:
        for sample in samples:
            frames_rgb, orig_fps = sample.load_frames_rgb()
            for deg_kind, levels in degradations.items():
                for level in levels:
                    deg_frames, eff_fps = apply_degradation(
                        frames_rgb,
                        fps=orig_fps,
                        kind=deg_kind,
                        level=level,
                        seed=seed,
                    )
                    for method in methods:
                        bvp, bvp_fps = _estimate_method_bvp(
                            method=method,
                            frames_rgb=deg_frames,
                            fps=eff_fps,
                            roi_extractor=roi_extractor,
                            neural_wrapper=neural_wrapper,
                        )
                        centers, pred_hr = sliding_window_hr(
                            bvp,
                            fps=bvp_fps,
                            window_sec=window_sec,
                            stride_sec=stride_sec,
                            min_bpm=min_bpm,
                            max_bpm=max_bpm,
                        )
                        if centers.size == 0:
                            continue
                        gt_hr = compute_gt_window_hr(
                            gt_bvp=sample.gt_bvp,
                            gt_hr=sample.gt_hr,
                            gt_timestamps=sample.gt_timestamps,
                            window_centers_sec=centers,
                            window_sec=window_sec,
                            min_bpm=min_bpm,
                            max_bpm=max_bpm,
                        )
                        for c, p_hr, g_hr in zip(centers, pred_hr, gt_hr, strict=True):
                            window_rows.append(
                                {
                                    "subject_id": sample.subject_id,
                                    "degradation": deg_kind,
                                    "level": float(level),
                                    "method": method,
                                    "window_center_sec": float(c),
                                    "pred_hr": float(p_hr),
                                    "gt_hr": float(g_hr),
                                    "abs_error": float(abs(p_hr - g_hr))
                                    if np.isfinite(p_hr) and np.isfinite(g_hr)
                                    else float("nan"),
                                }
                            )

    windows_df = pd.DataFrame(window_rows)
    windows_path = results_dir / "benchmark_windows.csv"
    windows_df.to_csv(windows_path, index=False)

    summary_rows: list[dict[str, Any]] = []
    if not windows_df.empty:
        for (deg_kind, level, method), grp in windows_df.groupby(
            ["degradation", "level", "method"]
        ):
            m = compute_metrics(grp["pred_hr"].to_numpy(), grp["gt_hr"].to_numpy())
            summary_rows.append(
                {
                    "degradation": deg_kind,
                    "level": float(level),
                    "method": method,
                    **m,
                }
            )
    summary_df = pd.DataFrame(summary_rows)
    summary_path = results_dir / "benchmark_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    plot_paths = _plot_degradation_curves(summary_df, results_dir) if not summary_df.empty else []

    metadata = {
        "git_commit": get_git_commit_hash(),
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "seed": seed,
        "dataset": ds_cfg["name"],
        "n_subjects": len(samples),
        "methods": methods,
        "degradations": degradations,
        "outputs": {
            "windows_csv": str(windows_path),
            "summary_csv": str(summary_path),
            "plots": [str(p) for p in plot_paths],
        },
    }
    meta_path = results_dir / "benchmark_metadata.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return windows_df, summary_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PulseLab robustness benchmark.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    args = parser.parse_args()
    cfg = load_config(args.config)
    _, summary_df = run_benchmark(cfg)
    if summary_df.empty:
        print("Benchmark completed with 0 valid windows.")
    else:
        print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
