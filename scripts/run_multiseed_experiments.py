"""Resumable 3-seed (42, 123, 2026) + controlled-LR ablation experiment runner and statistical aggregator."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
import json
import math
import platform
import sys
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medvision_guard.paths import METRICS_DIR, configure_local_caches
from medvision_guard.train import train_and_evaluate

SEEDS: tuple[int, ...] = (42, 123, 2026)
MULTISEED_DIR = METRICS_DIR / "multiseed"
SUMMARY_PATH = METRICS_DIR / "multiseed_summary.json"

EXPERIMENT_CONFIGS: tuple[dict[str, Any], ...] = (
    # Canonical 7 configs matching scripts/run_experiments.py (seed=42 loaded from METRICS_DIR untouched)
    {
        "config_id": "dermamnist_resnet50_ce",
        "canonical": True,
        "dataset": "dermamnist",
        "arch": "resnet50",
        "loss_name": "ce",
        "epochs": 12,
        "batch_size": 64,
        "lr": 3e-4,
    },
    {
        "config_id": "dermamnist_resnet50_weighted_ce",
        "canonical": True,
        "dataset": "dermamnist",
        "arch": "resnet50",
        "loss_name": "weighted_ce",
        "epochs": 12,
        "batch_size": 64,
        "lr": 3e-4,
    },
    {
        "config_id": "dermamnist_resnet50_focal",
        "canonical": True,
        "dataset": "dermamnist",
        "arch": "resnet50",
        "loss_name": "focal",
        "epochs": 12,
        "batch_size": 64,
        "lr": 3e-4,
    },
    {
        "config_id": "dermamnist_densenet121_weighted_ce",
        "canonical": True,
        "dataset": "dermamnist",
        "arch": "densenet121",
        "loss_name": "weighted_ce",
        "epochs": 12,
        "batch_size": 64,
        "lr": 3e-4,
    },
    {
        "config_id": "dermamnist_convnext_tiny_weighted_ce",
        "canonical": True,
        "dataset": "dermamnist",
        "arch": "convnext_tiny",
        "loss_name": "weighted_ce",
        "epochs": 12,
        "batch_size": 64,
        "lr": 1.5e-4,
    },
    {
        "config_id": "pneumoniamnist_resnet50_weighted_ce",
        "canonical": True,
        "dataset": "pneumoniamnist",
        "arch": "resnet50",
        "loss_name": "weighted_ce",
        "epochs": 10,
        "batch_size": 64,
        "lr": 3e-4,
    },
    {
        "config_id": "pneumoniamnist_convnext_tiny_weighted_ce",
        "canonical": True,
        "dataset": "pneumoniamnist",
        "arch": "convnext_tiny",
        "loss_name": "weighted_ce",
        "epochs": 10,
        "batch_size": 64,
        "lr": 1.5e-4,
    },
    # Controlled-LR baseline: ResNet50 / Weighted-CE at lr=1.5e-4 to match ConvNeXt-Tiny
    {
        "config_id": "dermamnist_resnet50_weighted_ce_lr15e4",
        "canonical": False,
        "dataset": "dermamnist",
        "arch": "resnet50",
        "loss_name": "weighted_ce",
        "epochs": 12,
        "batch_size": 64,
        "lr": 1.5e-4,
    },
)

PAIRED_SPECIFICATIONS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    (
        "dermamnist_wce_vs_ce_resnet50",
        "dermamnist_resnet50_weighted_ce",
        "dermamnist_resnet50_ce",
        ("macro_f1", "balanced_accuracy", "accuracy"),
    ),
    (
        "dermamnist_convnext_vs_resnet50_same_lr_15e4",
        "dermamnist_convnext_tiny_weighted_ce",
        "dermamnist_resnet50_weighted_ce_lr15e4",
        ("macro_f1", "balanced_accuracy", "accuracy", "aurc"),
    ),
    (
        "dermamnist_convnext_vs_resnet50_default_lr",
        "dermamnist_convnext_tiny_weighted_ce",
        "dermamnist_resnet50_weighted_ce",
        ("macro_f1", "accuracy", "aurc"),
    ),
    (
        "dermamnist_convnext_vs_densenet121",
        "dermamnist_convnext_tiny_weighted_ce",
        "dermamnist_densenet121_weighted_ce",
        ("macro_f1", "accuracy"),
    ),
    (
        "dermamnist_resnet50_wce_lr15e4_vs_lr3e4",
        "dermamnist_resnet50_weighted_ce_lr15e4",
        "dermamnist_resnet50_weighted_ce",
        ("macro_f1", "accuracy"),
    ),
    (
        "pneumoniamnist_convnext_vs_resnet50",
        "pneumoniamnist_convnext_tiny_weighted_ce",
        "pneumoniamnist_resnet50_weighted_ce",
        ("accuracy", "macro_f1", "aurc"),
    ),
)

_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001


@contextmanager
def _prevent_idle_sleep() -> Iterator[None]:
    """Politely ask Windows not to enter automatic idle sleep while training runs."""
    active = False
    if platform.system() == "Windows":
        try:
            res = ctypes.windll.kernel32.SetThreadExecutionState(_ES_CONTINUOUS | _ES_SYSTEM_REQUIRED)
            active = bool(res)
        except Exception:
            active = False
    try:
        yield
    finally:
        if active:
            try:
                ctypes.windll.kernel32.SetThreadExecutionState(_ES_CONTINUOUS)
            except Exception:
                pass


def _resolve_run_path(cfg: dict[str, Any], seed: int) -> tuple[str, Path, bool]:
    """Return (run_name, metrics_path, is_frozen_canonical_s42)."""
    config_id = str(cfg["config_id"])
    run_name = f"{config_id}_s{seed}"
    if bool(cfg["canonical"]) and seed == 42:
        return run_name, METRICS_DIR / f"{run_name}.json", True
    return run_name, MULTISEED_DIR / f"{run_name}.json", False


def _load_valid_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "test_metrics_calibrated" in data and "selective_prediction" in data:
            return data
    except (OSError, ValueError, TypeError):
        return None
    return None


def _extract_run_metrics(data: dict[str, Any]) -> dict[str, float]:
    cal = data["test_metrics_calibrated"]
    cb = data["test_calibration_before"]
    ct = data["test_calibration_temp_only"]
    ca = data["test_calibration_after"]
    sp = data["selective_prediction"]
    spt = data["selective_prediction_temp_only"]
    vt = sp["val_threshold_on_test"]

    metrics: dict[str, float] = {
        "temperature": float(data["temperature"]),
        "accuracy": float(cal["accuracy"]),
        "balanced_accuracy": float(cal["balanced_accuracy"]),
        "macro_f1": float(cal["macro_f1"]),
        "roc_auc": float(cal["roc_auc"]),
        "ece_before": float(cb["ece"]),
        "ece_temp_only": float(ct["ece"]),
        "ece_after": float(ca["ece"]),
        "brier_before": float(cb["brier"]),
        "brier_after": float(ca["brier"]),
        "nll_before": float(cb["nll"]),
        "nll_after": float(ca["nll"]),
        "aurc_temp_only": float(spt["aurc"]),
        "aurc": float(sp["aurc"]),
        "accuracy_at_15pct_rejection": float(sp["accuracy_at_15pct_rejection"]),
        "error_capture_at_15pct_rejection": float(sp["error_capture_at_15pct_rejection"]),
        "val_threshold_15pct": float(sp["recommended_threshold_15pct"]),
        "val_on_test_rejection_rate": float(vt["rejection_rate"]),
        "val_on_test_accepted_accuracy": float(vt["accepted_accuracy"]),
        "val_on_test_error_capture_rate": float(vt["error_capture_rate"]),
        "train_time_seconds": float(data["train_time_seconds"]),
    }

    if str(data.get("dataset", "")).lower() == "pneumoniamnist":
        per_class = data.get("per_class_report") or {}
        if "Pneumonia" in per_class and "Normal" in per_class:
            metrics["pneumonia_recall"] = float(per_class["Pneumonia"]["recall"])
            metrics["normal_specificity"] = float(per_class["Normal"]["recall"])
    return metrics


def _summarize_values(values: list[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return {
        "mean": float(np.mean(arr)),
        "std": std,
        "values": [float(v) for v in arr],
    }


def build_multiseed_summary(
    seeds: tuple[int, ...] = SEEDS,
    summary_path: Path | None = None,
) -> dict[str, Any]:
    """Aggregate available per-seed JSONs into mean/std stats and paired t-tests."""
    configs_out: dict[str, Any] = {}
    per_seed_cache: dict[str, dict[int, dict[str, float]]] = {}

    for cfg in EXPERIMENT_CONFIGS:
        config_id = str(cfg["config_id"])
        seed_metrics: dict[int, dict[str, float]] = {}
        for seed in seeds:
            _, path, _ = _resolve_run_path(cfg, seed)
            loaded = _load_valid_json(path)
            if loaded is not None:
                seed_metrics[seed] = _extract_run_metrics(loaded)

        per_seed_cache[config_id] = seed_metrics
        available_seeds = [s for s in seeds if s in seed_metrics]
        if not available_seeds:
            continue

        metric_keys = list(seed_metrics[available_seeds[0]].keys())
        metrics_summary: dict[str, Any] = {}
        for key in metric_keys:
            vals = [seed_metrics[s][key] for s in available_seeds if key in seed_metrics[s]]
            if len(vals) == len(available_seeds):
                metrics_summary[key] = _summarize_values(vals)

        configs_out[config_id] = {
            "config_id": config_id,
            "canonical": bool(cfg["canonical"]),
            "dataset": cfg["dataset"],
            "arch": cfg["arch"],
            "loss": cfg["loss_name"],
            "epochs": int(cfg["epochs"]),
            "lr": float(cfg["lr"]),
            "seeds_completed": available_seeds,
            "n_seeds": len(available_seeds),
            "metrics": metrics_summary,
        }

    paired_out: dict[str, Any] = {}
    for pair_id, cfg_a, cfg_b, metric_names in PAIRED_SPECIFICATIONS:
        map_a = per_seed_cache.get(cfg_a, {})
        map_b = per_seed_cache.get(cfg_b, {})
        matched_seeds = [s for s in seeds if s in map_a and s in map_b]
        if len(matched_seeds) < 2:
            continue

        comparisons: dict[str, Any] = {}
        for metric_name in metric_names:
            vals_a = np.asarray([map_a[s][metric_name] for s in matched_seeds], dtype=np.float64)
            vals_b = np.asarray([map_b[s][metric_name] for s in matched_seeds], dtype=np.float64)
            diffs = vals_a - vals_b
            mean_diff = float(np.mean(diffs))
            std_diff = float(np.std(diffs, ddof=1))
            if std_diff < 1e-12:
                t_stat = 0.0 if abs(mean_diff) < 1e-12 else None
                p_value = 1.0 if abs(mean_diff) < 1e-12 else 0.0
            else:
                res = stats.ttest_rel(vals_a, vals_b)
                t_stat = float(res.statistic)
                p_value = float(res.pvalue)
            comparisons[metric_name] = {
                "n_seeds": len(matched_seeds),
                "mean_a": float(np.mean(vals_a)),
                "mean_b": float(np.mean(vals_b)),
                "mean_diff": mean_diff,
                "std_diff": std_diff,
                "per_seed_diffs": [float(d) for d in diffs],
                "t_stat": t_stat,
                "p_value": p_value,
            }

        paired_out[pair_id] = {
            "pair_id": pair_id,
            "config_a": cfg_a,
            "config_b": cfg_b,
            "matched_seeds": matched_seeds,
            "n_seeds": len(matched_seeds),
            "metrics": comparisons,
        }

    summary = {
        "seeds": list(seeds),
        "n_seeds": len(seeds),
        "configs": configs_out,
        "paired_comparisons": paired_out,
    }
    target_summary_path = summary_path if summary_path is not None else (METRICS_DIR / "multiseed_summary.json")
    target_summary_path.parent.mkdir(parents=True, exist_ok=True)
    target_summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3-seed + controlled-LR MedVision-Guard experiments.")
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Aggregate existing per-seed JSONs into multiseed_summary.json without training.",
    )
    args = parser.parse_args()

    configure_local_caches()
    MULTISEED_DIR.mkdir(parents=True, exist_ok=True)

    if args.summary_only:
        summary = build_multiseed_summary()
        print(f"Summary built for {len(summary['configs'])} configs -> {SUMMARY_PATH}")
        return

    with _prevent_idle_sleep():
        for cfg in EXPERIMENT_CONFIGS:
            config_id = str(cfg["config_id"])
            for seed in SEEDS:
                run_name, target_path, is_frozen_s42 = _resolve_run_path(cfg, seed)
                existing = _load_valid_json(target_path)
                if existing is not None:
                    origin = "frozen canonical s42" if is_frozen_s42 else "cached multiseed"
                    print(f"[SKIP] {run_name} ({origin}: {target_path.name})", flush=True)
                    continue

                if is_frozen_s42:
                    raise FileNotFoundError(
                        f"Expected frozen seed=42 baseline at {target_path}, refusing to overwrite."
                    )

                print(
                    f"\n[RUN ] {run_name} | dataset={cfg['dataset']} arch={cfg['arch']} "
                    f"loss={cfg['loss_name']} lr={cfg['lr']} epochs={cfg['epochs']} seed={seed}",
                    flush=True,
                )
                train_and_evaluate(
                    dataset=str(cfg["dataset"]),
                    arch=str(cfg["arch"]),
                    loss_name=str(cfg["loss_name"]),
                    epochs=int(cfg["epochs"]),
                    batch_size=int(cfg["batch_size"]),
                    lr=float(cfg["lr"]),
                    seed=seed,
                    run_name=run_name,
                    metrics_dir=MULTISEED_DIR,
                    save_checkpoint=False,
                )
                build_multiseed_summary()

    summary = build_multiseed_summary()
    print(f"\nAll multiseed experiments finished! Summary saved to {SUMMARY_PATH}", flush=True)


if __name__ == "__main__":
    main()
