"""Batch runner for MedVision-Guard comparative and ablation experiments."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medvision_guard.paths import METRICS_DIR, configure_local_caches
from medvision_guard.train import train_and_evaluate


def main() -> None:
    configure_local_caches()
    experiments = [
        # Suite 1: DermaMNIST (7-class long-tailed dermoscopy) - Loss ablations + Backbone comparison
        {"dataset": "dermamnist", "arch": "resnet50", "loss_name": "ce", "epochs": 12, "batch_size": 64, "lr": 3e-4},
        {"dataset": "dermamnist", "arch": "resnet50", "loss_name": "weighted_ce", "epochs": 12, "batch_size": 64, "lr": 3e-4},
        {"dataset": "dermamnist", "arch": "resnet50", "loss_name": "focal", "epochs": 12, "batch_size": 64, "lr": 3e-4},
        {"dataset": "dermamnist", "arch": "densenet121", "loss_name": "weighted_ce", "epochs": 12, "batch_size": 64, "lr": 3e-4},
        {"dataset": "dermamnist", "arch": "convnext_tiny", "loss_name": "weighted_ce", "epochs": 12, "batch_size": 64, "lr": 1.5e-4},
        # Suite 2: PneumoniaMNIST (2-class pediatric chest X-ray) - Cross-modality generalization
        {"dataset": "pneumoniamnist", "arch": "resnet50", "loss_name": "weighted_ce", "epochs": 10, "batch_size": 64, "lr": 3e-4},
        {"dataset": "pneumoniamnist", "arch": "convnext_tiny", "loss_name": "weighted_ce", "epochs": 10, "batch_size": 64, "lr": 1.5e-4},
    ]

    summary: list[dict[str, object]] = []
    for cfg in experiments:
        res = train_and_evaluate(**cfg)
        summary.append(
            {
                "run_name": res["run_name"],
                "dataset": res["dataset"],
                "arch": res["arch"],
                "loss": res["loss"],
                "accuracy": res["test_metrics_calibrated"]["accuracy"],
                "balanced_accuracy": res["test_metrics_calibrated"]["balanced_accuracy"],
                "macro_f1": res["test_metrics_calibrated"]["macro_f1"],
                "roc_auc": res["test_metrics_calibrated"]["roc_auc"],
                "ece_before": res["test_calibration_before"]["ece"],
                "ece_after": res["test_calibration_after"]["ece"],
                "aurc": res["selective_prediction"]["aurc"],
                "acc_at_15pct_rej": res["selective_prediction"]["accuracy_at_15pct_rejection"],
                "train_time_seconds": res["train_time_seconds"],
            }
        )

    summary_path = METRICS_DIR / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nAll {len(summary)} experiments finished. Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
