"""Re-evaluate existing checkpoints on 1% ARC grid, validation-calibrated thresholds, and Temp-Only vs Temp+MC ablations."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medvision_guard.configs import get_dataset_spec
from medvision_guard.data import build_dataloaders
from medvision_guard.hardware import select_torch_device
from medvision_guard.models import build_model
from medvision_guard.paths import CHECKPOINTS_DIR, METRICS_DIR, configure_local_caches
from medvision_guard.train import set_seed
from medvision_guard.uncertainty import (
    collect_logits,
    collect_mc_probabilities,
    compute_calibration_metrics,
    compute_classification_metrics,
    compute_selective_metrics,
    compute_threshold_operating_point,
    compute_uncertainty_scores,
    softmax_numpy,
)

CANONICAL_RUNS = [
    "dermamnist_resnet50_ce_s42",
    "dermamnist_resnet50_weighted_ce_s42",
    "dermamnist_resnet50_focal_s42",
    "dermamnist_densenet121_weighted_ce_s42",
    "dermamnist_convnext_tiny_weighted_ce_s42",
    "pneumoniamnist_resnet50_weighted_ce_s42",
    "pneumoniamnist_convnext_tiny_weighted_ce_s42",
]


def main() -> None:
    configure_local_caches()
    device = select_torch_device()
    loaders_cache: dict[str, tuple[object, object]] = {}
    summary: list[dict[str, object]] = []

    processed_count = 0
    for run_name in CANONICAL_RUNS:
        metrics_path = METRICS_DIR / f"{run_name}.json"
        ckpt_path = CHECKPOINTS_DIR / f"{run_name}.pt"
        if not metrics_path.exists() or not ckpt_path.exists():
            print(f"[SKIP] Missing checkpoint or metrics JSON for {run_name}; preserving saved metrics.", flush=True)
            if metrics_path.exists():
                existing = json.loads(metrics_path.read_text(encoding="utf-8"))
                sel = existing.get("selective_prediction", {})
                cal = existing.get("test_metrics_calibrated", {})
                summary.append(
                    {
                        "run_name": run_name,
                        "dataset": existing["dataset"],
                        "arch": existing["arch"],
                        "loss": existing["loss"],
                        "accuracy": cal["accuracy"],
                        "balanced_accuracy": cal["balanced_accuracy"],
                        "macro_f1": cal["macro_f1"],
                        "roc_auc": cal["roc_auc"],
                        "ece_before": existing["test_calibration_before"]["ece"],
                        "ece_after": existing["test_calibration_after"]["ece"],
                        "aurc": sel["aurc"],
                        "acc_at_15pct_rej": sel["accuracy_at_15pct_rejection"],
                        "train_time_seconds": existing["train_time_seconds"],
                    }
                )
            continue
        processed_count += 1

        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        dataset_name = str(payload["dataset"])
        arch = str(payload["arch"])
        dropout_p = float(payload.get("dropout_p", 0.25))
        temperature = float(payload.get("temperature", data["temperature"]))
        mc_passes = int(data.get("mc_passes", 10))
        spec = get_dataset_spec(dataset_name)

        if dataset_name not in loaders_cache:
            _, val_loader, test_loader, _ = build_dataloaders(
                dataset_name,
                batch_size=int(data.get("batch_size", 64)),
                num_workers=0,
                image_size=224,
            )
            loaders_cache[dataset_name] = (val_loader, test_loader)
        val_loader, test_loader = loaders_cache[dataset_name]

        set_seed(int(data.get("seed", 42)))
        model = build_model(
            arch=arch,
            num_classes=spec.num_classes,
            pretrained=False,
            dropout_p=dropout_p,
        )
        model.load_state_dict(payload["state_dict"])
        model = model.to(device)
        model.eval()

        # 1. Calibrate 15% deployment threshold strictly on validation set
        val_logits, val_labels = collect_logits(model, val_loader, device)
        val_probs_temp = softmax_numpy(val_logits, temperature=temperature)
        val_mc_probs = collect_mc_probabilities(
            model,
            val_loader,
            device=device,
            temperature=temperature,
            n_passes=mc_passes,
        )
        val_unc = compute_uncertainty_scores(val_probs_temp, mc_probs=val_mc_probs)
        val_selective = compute_selective_metrics(
            probs=val_unc["mean_probs"],
            labels=val_labels,
            uncertainty=val_unc["combined_uncertainty"],
        )
        val_threshold_15pct = float(val_selective["recommended_threshold_15pct"])

        # 2. Evaluate test split: raw, temperature-only (no-MC ablation), and temperature + MC Dropout
        test_logits, test_labels = collect_logits(model, test_loader, device)
        test_probs_raw = softmax_numpy(test_logits, temperature=1.0)
        test_probs_temp = softmax_numpy(test_logits, temperature=temperature)
        mc_probs = collect_mc_probabilities(
            model,
            test_loader,
            device=device,
            temperature=temperature,
            n_passes=mc_passes,
        )
        unc_bundle = compute_uncertainty_scores(test_probs_temp, mc_probs=mc_probs)
        test_probs_cal = unc_bundle["mean_probs"]

        test_metrics_raw = compute_classification_metrics(test_probs_raw, test_labels)
        test_metrics_cal = compute_classification_metrics(test_probs_cal, test_labels)
        test_cal_before = compute_calibration_metrics(test_probs_raw, test_labels)
        test_cal_temp_only = compute_calibration_metrics(test_probs_temp, test_labels)
        test_cal_after = compute_calibration_metrics(test_probs_cal, test_labels)

        temp_only_unc = compute_uncertainty_scores(test_probs_temp, mc_probs=None)
        selective_temp_only = compute_selective_metrics(
            probs=test_probs_temp,
            labels=test_labels,
            uncertainty=temp_only_unc["combined_uncertainty"],
        )

        selective = compute_selective_metrics(
            probs=test_probs_cal,
            labels=test_labels,
            uncertainty=unc_bundle["combined_uncertainty"],
        )
        val_threshold_on_test = compute_threshold_operating_point(
            probs=test_probs_cal,
            labels=test_labels,
            uncertainty=unc_bundle["combined_uncertainty"],
            threshold=val_threshold_15pct,
        )
        selective["test_oracle_threshold_15pct"] = float(selective["recommended_threshold_15pct"])
        selective["recommended_threshold_15pct"] = val_threshold_15pct
        selective["val_threshold_on_test"] = val_threshold_on_test

        preds_cal = np.argmax(test_probs_cal, axis=1)
        cm = confusion_matrix(test_labels, preds_cal, labels=list(range(spec.num_classes))).tolist()
        per_class = classification_report(
            test_labels,
            preds_cal,
            labels=list(range(spec.num_classes)),
            target_names=list(spec.class_names_en),
            output_dict=True,
            zero_division=0,
        )

        data["test_metrics_raw"] = test_metrics_raw
        data["test_metrics_calibrated"] = test_metrics_cal
        data["test_calibration_before"] = test_cal_before
        data["test_calibration_temp_only"] = test_cal_temp_only
        data["test_calibration_after"] = test_cal_after
        data["selective_prediction"] = selective
        data["selective_prediction_temp_only"] = selective_temp_only
        data["confusion_matrix"] = cm
        data["per_class_report"] = per_class

        metrics_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

        pt_15 = min(selective["curve"], key=lambda x: abs(x["rejection_rate"] - 0.15))
        print(
            f"[{run_name}] "
            f"Acc={test_metrics_cal['accuracy']*100:.2f}% Bal={test_metrics_cal['balanced_accuracy']*100:.2f}% "
            f"F1={test_metrics_cal['macro_f1']*100:.2f}% AUC={test_metrics_cal['roc_auc']:.4f} | "
            f"ECE {test_cal_before['ece']:.4f}->{test_cal_temp_only['ece']:.4f}(T-only)->{test_cal_after['ece']:.4f}(T+MC) | "
            f"AURC {selective_temp_only['aurc']:.4f}(T-only) vs {selective['aurc']:.4f}(T+MC) | "
            f"@15%(rej={pt_15['rejection_rate']*100:.2f}%): Acc={selective['accuracy_at_15pct_rejection']*100:.2f}% "
            f"ErrCap={selective['error_capture_at_15pct_rejection']*100:.2f}% | "
            f"tau_val={val_threshold_15pct:.4f} -> test(rej={val_threshold_on_test['rejection_rate']*100:.2f}%, "
            f"acc={val_threshold_on_test['accepted_accuracy']*100:.2f}%, errcap={val_threshold_on_test['error_capture_rate']*100:.2f}%)"
        )

        summary.append(
            {
                "run_name": run_name,
                "dataset": data["dataset"],
                "arch": data["arch"],
                "loss": data["loss"],
                "accuracy": test_metrics_cal["accuracy"],
                "balanced_accuracy": test_metrics_cal["balanced_accuracy"],
                "macro_f1": test_metrics_cal["macro_f1"],
                "roc_auc": test_metrics_cal["roc_auc"],
                "ece_before": test_cal_before["ece"],
                "ece_after": test_cal_after["ece"],
                "aurc": selective["aurc"],
                "acc_at_15pct_rej": selective["accuracy_at_15pct_rejection"],
                "train_time_seconds": data["train_time_seconds"],
            }
        )

    if processed_count == 0:
        raise FileNotFoundError(
            f"No canonical checkpoint + metrics pairs found in {CHECKPOINTS_DIR}. "
            "Run `python scripts/download_weights.py` or `python scripts/run_experiments.py` first."
        )

    summary_path = METRICS_DIR / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nRe-evaluated {processed_count} checkpoints and updated {summary_path}")


if __name__ == "__main__":
    main()
