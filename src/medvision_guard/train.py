"""End-to-end mixed-precision training, calibration, and test evaluation pipeline."""

from __future__ import annotations

from contextlib import nullcontext
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from .configs import get_dataset_spec
from .data import build_dataloaders
from .hardware import select_torch_device
from .losses import build_loss
from .models import build_model
from .paths import CHECKPOINTS_DIR, METRICS_DIR, configure_local_caches
from .uncertainty import (
    collect_logits,
    collect_mc_probabilities,
    compute_calibration_metrics,
    compute_classification_metrics,
    compute_selective_metrics,
    compute_threshold_operating_point,
    compute_uncertainty_scores,
    fit_temperature,
    softmax_numpy,
)


def set_seed(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_run_name(dataset: str, arch: str, loss_name: str, seed: int = 42) -> str:
    """Create canonical artifact stem for checkpoints and metrics JSON."""
    return f"{dataset.lower()}_{arch.lower()}_{loss_name.lower()}_s{seed}"


def train_and_evaluate(
    dataset: str,
    arch: str = "resnet50",
    loss_name: str = "weighted_ce",
    epochs: int = 12,
    batch_size: int = 64,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    dropout_p: float = 0.25,
    mc_passes: int = 10,
    seed: int = 42,
    image_size: int = 224,
    pretrained: bool = True,
    run_name: str | None = None,
    metrics_dir: Path | None = None,
    checkpoints_dir: Path | None = None,
    save_checkpoint: bool = True,
) -> dict[str, object]:
    """Train a medical imaging model, calibrate via Temperature Scaling, and evaluate on test split."""
    configure_local_caches()
    set_seed(seed)
    spec = get_dataset_spec(dataset)
    run_name = run_name or make_run_name(spec.name, arch, loss_name, seed=seed)
    out_metrics_dir = Path(metrics_dir) if metrics_dir is not None else METRICS_DIR
    out_metrics_dir.mkdir(parents=True, exist_ok=True)
    out_ckpt_dir = Path(checkpoints_dir) if checkpoints_dir is not None else CHECKPOINTS_DIR

    device = select_torch_device()
    use_amp = device.type == "cuda"

    train_loader, val_loader, test_loader, data_stats = build_dataloaders(
        spec.name,
        batch_size=batch_size,
        num_workers=0,
        image_size=image_size,
    )
    class_weights = data_stats["class_weights"].to(device)

    model = build_model(arch=arch, num_classes=spec.num_classes, pretrained=pretrained, dropout_p=dropout_p)
    model = model.to(device)
    num_params = int(sum(p.numel() for p in model.parameters()))

    criterion = build_loss(loss_name=loss_name, class_weights=class_weights).to(device)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    history: list[dict[str, float]] = []
    best_macro_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    train_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_start = time.perf_counter()
        model.train()
        running_loss = 0.0
        total_samples = 0

        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with (torch.amp.autocast("cuda") if use_amp else nullcontext()):
                logits = model(images)
                loss = criterion(logits, targets)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            bs = targets.size(0)
            running_loss += float(loss.item()) * bs
            total_samples += bs

        scheduler.step()
        train_loss = running_loss / max(total_samples, 1)

        val_logits, val_labels = collect_logits(model, val_loader, device)
        val_probs = softmax_numpy(val_logits, temperature=1.0)
        val_loss = float(
            nn.functional.cross_entropy(
                torch.tensor(val_logits, dtype=torch.float32),
                torch.tensor(val_labels, dtype=torch.long),
            ).item()
        )
        val_metrics = compute_classification_metrics(val_probs, val_labels)
        ep_sec = time.perf_counter() - ep_start

        epoch_record = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": float(train_loss),
            "val_loss": val_loss,
            "val_accuracy": val_metrics["accuracy"],
            "val_balanced_accuracy": val_metrics["balanced_accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_roc_auc": val_metrics["roc_auc"],
            "epoch_seconds": float(ep_sec),
        }
        history.append(epoch_record)
        print(
            f"[{run_name}] Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={train_loss:.4f} | val_acc={val_metrics['accuracy']:.4f} | "
            f"val_f1={val_metrics['macro_f1']:.4f} | auc={val_metrics['roc_auc']:.4f} ({ep_sec:.1f}s)",
            flush=True,
        )

        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            best_state = copy.deepcopy(model.state_dict())

    train_elapsed = time.perf_counter() - train_start
    model.load_state_dict(best_state)

    # 1. Fit post-hoc temperature scaling and calibrate abstention threshold strictly on validation split
    val_logits, val_labels = collect_logits(model, val_loader, device)
    temperature, val_cal_before, val_cal_after = fit_temperature(val_logits, val_labels)
    val_probs_temp = softmax_numpy(val_logits, temperature=temperature)
    val_mc_probs = collect_mc_probabilities(
        model,
        val_loader,
        device=device,
        temperature=temperature,
        n_passes=mc_passes,
    )
    val_uncertainty_bundle = compute_uncertainty_scores(val_probs_temp, mc_probs=val_mc_probs)
    val_probs_cal = val_uncertainty_bundle["mean_probs"]
    val_selective = compute_selective_metrics(
        probs=val_probs_cal,
        labels=val_labels,
        uncertainty=val_uncertainty_bundle["combined_uncertainty"],
    )
    val_threshold_15pct = float(val_selective["recommended_threshold_15pct"])

    # 2. Evaluate on test split: raw vs temperature-only (no-MC ablation) vs temperature + MC Dropout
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
    uncertainty_bundle = compute_uncertainty_scores(test_probs_temp, mc_probs=mc_probs)
    test_probs_cal = uncertainty_bundle["mean_probs"]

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
        uncertainty=uncertainty_bundle["combined_uncertainty"],
    )
    val_threshold_on_test = compute_threshold_operating_point(
        probs=test_probs_cal,
        labels=test_labels,
        uncertainty=uncertainty_bundle["combined_uncertainty"],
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

    ckpt_rel: str | None = None
    if save_checkpoint:
        out_ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = out_ckpt_dir / f"{run_name}.pt"
        torch.save(
            {
                "run_name": run_name,
                "dataset": spec.name,
                "arch": arch.lower(),
                "loss": loss_name.lower(),
                "num_classes": spec.num_classes,
                "dropout_p": dropout_p,
                "temperature": temperature,
                "recommended_threshold": val_threshold_15pct,
                "state_dict": best_state,
            },
            ckpt_path,
        )
        try:
            ckpt_rel = str(ckpt_path.relative_to(CHECKPOINTS_DIR.parents[1]))
        except ValueError:
            ckpt_rel = str(ckpt_path)

    result: dict[str, object] = {
        "run_name": run_name,
        "dataset": spec.name,
        "dataset_display_zh": spec.display_name_zh,
        "arch": arch.lower(),
        "loss": loss_name.lower(),
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "dropout_p": dropout_p,
        "mc_passes": mc_passes,
        "seed": seed,
        "device": str(device),
        "gpu_name": (
            torch.cuda.get_device_name(0)
            if device.type == "cuda"
            else ("Apple Silicon MPS" if device.type == "mps" else "cpu")
        ),
        "num_parameters": num_params,
        "train_time_seconds": float(train_elapsed),
        "dataset_stats": {
            "train_size": data_stats["train_size"],
            "val_size": data_stats["val_size"],
            "test_size": data_stats["test_size"],
            "train_class_counts": data_stats["train_class_counts"],
            "test_class_counts": data_stats["test_class_counts"],
        },
        "temperature": temperature,
        "history": history,
        "val_calibration_before": val_cal_before,
        "val_calibration_after": val_cal_after,
        "test_metrics_raw": test_metrics_raw,
        "test_metrics_calibrated": test_metrics_cal,
        "test_calibration_before": test_cal_before,
        "test_calibration_temp_only": test_cal_temp_only,
        "test_calibration_after": test_cal_after,
        "selective_prediction": selective,
        "selective_prediction_temp_only": selective_temp_only,
        "confusion_matrix": cm,
        "per_class_report": per_class,
        "checkpoint_path": ckpt_rel,
    }

    metrics_path = out_metrics_dir / f"{run_name}.json"
    metrics_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[{run_name}] DONE | test_acc={test_metrics_cal['accuracy']:.4f} | "
        f"test_macro_f1={test_metrics_cal['macro_f1']:.4f} | "
        f"ECE {test_cal_before['ece']:.4f} -> {test_cal_after['ece']:.4f} (T={temperature:.3f}) | "
        f"acc@15%rej={selective['accuracy_at_15pct_rejection']:.4f}",
        flush=True,
    )
    return result
