"""Post-hoc temperature scaling, calibration metrics, MC Dropout, and selective prediction."""

from __future__ import annotations

from contextlib import nullcontext
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from .models import set_mc_dropout_mode


def softmax_numpy(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Compute numerically stable temperature-scaled softmax probabilities."""
    scaled = logits / max(temperature, 1e-4)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


def compute_calibration_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> dict[str, object]:
    """Compute ECE, MCE, Brier score, NLL, and reliability diagram bin statistics."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    correctness = (predictions == labels).astype(np.float64)

    n = len(labels)
    num_classes = probs.shape[1]
    one_hot = np.eye(num_classes)[labels]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    eps = 1e-12
    true_probs = np.clip(probs[np.arange(n), labels], eps, 1.0)
    nll = float(-np.mean(np.log(true_probs)))

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bins_out: list[dict[str, float | int]] = []

    for idx in range(n_bins):
        low, high = bin_edges[idx], bin_edges[idx + 1]
        if idx == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        count = int(np.sum(mask))
        if count == 0:
            bins_out.append(
                {
                    "bin_lower": float(low),
                    "bin_upper": float(high),
                    "count": 0,
                    "avg_confidence": float((low + high) / 2.0),
                    "avg_accuracy": 0.0,
                }
            )
            continue
        avg_conf = float(np.mean(confidences[mask]))
        avg_acc = float(np.mean(correctness[mask]))
        gap = abs(avg_acc - avg_conf)
        ece += (count / n) * gap
        mce = max(mce, gap)
        bins_out.append(
            {
                "bin_lower": float(low),
                "bin_upper": float(high),
                "count": count,
                "avg_confidence": avg_conf,
                "avg_accuracy": avg_acc,
            }
        )

    return {
        "ece": float(ece),
        "mce": float(mce),
        "brier": brier,
        "nll": nll,
        "bins": bins_out,
    }


def fit_temperature(
    val_logits: np.ndarray,
    val_labels: np.ndarray,
) -> tuple[float, dict[str, object], dict[str, object]]:
    """Optimize scalar Temperature T on validation logits by minimizing NLL."""
    logits_t = torch.tensor(val_logits, dtype=torch.float32)
    labels_t = torch.tensor(val_labels, dtype=torch.long)

    log_temp = nn.Parameter(torch.zeros(1, dtype=torch.float32))
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=60)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = torch.clamp(torch.exp(log_temp), min=0.05, max=20.0)
        loss = F.cross_entropy(logits_t / temp, labels_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    temperature = float(torch.clamp(torch.exp(log_temp.detach()), min=0.05, max=20.0).item())

    before_probs = softmax_numpy(val_logits, temperature=1.0)
    after_probs = softmax_numpy(val_logits, temperature=temperature)
    return (
        temperature,
        compute_calibration_metrics(before_probs, val_labels),
        compute_calibration_metrics(after_probs, val_labels),
    )


def compute_uncertainty_scores(
    det_probs: np.ndarray,
    mc_probs: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute confidence, normalized predictive entropy, BALD mutual information, and total risk score."""
    num_classes = det_probs.shape[1]
    max_entropy = math.log(num_classes)
    eps = 1e-12

    if mc_probs is not None:
        # mc_probs shape: (T, N, C)
        mean_probs = np.mean(mc_probs, axis=0)
        p_clip = np.clip(mean_probs, eps, 1.0)
        total_entropy = -np.sum(p_clip * np.log(p_clip), axis=1)
        pass_clip = np.clip(mc_probs, eps, 1.0)
        expected_entropy = -np.mean(np.sum(pass_clip * np.log(pass_clip), axis=2), axis=0)
        bald_mi = np.maximum(total_entropy - expected_entropy, 0.0)
        epistemic_var = np.mean(np.var(mc_probs, axis=0), axis=1)
        base_probs = mean_probs
    else:
        p_clip = np.clip(det_probs, eps, 1.0)
        total_entropy = -np.sum(p_clip * np.log(p_clip), axis=1)
        bald_mi = np.zeros_like(total_entropy)
        epistemic_var = np.zeros_like(total_entropy)
        base_probs = det_probs

    entropy_norm = np.clip(total_entropy / max(max_entropy, eps), 0.0, 1.0)
    confidence = np.max(base_probs, axis=1)
    # Combined normalized screening uncertainty score in [0, 1]
    margin_uncertainty = 1.0 - confidence
    combined_uncertainty = np.clip(0.65 * entropy_norm + 0.35 * margin_uncertainty, 0.0, 1.0)

    return {
        "mean_probs": base_probs,
        "confidence": confidence,
        "entropy_norm": entropy_norm,
        "bald_mi": bald_mi,
        "epistemic_var": epistemic_var,
        "combined_uncertainty": combined_uncertainty,
    }


def compute_classification_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
) -> dict[str, float]:
    """Compute Accuracy, Balanced Accuracy, Macro-F1, Weighted-F1, and Macro ROC-AUC."""
    preds = np.argmax(probs, axis=1)
    num_classes = probs.shape[1]
    if num_classes == 2:
        roc_auc = float(roc_auc_score(labels, probs[:, 1]))
    else:
        roc_auc = float(roc_auc_score(labels, probs, multi_class="ovr", average="macro"))

    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(labels, preds, average="weighted", zero_division=0)),
        "roc_auc": roc_auc,
    }


def compute_threshold_operating_point(
    probs: np.ndarray,
    labels: np.ndarray,
    uncertainty: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    """Evaluate a fixed abstention threshold out-of-sample on a dataset split."""
    preds = np.argmax(probs, axis=1)
    errors = (preds != labels).astype(np.float64)
    n = len(labels)
    abstained = uncertainty >= float(threshold)
    n_rejected = int(np.sum(abstained))
    n_accepted = int(n - n_rejected)
    rejection_rate = float(n_rejected / n) if n > 0 else 0.0
    coverage = float(n_accepted / n) if n > 0 else 0.0
    error_recall = float(np.sum(errors[abstained]) / max(np.sum(errors), 1.0))

    if n_accepted > 0:
        acc_accepted = float(np.mean(preds[~abstained] == labels[~abstained]))
        f1_accepted = float(f1_score(labels[~abstained], preds[~abstained], average="macro", zero_division=0))
        risk = 1.0 - acc_accepted
    else:
        acc_accepted = 0.0
        f1_accepted = 0.0
        risk = 1.0

    return {
        "threshold": float(threshold),
        "rejection_rate": rejection_rate,
        "coverage": coverage,
        "accepted_accuracy": acc_accepted,
        "accepted_macro_f1": f1_accepted,
        "risk": risk,
        "error_capture_rate": error_recall,
        "n_rejected": n_rejected,
        "n_accepted": n_accepted,
    }


def compute_selective_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    uncertainty: np.ndarray,
    rejection_rates: list[float] | None = None,
) -> dict[str, object]:
    """Evaluate Accuracy-Rejection Curve, AURC, and operating thresholds."""
    if rejection_rates is None:
        rejection_rates = [round(r, 2) for r in np.linspace(0.0, 0.50, 51)]

    preds = np.argmax(probs, axis=1)
    errors = (preds != labels).astype(np.float64)
    n = len(labels)
    order = np.argsort(-uncertainty)  # highest uncertainty first

    curve: list[dict[str, float]] = []
    risks: list[float] = []
    coverages: list[float] = []

    for rate in rejection_rates:
        n_reject = int(round(rate * n))
        n_reject = min(max(n_reject, 0), n - 1)
        rejected_idx = order[:n_reject]
        accepted_idx = order[n_reject:]

        acc_accepted = float(np.mean(preds[accepted_idx] == labels[accepted_idx]))
        f1_accepted = float(f1_score(labels[accepted_idx], preds[accepted_idx], average="macro", zero_division=0))
        risk = 1.0 - acc_accepted
        coverage = float(len(accepted_idx) / n)
        threshold = float(uncertainty[order[n_reject - 1]]) if n_reject > 0 else 1.0
        error_recall = float(np.sum(errors[rejected_idx]) / max(np.sum(errors), 1.0))

        risks.append(risk)
        coverages.append(coverage)
        curve.append(
            {
                "rejection_rate": float(n_reject / n),
                "coverage": coverage,
                "accepted_accuracy": acc_accepted,
                "accepted_macro_f1": f1_accepted,
                "risk": risk,
                "threshold": threshold,
                "error_capture_rate": error_recall,
            }
        )

    # Sort by coverage ascending for trapezoidal AURC integration
    cov_arr = np.asarray(coverages)[::-1]
    risk_arr = np.asarray(risks)[::-1]
    aurc = float(np.trapezoid(risk_arr, cov_arr)) if hasattr(np, "trapezoid") else float(np.trapz(risk_arr, cov_arr))

    # Default clinical safety operating point: 15% rejection budget
    op_15 = min(curve, key=lambda item: abs(item["rejection_rate"] - 0.15))
    return {
        "aurc": aurc,
        "recommended_threshold_15pct": float(op_15["threshold"]),
        "accuracy_at_15pct_rejection": float(op_15["accepted_accuracy"]),
        "error_capture_at_15pct_rejection": float(op_15["error_capture_rate"]),
        "curve": curve,
    }


@torch.no_grad()
def collect_logits(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Run deterministic inference on a DataLoader and return (logits, labels)."""
    set_mc_dropout_mode(model, enabled=False)
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    use_amp = device.type == "cuda"
    autocast_ctx = torch.amp.autocast("cuda") if use_amp else nullcontext()

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        with autocast_ctx:
            logits = model(images)
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(targets.numpy())

    return np.concatenate(all_logits, axis=0), np.concatenate(all_labels, axis=0)


@torch.no_grad()
def collect_mc_probabilities(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    temperature: float = 1.0,
    n_passes: int = 10,
) -> np.ndarray:
    """Run n_passes stochastic MC Dropout forward passes and return array (T, N, C)."""
    use_amp = device.type == "cuda"
    autocast_ctx = torch.amp.autocast("cuda") if use_amp else nullcontext()
    pass_probs: list[np.ndarray] = []

    for _ in range(n_passes):
        set_mc_dropout_mode(model, enabled=True)
        batches: list[np.ndarray] = []
        for images, _ in loader:
            images = images.to(device, non_blocking=True)
            with autocast_ctx:
                logits = model(images)
            probs = F.softmax(logits.float() / max(temperature, 1e-4), dim=1)
            batches.append(probs.cpu().numpy())
        pass_probs.append(np.concatenate(batches, axis=0))

    set_mc_dropout_mode(model, enabled=False)
    return np.stack(pass_probs, axis=0)
