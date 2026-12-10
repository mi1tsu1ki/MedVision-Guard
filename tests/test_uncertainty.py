"""Unit tests for calibration, uncertainty metrics, selective prediction, and losses."""

from __future__ import annotations

import numpy as np
import torch

from medvision_guard.losses import FocalLoss, build_loss
from medvision_guard.uncertainty import (
    compute_calibration_metrics,
    compute_selective_metrics,
    compute_threshold_operating_point,
    compute_uncertainty_scores,
    fit_temperature,
    softmax_numpy,
)


def test_temperature_scaling_reduces_nll_and_ece() -> None:
    rng = np.random.default_rng(7)
    n, k = 400, 4
    labels = rng.integers(0, k, size=n)
    # Overconfident logits (multiplied by 6.0) with moderate label noise
    logits = rng.normal(0.0, 0.8, size=(n, k))
    for i in range(n):
        target = labels[i] if rng.random() > 0.2 else int((labels[i] + 1) % k)
        logits[i, target] += 2.5
    overconfident_logits = logits * 4.0

    temp, before, after = fit_temperature(overconfident_logits, labels)
    assert temp > 1.2
    assert after["nll"] < before["nll"]
    assert after["ece"] <= before["ece"]


def test_selective_metrics_improves_accuracy_with_rejection() -> None:
    probs = np.array(
        [
            [0.95, 0.05],  # correct, low uncertainty
            [0.92, 0.08],  # correct, low uncertainty
            [0.52, 0.48],  # wrong, high uncertainty
            [0.55, 0.45],  # wrong, high uncertainty
            [0.88, 0.12],  # correct, low uncertainty
            [0.85, 0.15],  # correct, low uncertainty
        ]
    )
    labels = np.array([0, 0, 1, 1, 0, 0])
    scores = compute_uncertainty_scores(probs)
    selective = compute_selective_metrics(
        probs=probs,
        labels=labels,
        uncertainty=scores["combined_uncertainty"],
        rejection_rates=[0.0, 0.34, 0.50],
    )
    acc_0 = selective["curve"][0]["accepted_accuracy"]
    acc_34 = selective["curve"][1]["accepted_accuracy"]
    assert acc_0 < 0.70
    assert acc_34 == 1.0


def test_losses_produce_finite_scalars() -> None:
    logits = torch.randn(8, 7, requires_grad=True)
    targets = torch.randint(0, 7, (8,))
    weights = torch.ones(7)
    for name in ("ce", "weighted_ce", "focal"):
        loss_fn = build_loss(name, class_weights=weights)
        loss = loss_fn(logits, targets)
        assert torch.isfinite(loss)
        loss.backward(retain_graph=True)
        logits.grad.zero_()
    assert isinstance(build_loss("focal", weights), FocalLoss)


def test_softmax_numpy_sums_to_one() -> None:
    logits = np.array([[10.0, -5.0, 0.0], [1.0, 2.0, 3.0]])
    probs = softmax_numpy(logits, temperature=2.0)
    assert np.allclose(probs.sum(axis=1), 1.0)


def test_selective_metrics_default_grid_hits_exact_15pct() -> None:
    rng = np.random.default_rng(42)
    n = 200
    probs = np.zeros((n, 2), dtype=np.float64)
    conf = np.linspace(0.55, 0.99, n)
    probs[:, 0] = conf
    probs[:, 1] = 1.0 - conf
    labels = np.zeros(n, dtype=np.int64)
    # Put errors in the lowest-confidence slice
    labels[:25] = 1
    rng.shuffle(labels[:25])

    scores = compute_uncertainty_scores(probs)
    selective = compute_selective_metrics(
        probs=probs,
        labels=labels,
        uncertainty=scores["combined_uncertainty"],
    )
    curve = selective["curve"]
    assert len(curve) == 51
    pt_15 = min(curve, key=lambda item: abs(item["rejection_rate"] - 0.15))
    assert abs(pt_15["rejection_rate"] - 0.15) <= 0.005
    assert np.isclose(selective["accuracy_at_15pct_rejection"], pt_15["accepted_accuracy"])


def test_threshold_operating_point_and_all_rejected_guard() -> None:
    probs = np.array([[0.9, 0.1], [0.8, 0.2], [0.4, 0.6], [0.6, 0.4]])
    labels = np.array([0, 0, 0, 1])
    uncertainty = np.array([0.1, 0.2, 0.8, 0.7])

    op = compute_threshold_operating_point(probs, labels, uncertainty, threshold=0.5)
    assert op["n_rejected"] == 2
    assert op["n_accepted"] == 2
    assert op["accepted_accuracy"] == 1.0
    assert op["error_capture_rate"] == 1.0

    all_rej = compute_threshold_operating_point(probs, labels, uncertainty, threshold=0.05)
    assert all_rej["n_rejected"] == 4
    assert all_rej["n_accepted"] == 0
    assert np.isfinite(all_rej["accepted_accuracy"])
    assert all_rej["risk"] == 1.0
