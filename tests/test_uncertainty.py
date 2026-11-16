"""Unit tests for calibration, uncertainty metrics, selective prediction, and losses."""

from __future__ import annotations

import numpy as np
import torch

from medvision_guard.losses import FocalLoss, build_loss
from medvision_guard.uncertainty import (
    compute_calibration_metrics,
    compute_selective_metrics,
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
