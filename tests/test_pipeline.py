"""Unit tests for model factory, Grad-CAM localization, and VLM output parsing."""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

from medvision_guard.configs import SUPPORTED_ARCHS, get_dataset_spec
from medvision_guard.explain import GradCAM, render_gradcam_overlay
from medvision_guard.models import build_model, set_mc_dropout_mode
from medvision_guard.pipeline import ScreeningEngine
from medvision_guard.vlm import _is_loopback_url, check_ollama_status, parse_vlm_class_index


def test_all_backbones_and_gradcam_offline() -> None:
    x = torch.randn(1, 3, 224, 224)
    pil = Image.new("RGB", (224, 224), color=(120, 80, 90))

    for arch in SUPPORTED_ARCHS:
        model = build_model(arch=arch, num_classes=7, pretrained=False, dropout_p=0.25)
        set_mc_dropout_mode(model, enabled=True)
        out1 = model(x)
        assert out1.shape == (1, 7)

        cam = GradCAM(model, arch)
        hm, pred_cls, logits = cam.generate(x)
        assert hm.shape == (224, 224)
        assert 0.0 <= float(hm.min()) <= float(hm.max()) <= 1.0
        assert 0 <= pred_cls < 7
        assert logits.shape == (7,)

        overlay, stats = render_gradcam_overlay(pil, hm)
        assert overlay.size == (224, 224)
        assert "high_attention_area_ratio" in stats


def test_vlm_response_parser() -> None:
    spec = get_dataset_spec("dermamnist")
    assert parse_vlm_class_index('{"class_index": 4, "confidence": 0.8}', spec.class_names_en) == 4
    assert parse_vlm_class_index("The lesion is likely Melanoma.", spec.class_names_en) == 4
    assert parse_vlm_class_index("Unclear output", spec.class_names_en) is None


def test_vlm_parser_word_boundary_and_ambiguity() -> None:
    pneu_spec = get_dataset_spec("pneumoniamnist")
    assert parse_vlm_class_index("Abnormal opacity suggesting pneumonia", pneu_spec.class_names_en) == 1
    assert parse_vlm_class_index('{"label": "Abnormal (Pneumonia)"}', pneu_spec.class_names_en) == 1
    assert parse_vlm_class_index("No normal lung fields; consistent with pneumonia", pneu_spec.class_names_en) is None
    assert parse_vlm_class_index('{"label": "Normal"}', pneu_spec.class_names_en) == 0


def test_gradcam_works_inside_no_grad_context() -> None:
    x = torch.randn(1, 3, 224, 224)
    model = build_model("convnext_tiny", num_classes=7, pretrained=False, dropout_p=0.25)
    cam = GradCAM(model, "convnext_tiny")
    with torch.no_grad():
        hm, pred_cls, _ = cam.generate(x)
    assert hm.shape == (224, 224)
    assert 0 <= pred_cls < 7


def test_predict_probs_skips_redundant_deterministic_pass(tmp_path: Path) -> None:
    model = build_model("densenet121", num_classes=2, pretrained=False, dropout_p=0.25)
    ckpt_path = tmp_path / "pneumoniamnist_densenet121_weighted_ce_s42.pt"
    torch.save(
        {
            "run_name": "pneumoniamnist_densenet121_weighted_ce_s42",
            "dataset": "pneumoniamnist",
            "arch": "densenet121",
            "loss": "weighted_ce",
            "num_classes": 2,
            "dropout_p": 0.25,
            "temperature": 1.15,
            "recommended_threshold": 0.2,
            "state_dict": model.state_dict(),
        },
        ckpt_path,
    )

    engine = ScreeningEngine(ckpt_path, device=torch.device("cpu"))
    forward_calls = 0

    def _count_forward(_module, _inputs, _outputs) -> None:
        nonlocal forward_calls
        forward_calls += 1

    handle = engine.model.register_forward_hook(_count_forward)
    try:
        x = torch.randn(1, 3, 224, 224)
        engine._predict_probs(x, mc_passes=4)
        assert forward_calls == 4

        forward_calls = 0
        engine._predict_probs(x, mc_passes=1)
        assert forward_calls == 1
    finally:
        handle.remove()


def test_ollama_loopback_bypasses_env_proxy(monkeypatch) -> None:
    assert _is_loopback_url("http://127.0.0.1:11434") is True
    assert _is_loopback_url("http://localhost:11434") is True
    assert _is_loopback_url("http://[::1]:11434") is True
    assert _is_loopback_url("https://example.com:11434") is False

    captured_trust_env: list[bool] = []

    class _FakeResp:
        def raise_for_status(self) -> None:
            return

        def json(self) -> dict[str, object]:
            return {"models": []}

    class _FakeClient:
        def __init__(self, *args, trust_env: bool = True, **kwargs) -> None:
            captured_trust_env.append(trust_env)

        def __enter__(self) -> _FakeClient:
            return self

        def __exit__(self, *args) -> None:
            return

        def get(self, url: str) -> _FakeResp:
            return _FakeResp()

    monkeypatch.setattr("medvision_guard.vlm.httpx.Client", _FakeClient)
    status = check_ollama_status("http://127.0.0.1:11434")
    assert status["available"] is True
    assert captured_trust_env == [False]


def test_multiseed_resolve_and_aggregation(tmp_path: Path, monkeypatch) -> None:
    import json
    import sys

    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import run_multiseed_experiments as rme

    metrics_dir = tmp_path / "metrics"
    multiseed_dir = metrics_dir / "multiseed"
    metrics_dir.mkdir(parents=True)
    multiseed_dir.mkdir(parents=True)
    monkeypatch.setattr(rme, "METRICS_DIR", metrics_dir)
    monkeypatch.setattr(rme, "MULTISEED_DIR", multiseed_dir)
    monkeypatch.setattr(rme, "SUMMARY_PATH", metrics_dir / "multiseed_summary.json")

    cfg_canon = {"config_id": "dermamnist_resnet50_weighted_ce", "canonical": True, "dataset": "dermamnist", "arch": "resnet50", "loss_name": "weighted_ce", "epochs": 12, "lr": 3e-4}
    cfg_ctrl = {"config_id": "dermamnist_resnet50_weighted_ce_lr15e4", "canonical": False, "dataset": "dermamnist", "arch": "resnet50", "loss_name": "weighted_ce", "epochs": 12, "lr": 1.5e-4}

    # Canonical s42 maps to frozen top-level metrics_dir; other seeds/non-canonical go to multiseed_dir
    _, path_42, frozen_42 = rme._resolve_run_path(cfg_canon, 42)
    _, path_123, frozen_123 = rme._resolve_run_path(cfg_canon, 123)
    _, path_ctrl_42, frozen_ctrl_42 = rme._resolve_run_path(cfg_ctrl, 42)
    assert frozen_42 is True and path_42 == metrics_dir / "dermamnist_resnet50_weighted_ce_s42.json"
    assert frozen_123 is False and path_123 == multiseed_dir / "dermamnist_resnet50_weighted_ce_s123.json"
    assert frozen_ctrl_42 is False and path_ctrl_42 == multiseed_dir / "dermamnist_resnet50_weighted_ce_lr15e4_s42.json"

    def _mock_run(f1: float, acc: float) -> dict[str, object]:
        return {
            "dataset": "dermamnist",
            "temperature": 1.5,
            "train_time_seconds": 100.0,
            "test_metrics_calibrated": {"accuracy": acc, "balanced_accuracy": acc - 0.05, "macro_f1": f1, "roc_auc": 0.98},
            "test_calibration_before": {"ece": 0.04, "brier": 0.15, "nll": 0.35},
            "test_calibration_temp_only": {"ece": 0.02},
            "test_calibration_after": {"ece": 0.015, "brier": 0.14, "nll": 0.29},
            "selective_prediction_temp_only": {"aurc": 0.015},
            "selective_prediction": {
                "aurc": 0.014,
                "accuracy_at_15pct_rejection": acc + 0.05,
                "error_capture_at_15pct_rejection": 0.62,
                "recommended_threshold_15pct": 0.30,
                "val_threshold_on_test": {"rejection_rate": 0.14, "accepted_accuracy": acc + 0.045, "error_capture_rate": 0.59},
            },
        }

    for seed, f1_c, f1_r in [(42, 0.88, 0.82), (123, 0.89, 0.83), (2026, 0.87, 0.81)]:
        (multiseed_dir / f"dermamnist_convnext_tiny_weighted_ce_s{seed}.json" if seed != 42 else metrics_dir / "dermamnist_convnext_tiny_weighted_ce_s42.json").write_text(
            json.dumps(_mock_run(f1_c, 0.92)), encoding="utf-8"
        )
        (multiseed_dir / f"dermamnist_resnet50_weighted_ce_lr15e4_s{seed}.json").write_text(
            json.dumps(_mock_run(f1_r, 0.89)), encoding="utf-8"
        )

    summary = rme.build_multiseed_summary(seeds=(42, 123, 2026))
    pair = summary["paired_comparisons"]["dermamnist_convnext_vs_resnet50_same_lr_15e4"]["metrics"]["macro_f1"]
    assert abs(pair["mean_diff"] - 0.06) < 1e-9
    assert pair["n_seeds"] == 3
