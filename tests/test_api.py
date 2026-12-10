"""FastAPI integration tests for health, models, and image screening endpoints."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import torch
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import server
from medvision_guard.models import build_model


def test_health_models_and_screen_endpoint(tmp_path: Path, monkeypatch) -> None:
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    model = build_model("resnet50", num_classes=2, pretrained=False, dropout_p=0.25)
    ckpt_path = ckpt_dir / "pneumoniamnist_resnet50_weighted_ce_s42.pt"
    torch.save(
        {
            "run_name": "pneumoniamnist_resnet50_weighted_ce_s42",
            "dataset": "pneumoniamnist",
            "arch": "resnet50",
            "loss": "weighted_ce",
            "num_classes": 2,
            "dropout_p": 0.25,
            "temperature": 1.25,
            "recommended_threshold": 0.35,
            "state_dict": model.state_dict(),
        },
        ckpt_path,
    )

    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir(parents=True)
    (metrics_dir / "summary.json").write_text('[{"run_name": "dummy"}]', encoding="utf-8")

    monkeypatch.setattr(server, "CHECKPOINTS_DIR", ckpt_dir)
    monkeypatch.setattr(server, "METRICS_DIR", metrics_dir)
    monkeypatch.setattr(server, "SAMPLES_DIR", tmp_path / "samples")
    monkeypatch.setattr(server, "FIGURES_DIR", tmp_path / "figures")
    server._ENGINE_CACHE.clear()

    client = TestClient(server.app)
    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200
    health_data = health_resp.json()
    assert health_data["checkpoints_count"] == 1
    assert "tier" in health_data["hardware"]
    assert health_data["recommended_run_name"] == "pneumoniamnist_resnet50_weighted_ce_s42"

    metrics_resp = client.get("/api/metrics")
    assert metrics_resp.status_code == 200
    assert metrics_resp.json() == {"runs": [], "vlm_benchmarks": [], "multiseed": None}

    figures_resp = client.get("/api/figures")
    assert figures_resp.status_code == 200
    assert figures_resp.json() == {"figures": []}

    models_resp = client.get("/api/models")
    assert models_resp.status_code == 200
    assert models_resp.json()["models"][0]["run_name"] == "pneumoniamnist_resnet50_weighted_ce_s42"

    buf = io.BytesIO()
    Image.new("RGB", (224, 224), color=(180, 180, 180)).save(buf, format="PNG")
    buf.seek(0)
    screen_resp = client.post(
        "/api/screen",
        files={"file": ("xray.png", buf.getvalue(), "image/png")},
        data={"mc_passes": "3", "with_vlm": "false"},
    )
    assert screen_resp.status_code == 200
    body = screen_resp.json()
    assert body["dataset"] == "pneumoniamnist"
    assert len(body["probabilities"]) == 2
    assert "gradcam_overlay_b64" in body
    assert "inference_ms" in body


def test_empty_checkpoints_graceful_status(tmp_path: Path, monkeypatch) -> None:
    empty_ckpt = tmp_path / "empty_ckpts"
    empty_ckpt.mkdir(parents=True)
    monkeypatch.setattr(server, "CHECKPOINTS_DIR", empty_ckpt)
    monkeypatch.setattr(server, "METRICS_DIR", tmp_path / "m")
    monkeypatch.setattr(server, "SAMPLES_DIR", tmp_path / "s")
    server._ENGINE_CACHE.clear()

    client = TestClient(server.app)
    assert client.get("/api/models").json()["models"] == []
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(120, 120, 120)).save(buf, format="PNG")
    resp = client.post("/api/screen", files={"file": ("t.png", buf.getvalue(), "image/png")})
    assert resp.status_code == 503


def test_screen_vlm_graceful_degradation_single_probe(tmp_path: Path, monkeypatch) -> None:
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    model = build_model("densenet121", num_classes=7, pretrained=False, dropout_p=0.25)
    torch.save(
        {
            "run_name": "dermamnist_densenet121_weighted_ce_s42",
            "dataset": "dermamnist",
            "arch": "densenet121",
            "loss": "weighted_ce",
            "num_classes": 7,
            "dropout_p": 0.25,
            "temperature": 1.1,
            "recommended_threshold": 0.30,
            "state_dict": model.state_dict(),
        },
        ckpt_dir / "dermamnist_densenet121_weighted_ce_s42.pt",
    )
    monkeypatch.setattr(server, "CHECKPOINTS_DIR", ckpt_dir)
    server._ENGINE_CACHE.clear()

    probe_calls = 0

    def fake_probe(*args, **kwargs):
        nonlocal probe_calls
        probe_calls += 1
        return {
            "available": False,
            "base_url": "http://127.0.0.1:11434",
            "installed_models": [],
            "selected_vlm": "qwen2.5vl:3b",
            "vlm_ready": False,
            "vlm_candidates": [],
            "match_reason_zh": "Ollama 服务未运行，已自动降级为纯视觉筛查模式",
        }

    monkeypatch.setattr(server, "check_ollama_status", fake_probe)
    client = TestClient(server.app)
    buf = io.BytesIO()
    Image.new("RGB", (224, 224), color=(140, 110, 100)).save(buf, format="PNG")
    resp = client.post(
        "/api/screen",
        files={"file": ("skin.png", buf.getvalue(), "image/png")},
        data={"mc_passes": "2", "with_vlm": "true"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert probe_calls == 1
    assert body["vlm_report"]["ok"] is False
    assert body["vlm_report"]["model"] == "qwen2.5vl:3b"


def test_upload_size_limit_returns_413(tmp_path: Path, monkeypatch) -> None:
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    model = build_model("resnet50", num_classes=2, pretrained=False, dropout_p=0.25)
    torch.save(
        {
            "run_name": "pneumoniamnist_resnet50_weighted_ce_s42",
            "dataset": "pneumoniamnist",
            "arch": "resnet50",
            "loss": "weighted_ce",
            "num_classes": 2,
            "dropout_p": 0.25,
            "temperature": 1.2,
            "recommended_threshold": 0.3,
            "state_dict": model.state_dict(),
        },
        ckpt_dir / "pneumoniamnist_resnet50_weighted_ce_s42.pt",
    )
    monkeypatch.setattr(server, "CHECKPOINTS_DIR", ckpt_dir)
    monkeypatch.setattr(server, "MAX_UPLOAD_BYTES", 128)
    server._ENGINE_CACHE.clear()

    client = TestClient(server.app)
    resp = client.post(
        "/api/screen",
        files={"file": ("oversized.png", b"\x89PNG\r\n\x1a\n" + b"0" * 256, "image/png")},
    )
    assert resp.status_code == 413


def test_api_metrics_returns_multiseed_and_skips_summary_files(tmp_path: Path, monkeypatch) -> None:
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir(parents=True)
    run_payload = {
        "run_name": "dermamnist_resnet50_ce_s42",
        "dataset": "dermamnist",
        "arch": "resnet50",
        "loss": "ce",
        "temperature": 1.74,
        "train_time_seconds": 395.0,
        "test_metrics_raw": {"accuracy": 0.90, "balanced_accuracy": 0.82, "macro_f1": 0.83, "roc_auc": 0.98},
        "test_metrics_calibrated": {"accuracy": 0.907, "balanced_accuracy": 0.833, "macro_f1": 0.842, "roc_auc": 0.988},
        "test_calibration_before": {"ece": 0.054, "brier": 0.151},
        "test_calibration_after": {"ece": 0.014, "brier": 0.139},
        "selective_prediction": {"aurc": 0.014, "accuracy_at_15pct_rejection": 0.962, "error_capture_at_15pct_rejection": 0.656},
    }
    multiseed_payload = {"seeds": [42, 123, 2026], "n_seeds": 3, "configs": {}, "paired_comparisons": {}}
    (metrics_dir / "dermamnist_resnet50_ce_s42.json").write_text(json.dumps(run_payload), encoding="utf-8")
    (metrics_dir / "summary.json").write_text(json.dumps({"note": "should be skipped"}), encoding="utf-8")
    (metrics_dir / "multiseed_summary.json").write_text(json.dumps(multiseed_payload), encoding="utf-8")

    monkeypatch.setattr(server, "METRICS_DIR", metrics_dir)
    client = TestClient(server.app)
    resp = client.get("/api/metrics")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["runs"]) == 1
    assert body["runs"][0]["run_name"] == "dermamnist_resnet50_ce_s42"
    assert body["multiseed"] == multiseed_payload


def test_engine_cache_lru_eviction(tmp_path: Path, monkeypatch) -> None:
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    for arch in ("resnet50", "densenet121"):
        model = build_model(arch, num_classes=2, pretrained=False, dropout_p=0.25)
        run_name = f"pneumoniamnist_{arch}_weighted_ce_s42"
        torch.save(
            {
                "run_name": run_name,
                "dataset": "pneumoniamnist",
                "arch": arch,
                "loss": "weighted_ce",
                "num_classes": 2,
                "dropout_p": 0.25,
                "temperature": 1.1,
                "recommended_threshold": 0.3,
                "state_dict": model.state_dict(),
            },
            ckpt_dir / f"{run_name}.pt",
        )

    monkeypatch.setattr(server, "CHECKPOINTS_DIR", ckpt_dir)
    monkeypatch.setattr(server, "MAX_CACHED_ENGINES", 1)
    server._ENGINE_CACHE.clear()

    eng1 = server._get_engine("pneumoniamnist_resnet50_weighted_ce_s42")
    assert eng1.arch == "resnet50"
    assert list(server._ENGINE_CACHE.keys()) == ["pneumoniamnist_resnet50_weighted_ce_s42"]

    eng2 = server._get_engine("pneumoniamnist_densenet121_weighted_ce_s42")
    assert eng2.arch == "densenet121"
    assert list(server._ENGINE_CACHE.keys()) == ["pneumoniamnist_densenet121_weighted_ce_s42"]


def test_oversized_pixel_dimensions_returns_413(tmp_path: Path, monkeypatch) -> None:
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    model = build_model("densenet121", num_classes=2, pretrained=False, dropout_p=0.25)
    torch.save(
        {
            "run_name": "pneumoniamnist_densenet121_weighted_ce_s42",
            "dataset": "pneumoniamnist",
            "arch": "densenet121",
            "loss": "weighted_ce",
            "num_classes": 2,
            "dropout_p": 0.25,
            "temperature": 1.1,
            "recommended_threshold": 0.2,
            "state_dict": model.state_dict(),
        },
        ckpt_dir / "pneumoniamnist_densenet121_weighted_ce_s42.pt",
    )
    monkeypatch.setattr(server, "CHECKPOINTS_DIR", ckpt_dir)
    monkeypatch.setattr(server, "MAX_IMAGE_PIXELS", 1000)
    server._ENGINE_CACHE.clear()

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(150, 150, 150)).save(buf, format="PNG")
    client = TestClient(server.app)
    resp = client.post(
        "/api/screen",
        files={"file": ("huge_dims.png", buf.getvalue(), "image/png")},
    )
    assert resp.status_code == 413


def test_api_metrics_returns_multiseed_and_skips_summary_files(tmp_path: Path, monkeypatch) -> None:
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir(parents=True)
    run_payload = {
        "run_name": "dermamnist_resnet50_ce_s42",
        "dataset": "dermamnist",
        "arch": "resnet50",
        "loss": "ce",
        "temperature": 1.74,
        "train_time_seconds": 395.0,
        "test_metrics_raw": {"accuracy": 0.90, "balanced_accuracy": 0.82, "macro_f1": 0.83, "roc_auc": 0.98},
        "test_metrics_calibrated": {"accuracy": 0.907, "balanced_accuracy": 0.833, "macro_f1": 0.842, "roc_auc": 0.988},
        "test_calibration_before": {"ece": 0.054, "brier": 0.151},
        "test_calibration_after": {"ece": 0.014, "brier": 0.139},
        "selective_prediction": {"aurc": 0.014, "accuracy_at_15pct_rejection": 0.962, "error_capture_at_15pct_rejection": 0.656},
    }
    multiseed_payload = {"seeds": [42, 123, 2026], "n_seeds": 3, "configs": {}, "paired_comparisons": {}}
    (metrics_dir / "dermamnist_resnet50_ce_s42.json").write_text(json.dumps(run_payload), encoding="utf-8")
    (metrics_dir / "summary.json").write_text(json.dumps({"note": "should be skipped"}), encoding="utf-8")
    (metrics_dir / "multiseed_summary.json").write_text(json.dumps(multiseed_payload), encoding="utf-8")

    monkeypatch.setattr(server, "METRICS_DIR", metrics_dir)
    client = TestClient(server.app)
    resp = client.get("/api/metrics")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["runs"]) == 1
    assert body["runs"][0]["run_name"] == "dermamnist_resnet50_ce_s42"
    assert body["multiseed"] == multiseed_payload


def test_screen_rejects_cross_modality_sample_and_invalid_threshold(tmp_path: Path, monkeypatch) -> None:
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    model = build_model("densenet121", num_classes=2, pretrained=False, dropout_p=0.25)
    torch.save(
        {
            "run_name": "pneumoniamnist_densenet121_weighted_ce_s42",
            "dataset": "pneumoniamnist",
            "arch": "densenet121",
            "loss": "weighted_ce",
            "num_classes": 2,
            "dropout_p": 0.25,
            "temperature": 1.1,
            "recommended_threshold": 0.2,
            "state_dict": model.state_dict(),
        },
        ckpt_dir / "pneumoniamnist_densenet121_weighted_ce_s42.pt",
    )

    samples_dir = tmp_path / "samples"
    samples_dir.mkdir(parents=True)
    Image.new("RGB", (64, 64), color=(180, 120, 120)).save(samples_dir / "derma_sample.png")
    (samples_dir / "manifest.json").write_text(
        json.dumps(
            [
                {
                    "id": "dermamnist_c4_1",
                    "dataset": "dermamnist",
                    "filename": "derma_sample.png",
                    "true_label": 4,
                }
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(server, "CHECKPOINTS_DIR", ckpt_dir)
    monkeypatch.setattr(server, "SAMPLES_DIR", samples_dir)
    server._ENGINE_CACHE.clear()

    client = TestClient(server.app)
    mismatch_resp = client.post(
        "/api/screen",
        data={
            "sample_id": "dermamnist_c4_1",
            "run_name": "pneumoniamnist_densenet121_weighted_ce_s42",
        },
    )
    assert mismatch_resp.status_code == 400

    for bad_tau in ("-0.1", "1.5", "nan"):
        bad_resp = client.post(
            "/api/screen",
            data={
                "sample_id": "dermamnist_c4_1",
                "run_name": "pneumoniamnist_densenet121_weighted_ce_s42",
                "uncertainty_threshold": bad_tau,
            },
        )
        assert bad_resp.status_code == 400


def test_list_models_infers_metadata_without_metrics_json(tmp_path: Path, monkeypatch) -> None:
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    model = build_model("resnet50", num_classes=2, pretrained=False, dropout_p=0.25)
    run_name = "pneumoniamnist_resnet50_weighted_ce_s99"
    torch.save(
        {
            "run_name": run_name,
            "dataset": "pneumoniamnist",
            "arch": "resnet50",
            "loss": "weighted_ce",
            "num_classes": 2,
            "dropout_p": 0.25,
            "temperature": 1.1,
            "recommended_threshold": 0.2,
            "state_dict": model.state_dict(),
        },
        ckpt_dir / f"{run_name}.pt",
    )

    monkeypatch.setattr(server, "CHECKPOINTS_DIR", ckpt_dir)
    monkeypatch.setattr(server, "METRICS_DIR", tmp_path / "missing_metrics")
    server._ENGINE_CACHE.clear()

    client = TestClient(server.app)
    models = client.get("/api/models").json()["models"]
    assert len(models) == 1
    assert models[0]["dataset"] == "pneumoniamnist"
    assert models[0]["arch"] == "resnet50"
    assert models[0]["loss"] == "weighted_ce"


def test_decompression_bomb_error_returns_413(tmp_path: Path, monkeypatch) -> None:
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    model = build_model("densenet121", num_classes=2, pretrained=False, dropout_p=0.25)
    torch.save(
        {
            "run_name": "pneumoniamnist_densenet121_weighted_ce_s42",
            "dataset": "pneumoniamnist",
            "arch": "densenet121",
            "loss": "weighted_ce",
            "num_classes": 2,
            "dropout_p": 0.25,
            "temperature": 1.1,
            "recommended_threshold": 0.2,
            "state_dict": model.state_dict(),
        },
        ckpt_dir / "pneumoniamnist_densenet121_weighted_ce_s42.pt",
    )
    monkeypatch.setattr(server, "CHECKPOINTS_DIR", ckpt_dir)
    server._ENGINE_CACHE.clear()

    def _raise_bomb(*args, **kwargs):
        raise Image.DecompressionBombError("Image size exceeds limit")

    monkeypatch.setattr(server.Image, "open", _raise_bomb)
    client = TestClient(server.app)
    resp = client.post(
        "/api/screen",
        files={"file": ("bomb.png", b"\x89PNG\r\n\x1a\n" + b"0" * 32, "image/png")},
    )
    assert resp.status_code == 413


def test_api_metrics_returns_multiseed_and_skips_summary_files(tmp_path: Path, monkeypatch) -> None:
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir(parents=True)
    run_payload = {
        "run_name": "dermamnist_resnet50_ce_s42",
        "dataset": "dermamnist",
        "arch": "resnet50",
        "loss": "ce",
        "temperature": 1.74,
        "train_time_seconds": 395.0,
        "test_metrics_raw": {"accuracy": 0.90, "balanced_accuracy": 0.82, "macro_f1": 0.83, "roc_auc": 0.98},
        "test_metrics_calibrated": {"accuracy": 0.907, "balanced_accuracy": 0.833, "macro_f1": 0.842, "roc_auc": 0.988},
        "test_calibration_before": {"ece": 0.054, "brier": 0.151},
        "test_calibration_after": {"ece": 0.014, "brier": 0.139},
        "selective_prediction": {"aurc": 0.014, "accuracy_at_15pct_rejection": 0.962, "error_capture_at_15pct_rejection": 0.656},
    }
    multiseed_payload = {"seeds": [42, 123, 2026], "n_seeds": 3, "configs": {}, "paired_comparisons": {}}
    (metrics_dir / "dermamnist_resnet50_ce_s42.json").write_text(json.dumps(run_payload), encoding="utf-8")
    (metrics_dir / "summary.json").write_text(json.dumps({"note": "should be skipped"}), encoding="utf-8")
    (metrics_dir / "multiseed_summary.json").write_text(json.dumps(multiseed_payload), encoding="utf-8")

    monkeypatch.setattr(server, "METRICS_DIR", metrics_dir)
    client = TestClient(server.app)
    resp = client.get("/api/metrics")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["runs"]) == 1
    assert body["runs"][0]["run_name"] == "dermamnist_resnet50_ce_s42"
    assert body["multiseed"] == multiseed_payload
