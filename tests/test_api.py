"""FastAPI integration tests for health, models, and image screening endpoints."""

from __future__ import annotations

import io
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
    assert health_resp.json()["checkpoints_count"] == 1

    metrics_resp = client.get("/api/metrics")
    assert metrics_resp.status_code == 200
    assert metrics_resp.json() == {"runs": [], "vlm_benchmarks": []}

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
