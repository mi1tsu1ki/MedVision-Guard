"""Unit tests for hardware detection, adaptive checkpoint/VLM matching, and weight downloader."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from unittest.mock import patch

from medvision_guard.hardware import (
    detect_hardware_profile,
    is_vision_ollama_model,
    select_best_ollama_vlm,
    select_recommended_checkpoint,
    select_torch_device,
)


def test_detect_hardware_cpu_fallback() -> None:
    with (
        patch("medvision_guard.hardware.torch.cuda.is_available", return_value=False),
        patch("medvision_guard.hardware.is_mps_available", return_value=False),
    ):
        hw = detect_hardware_profile()
    assert hw["device"] == "cpu"
    assert hw["tier"] == "cpu"
    assert hw["preferred_arch_order"][0] == "densenet121"
    assert hw["recommended_mc_passes"] == 4


def test_detect_hardware_macos_apple_silicon_mps_tiers() -> None:
    with (
        patch("medvision_guard.hardware.torch.cuda.is_available", return_value=False),
        patch("medvision_guard.hardware.is_mps_available", return_value=True),
        patch("medvision_guard.hardware._get_macos_chip_name", return_value="Apple M3 Pro"),
        patch("medvision_guard.hardware._get_system_memory_mb", return_value=18432),
    ):
        hw_18gb = detect_hardware_profile()
        assert select_torch_device().type == "mps"
    assert hw_18gb["device"] == "mps"
    assert hw_18gb["tier"] == "mps_high"
    assert hw_18gb["gpu_name"] == "Apple M3 Pro"
    assert hw_18gb["preferred_arch_order"][0] == "convnext_tiny"
    assert hw_18gb["recommended_mc_passes"] == 8

    with (
        patch("medvision_guard.hardware.torch.cuda.is_available", return_value=False),
        patch("medvision_guard.hardware.is_mps_available", return_value=True),
        patch("medvision_guard.hardware._get_macos_chip_name", return_value="Apple M1"),
        patch("medvision_guard.hardware._get_system_memory_mb", return_value=8192),
    ):
        hw_8gb = detect_hardware_profile()
    assert hw_8gb["tier"] == "mps_compact"
    assert hw_8gb["preferred_arch_order"][0] == "densenet121"
    assert hw_8gb["recommended_mc_passes"] == 6

    tags = [
        {"name": "qwen2.5vl:3b", "size": int(2.6 * 1024**3), "details": {"families": ["qwen25vl"], "parameter_size": "3.1B"}},
        {"name": "qwen2.5vl:7b", "size": int(5.56 * 1024**3), "details": {"families": ["qwen25vl"], "parameter_size": "8.3B"}},
        {"name": "qwen2.5vl:32b", "size": int(19.0 * 1024**3), "details": {"families": ["qwen25vl"], "parameter_size": "32.8B"}},
    ]
    assert select_best_ollama_vlm(tags, hw_18gb)["selected_vlm"] == "qwen2.5vl:7b"
    assert select_best_ollama_vlm(tags, hw_8gb)["selected_vlm"] == "qwen2.5vl:3b"


def test_checkpoint_selection_adapts_to_device_tier() -> None:
    ckpts = [
        {"run_name": "dermamnist_resnet50_ce_s42", "dataset": "dermamnist", "arch": "resnet50"},
        {"run_name": "dermamnist_densenet121_weighted_ce_s42", "dataset": "dermamnist", "arch": "densenet121"},
        {"run_name": "dermamnist_convnext_tiny_weighted_ce_s42", "dataset": "dermamnist", "arch": "convnext_tiny"},
        {"run_name": "pneumoniamnist_convnext_tiny_weighted_ce_s42", "dataset": "pneumoniamnist", "arch": "convnext_tiny"},
    ]
    gpu_hw = {"preferred_arch_order": ["convnext_tiny", "resnet50", "densenet121"]}
    cpu_hw = {"preferred_arch_order": ["densenet121", "resnet50", "convnext_tiny"]}

    assert select_recommended_checkpoint(ckpts, gpu_hw)["run_name"] == "dermamnist_convnext_tiny_weighted_ce_s42"
    assert select_recommended_checkpoint(ckpts, cpu_hw)["run_name"] == "dermamnist_densenet121_weighted_ce_s42"


def test_ollama_vlm_selection_respects_vram_and_ignores_text_models() -> None:
    tags = [
        {"name": "deepseek-r1:32b", "size": int(18.5 * 1024**3), "details": {"family": "qwen2", "parameter_size": "32.8B"}},
        {"name": "qwen2.5-coder:32b", "size": int(18.5 * 1024**3), "details": {"family": "qwen2", "parameter_size": "32.8B"}},
        {"name": "qwen2.5vl:3b", "size": int(2.6 * 1024**3), "details": {"families": ["qwen25vl"], "parameter_size": "3.1B"}},
        {"name": "qwen2.5vl:7b", "size": int(5.56 * 1024**3), "details": {"families": ["qwen25vl"], "parameter_size": "8.3B"}},
        {"name": "qwen2.5vl:32b", "size": int(19.0 * 1024**3), "details": {"families": ["qwen25vl"], "parameter_size": "32.8B"}},
    ]
    assert not is_vision_ollama_model(tags[0])
    assert is_vision_ollama_model(tags[3])

    hw_8gb = {"device": "cuda", "vram_total_mb": 8188, "vram_free_mb": 6900}
    res_8gb = select_best_ollama_vlm(tags, hw_8gb)
    assert res_8gb["vlm_ready"] is True
    assert res_8gb["selected_vlm"] == "qwen2.5vl:7b"

    hw_4gb = {"device": "cuda", "vram_total_mb": 4096, "vram_free_mb": 3200}
    res_4gb = select_best_ollama_vlm(tags, hw_4gb)
    assert res_4gb["selected_vlm"] == "qwen2.5vl:3b"

    hw_cpu = {"device": "cpu", "vram_total_mb": 0, "vram_free_mb": 0}
    res_cpu = select_best_ollama_vlm(tags, hw_cpu)
    assert res_cpu["selected_vlm"] == "qwen2.5vl:3b"


def test_download_weights_sha256_helper(tmp_path: Path) -> None:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "download_weights.py"
    spec = importlib.util.spec_from_file_location("download_weights", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert len(mod.WEIGHT_ASSETS) == 3
    sample = tmp_path / "dummy.pt"
    sample.write_bytes(b"medvision-guard-test")
    assert mod.sha256_file(sample) == hashlib.sha256(b"medvision-guard-test").hexdigest()
