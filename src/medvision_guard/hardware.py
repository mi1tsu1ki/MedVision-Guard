"""Hardware profiling and adaptive vision/VLM model selection."""

from __future__ import annotations

import os
import re
from typing import Any

import torch

_VISION_FAMILIES = ("vl", "vision", "llava", "minicpm", "internvl", "gemma3")
_NON_VISION_HINTS = ("deepseek-r1", "coder", "embed", "bge-", "nomic-")


def detect_hardware_profile() -> dict[str, Any]:
    """Inspect local CUDA/CPU resources and derive adaptive inference recommendations."""
    cpu_count = os.cpu_count() or 1
    has_cuda = torch.cuda.is_available()

    if not has_cuda:
        return {
            "device": "cpu",
            "gpu_name": "CPU",
            "vram_total_mb": 0,
            "vram_free_mb": 0,
            "cpu_count": cpu_count,
            "tier": "cpu",
            "preferred_arch_order": ["densenet121", "resnet50", "convnext_tiny"],
            "recommended_mc_passes": 4,
            "reason_zh": f"纯 CPU 环境 ({cpu_count} 线程)：优先选用轻量 DenseNet121 (696 万参数) 与 M=4 次采样兼顾速度",
        }

    props = torch.cuda.get_device_properties(0)
    vram_total_mb = int(props.total_memory // (1024 * 1024))
    try:
        free_bytes, _ = torch.cuda.mem_get_info(0)
        vram_free_mb = int(free_bytes // (1024 * 1024))
    except Exception:
        vram_free_mb = vram_total_mb

    gpu_name = props.name
    vram_gb = vram_total_mb / 1024.0

    if vram_total_mb >= 10000:
        tier = "cuda_high"
        arch_order = ["convnext_tiny", "resnet50", "densenet121"]
        mc_passes = 8
        reason_zh = f"高性能 GPU ({gpu_name}, {vram_gb:.1f} GB)：自动匹配高精度 ConvNeXt-Tiny 与 M=8 次采样"
    elif vram_total_mb >= 5500:
        tier = "cuda_mid"
        arch_order = ["convnext_tiny", "resnet50", "densenet121"]
        mc_passes = 8
        reason_zh = f"主流显卡 ({gpu_name}, {vram_gb:.1f} GB)：自动匹配高精度 ConvNeXt-Tiny 与 M=8 次采样"
    else:
        tier = "cuda_compact"
        arch_order = ["densenet121", "convnext_tiny", "resnet50"]
        mc_passes = 6
        reason_zh = f"紧凑显存 GPU ({gpu_name}, {vram_gb:.1f} GB)：优先选用轻量 DenseNet121 与 M=6 次采样"

    return {
        "device": "cuda",
        "gpu_name": gpu_name,
        "vram_total_mb": vram_total_mb,
        "vram_free_mb": vram_free_mb,
        "cpu_count": cpu_count,
        "tier": tier,
        "preferred_arch_order": arch_order,
        "recommended_mc_passes": mc_passes,
        "reason_zh": reason_zh,
    }


def _extract_arch_from_run_name(run_name: str) -> str:
    for arch in ("convnext_tiny", "densenet121", "resnet50"):
        if arch in run_name:
            return arch
    return ""


def _extract_dataset_from_run_name(run_name: str) -> str:
    if run_name.startswith("dermamnist"):
        return "dermamnist"
    if run_name.startswith("pneumoniamnist"):
        return "pneumoniamnist"
    return ""


def select_recommended_checkpoint(
    checkpoints: list[dict[str, Any]],
    hardware: dict[str, Any],
    preferred_dataset: str = "dermamnist",
) -> dict[str, Any] | None:
    """Choose the best available checkpoint matching the current hardware tier."""
    if not checkpoints:
        return None

    arch_order: list[str] = hardware.get("preferred_arch_order") or ["convnext_tiny", "resnet50", "densenet121"]
    arch_rank = {arch: idx for idx, arch in enumerate(arch_order)}

    def _loss_priority(name: str) -> int:
        if "_weighted_ce" in name:
            return 0
        if "_ce" in name:
            return 1
        return 2

    def _score(item: dict[str, Any]) -> tuple[int, int, int, str]:
        run_name = str(item.get("run_name", ""))
        dataset = str(item.get("dataset") or _extract_dataset_from_run_name(run_name))
        arch = str(item.get("arch") or _extract_arch_from_run_name(run_name))
        ds_pri = 0 if dataset == preferred_dataset else 1
        ar_pri = arch_rank.get(arch, len(arch_rank))
        return (ds_pri, ar_pri, _loss_priority(run_name), run_name)

    return min(checkpoints, key=_score)


def is_vision_ollama_model(model_entry: dict[str, Any]) -> bool:
    """Identify whether an Ollama /api/tags entry is a multimodal vision-language model."""
    name = str(model_entry.get("name", "")).lower()
    if any(hint in name for hint in _NON_VISION_HINTS):
        return False
    details = model_entry.get("details") or {}
    families = [str(f).lower() for f in (details.get("families") or [])]
    family = str(details.get("family", "")).lower()
    all_tokens = [name, family, *families]
    return any(any(vf in tok for vf in _VISION_FAMILIES) for tok in all_tokens)


def _estimate_param_billions(model_entry: dict[str, Any]) -> float:
    details = model_entry.get("details") or {}
    raw = str(details.get("parameter_size", "")).strip().upper()
    m = re.match(r"^([\d.]+)\s*([BM])", raw)
    if m:
        val = float(m.group(1))
        return val if m.group(2) == "B" else val / 1000.0
    size_bytes = float(model_entry.get("size") or 0)
    if size_bytes > 0:
        return size_bytes / (1024**3) / 0.72
    return 7.0


def select_best_ollama_vlm(
    models: list[dict[str, Any]],
    hardware: dict[str, Any],
    preferred_model: str = "qwen2.5vl:7b",
) -> dict[str, Any]:
    """Select the highest-capability installed Ollama vision model that fits device memory."""
    vision_models = [m for m in models if is_vision_ollama_model(m)]
    if not vision_models:
        return {
            "selected_vlm": preferred_model,
            "vlm_ready": False,
            "candidates": [],
            "match_reason_zh": "Ollama 在线，但未检测到已拉取的视觉模型 (如 qwen2.5vl:7b)",
        }

    is_cuda = hardware.get("device") == "cuda"
    vram_total_mb = int(hardware.get("vram_total_mb") or 0)
    vram_free_mb = int(hardware.get("vram_free_mb") or vram_total_mb)
    # Reserve ~1.1 GB for CNN + display headroom when evaluating peak VLM fit on CUDA
    vram_budget_mb = max(vram_free_mb, vram_total_mb - 1100) if is_cuda else 4200

    candidates: list[dict[str, Any]] = []
    fitting: list[dict[str, Any]] = []
    for entry in vision_models:
        name = str(entry.get("name", ""))
        size_mb = int((entry.get("size") or 0) // (1024 * 1024))
        params_b = _estimate_param_billions(entry)
        fits = True if size_mb == 0 else (size_mb <= int(vram_budget_mb * 1.05))
        item = {
            "name": name,
            "size_mb": size_mb,
            "size_gb": round(size_mb / 1024.0, 2),
            "params_b": round(params_b, 1),
            "fits_device": fits,
        }
        candidates.append(item)
        if fits:
            fitting.append(item)

    if fitting:
        if is_cuda:
            # Prefer highest parameter capacity that fits comfortably, breaking ties by preferred_model
            chosen = max(
                fitting,
                key=lambda x: (
                    1 if x["name"].lower() == preferred_model.lower() else 0,
                    x["params_b"],
                    -x["size_mb"],
                ),
            )
            reason = f"已匹配适配 {vram_total_mb / 1024.0:.1f} GB 显存的本地 VLM：{chosen['name']} ({chosen['size_gb']:.1f} GB)"
        else:
            # On CPU, prefer smallest vision model for acceptable latency
            chosen = min(fitting, key=lambda x: (x["params_b"], x["size_mb"]))
            reason = f"纯 CPU 模式优先匹配轻量本地 VLM：{chosen['name']} ({chosen['size_gb']:.1f} GB)"
        return {
            "selected_vlm": chosen["name"],
            "vlm_ready": True,
            "candidates": candidates,
            "match_reason_zh": reason,
        }

    # Vision model exists but is larger than ideal budget: pick smallest one and warn cleanly
    smallest = min(candidates, key=lambda x: (x["size_mb"] or 999999, x["params_b"]))
    return {
        "selected_vlm": smallest["name"],
        "vlm_ready": True,
        "candidates": candidates,
        "match_reason_zh": f"已选最小视觉模型 {smallest['name']} ({smallest['size_gb']:.1f} GB)，当前设备可能使用内存交换",
    }
