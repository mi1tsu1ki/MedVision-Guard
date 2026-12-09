"""Hardware profiling (CUDA, Apple Silicon MPS, CPU) and adaptive model selection."""

from __future__ import annotations

import ctypes
import os
import platform
import re
import subprocess
from typing import Any

import torch

_VISION_FAMILIES = ("vl", "vision", "llava", "minicpm", "internvl", "gemma3")
_NON_VISION_HINTS = ("deepseek-r1", "coder", "embed", "bge-", "nomic-")


def is_mps_available() -> bool:
    """Return True when PyTorch Apple Silicon Metal (MPS) acceleration is available."""
    mps = getattr(torch.backends, "mps", None)
    return bool(mps is not None and mps.is_available())


def select_torch_device() -> torch.device:
    """Choose the best available PyTorch compute backend: CUDA -> Apple MPS -> CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if is_mps_available():
        return torch.device("mps")
    return torch.device("cpu")


def _get_system_memory_mb() -> int:
    """Return total system RAM (or Apple unified memory) in MiB."""
    if hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if isinstance(pages, int) and isinstance(page_size, int) and pages > 0:
                return int((pages * page_size) // (1024 * 1024))
        except Exception:
            pass

    if platform.system() == "Darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=2.0).strip()
            return int(int(out) // (1024 * 1024))
        except Exception:
            pass

    if platform.system() == "Windows":
        try:
            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemStatus()
            stat.dwLength = ctypes.sizeof(_MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return int(stat.ullTotalPhys // (1024 * 1024))
        except Exception:
            pass

    return 0


def _get_macos_chip_name() -> str:
    """Read Apple Silicon / Intel brand string on macOS."""
    if platform.system() != "Darwin":
        return "Apple Silicon MPS"
    try:
        brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=2.0).strip()
        if brand:
            return brand
    except Exception:
        pass
    return "Apple Silicon MPS"


def detect_hardware_profile() -> dict[str, Any]:
    """Inspect local CUDA/MPS/CPU resources and derive adaptive inference recommendations."""
    cpu_count = os.cpu_count() or 1
    sys_ram_mb = _get_system_memory_mb()

    if torch.cuda.is_available():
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
            "platform": platform.system(),
            "gpu_name": gpu_name,
            "vram_total_mb": vram_total_mb,
            "vram_free_mb": vram_free_mb,
            "unified_memory_mb": sys_ram_mb,
            "cpu_count": cpu_count,
            "tier": tier,
            "preferred_arch_order": arch_order,
            "recommended_mc_passes": mc_passes,
            "reason_zh": reason_zh,
        }

    if is_mps_available():
        chip = _get_macos_chip_name()
        mem_mb = sys_ram_mb if sys_ram_mb > 0 else 8192
        mem_gb = mem_mb / 1024.0
        # Apple Silicon shares unified RAM with GPU; budget ~65% when >=16GB, ~50% on 8GB machines
        if mem_mb >= 15000:
            tier = "mps_high"
            arch_order = ["convnext_tiny", "resnet50", "densenet121"]
            mc_passes = 8
            gpu_budget_mb = int(mem_mb * 0.65)
            reason_zh = f"Apple Silicon ({chip}, {mem_gb:.0f} GB 统一内存, MPS 加速)：自动匹配高精度 ConvNeXt-Tiny 与 M=8 次采样"
        else:
            tier = "mps_compact"
            arch_order = ["densenet121", "convnext_tiny", "resnet50"]
            mc_passes = 6
            gpu_budget_mb = max(3600, int(mem_mb * 0.50))
            reason_zh = f"Apple Silicon 紧凑内存 ({chip}, {mem_gb:.0f} GB 统一内存, MPS 加速)：优先选用轻量 DenseNet121 与 M=6 次采样"

        return {
            "device": "mps",
            "platform": "Darwin",
            "gpu_name": chip,
            "vram_total_mb": gpu_budget_mb,
            "vram_free_mb": gpu_budget_mb,
            "unified_memory_mb": mem_mb,
            "cpu_count": cpu_count,
            "tier": tier,
            "preferred_arch_order": arch_order,
            "recommended_mc_passes": mc_passes,
            "reason_zh": reason_zh,
        }

    sys_name = "macOS Intel CPU" if platform.system() == "Darwin" else "CPU"
    return {
        "device": "cpu",
        "platform": platform.system(),
        "gpu_name": sys_name,
        "vram_total_mb": 0,
        "vram_free_mb": 0,
        "unified_memory_mb": sys_ram_mb,
        "cpu_count": cpu_count,
        "tier": "cpu",
        "preferred_arch_order": ["densenet121", "resnet50", "convnext_tiny"],
        "recommended_mc_passes": 4,
        "reason_zh": f"纯 {sys_name} 环境 ({cpu_count} 线程)：优先选用轻量 DenseNet121 (696 万参数) 与 M=4 次采样兼顾速度",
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

    device = str(hardware.get("device", "cpu"))
    has_gpu = device in ("cuda", "mps")
    vram_total_mb = int(hardware.get("vram_total_mb") or 0)
    vram_free_mb = int(hardware.get("vram_free_mb") or vram_total_mb)
    if device == "cuda":
        # Reserve ~1.1 GB for CNN + display headroom on discrete GPU
        vram_budget_mb = max(vram_free_mb, vram_total_mb - 1100)
    elif device == "mps":
        # Reserve ~0.8 GB CNN/Metal buffer inside already-budgeted Apple unified GPU allocation
        vram_budget_mb = max(3200, vram_total_mb - 800)
    else:
        vram_budget_mb = 4200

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
        if has_gpu:
            chosen = max(
                fitting,
                key=lambda x: (
                    1 if x["name"].lower() == preferred_model.lower() else 0,
                    x["params_b"],
                    -x["size_mb"],
                ),
            )
            if device == "mps":
                umem_gb = (hardware.get("unified_memory_mb") or vram_total_mb) / 1024.0
                reason = f"已匹配适配 {umem_gb:.0f} GB Apple 统一内存的本地 VLM：{chosen['name']} ({chosen['size_gb']:.1f} GB)"
            else:
                reason = f"已匹配适配 {vram_total_mb / 1024.0:.1f} GB 显存的本地 VLM：{chosen['name']} ({chosen['size_gb']:.1f} GB)"
        else:
            chosen = min(fitting, key=lambda x: (x["params_b"], x["size_mb"]))
            reason = f"纯 CPU 模式优先匹配轻量本地 VLM：{chosen['name']} ({chosen['size_gb']:.1f} GB)"
        return {
            "selected_vlm": chosen["name"],
            "vlm_ready": True,
            "candidates": candidates,
            "match_reason_zh": reason,
        }

    smallest = min(candidates, key=lambda x: (x["size_mb"] or 999999, x["params_b"]))
    return {
        "selected_vlm": smallest["name"],
        "vlm_ready": True,
        "candidates": candidates,
        "match_reason_zh": f"已选最小视觉模型 {smallest['name']} ({smallest['size_gb']:.1f} GB)，当前设备可能使用内存交换",
    }
