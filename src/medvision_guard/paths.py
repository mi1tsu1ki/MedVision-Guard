"""Centralized project path resolution and D-drive cache isolation."""

from __future__ import annotations

import os
from pathlib import Path


def get_project_root() -> Path:
    """Return the root directory of the medvision-guard repository."""
    return Path(__file__).resolve().parents[2]


PROJECT_ROOT = get_project_root()
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = PROJECT_ROOT / ".cache"
TORCH_CACHE_DIR = CACHE_DIR / "torch"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CHECKPOINTS_DIR = OUTPUTS_DIR / "checkpoints"
METRICS_DIR = OUTPUTS_DIR / "metrics"
FIGURES_DIR = OUTPUTS_DIR / "figures"
SAMPLES_DIR = OUTPUTS_DIR / "samples"


def configure_local_caches() -> None:
    """Keep PyTorch Hub and HuggingFace caches inside the project directory."""
    TORCH_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCH_HOME", str(TORCH_CACHE_DIR))
    os.environ.setdefault("HF_HOME", str(CACHE_DIR / "hf"))
    # Allow seamless CPU fallback for any PyTorch op unsupported on Apple Silicon MPS.
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    for directory in (DATA_DIR, CHECKPOINTS_DIR, METRICS_DIR, FIGURES_DIR, SAMPLES_DIR):
        directory.mkdir(parents=True, exist_ok=True)
