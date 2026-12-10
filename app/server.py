"""FastAPI clinical screening workbench backend."""

from __future__ import annotations

from collections import OrderedDict
import io
import json
import math
from pathlib import Path
import threading
from typing import Any

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from starlette.concurrency import run_in_threadpool

from medvision_guard.configs import DATASET_SPECS, get_dataset_spec
from medvision_guard.hardware import (
    _extract_arch_from_run_name,
    _extract_dataset_from_run_name,
    detect_hardware_profile,
    select_recommended_checkpoint,
)
from medvision_guard.paths import CHECKPOINTS_DIR, FIGURES_DIR, METRICS_DIR, SAMPLES_DIR, configure_local_caches
from medvision_guard.pipeline import ScreeningEngine, discover_checkpoints
from medvision_guard.vlm import DEFAULT_OLLAMA_URL, DEFAULT_VLM_MODEL, check_ollama_status

configure_local_caches()

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="MedVision-Guard API",
    version="0.1.0",
    description="Uncertainty-aware and explainable medical image screening workstation.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def disable_static_cache(request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    return response

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

MAX_CACHED_ENGINES = 2
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
_ENGINE_CACHE: OrderedDict[str, ScreeningEngine] = OrderedDict()
_CACHE_LOCK = threading.Lock()


def _get_engine(run_name: str | None = None) -> ScreeningEngine:
    checkpoints = discover_checkpoints(CHECKPOINTS_DIR)
    if not checkpoints:
        raise HTTPException(
            status_code=503,
            detail="尚未检测到已训练的模型权重 (.pt)，请先运行训练脚本生成模型检查点。",
        )

    selected = checkpoints[0]
    if run_name:
        matched = [c for c in checkpoints if c["run_name"] == run_name]
        if not matched:
            raise HTTPException(status_code=404, detail=f"未找到模型权重: {run_name}")
        selected = matched[0]
    else:
        hardware = detect_hardware_profile()
        selected = select_recommended_checkpoint(checkpoints, hardware) or checkpoints[0]

    key = selected["run_name"]
    evicted: list[ScreeningEngine] = []
    with _CACHE_LOCK:
        if key in _ENGINE_CACHE:
            _ENGINE_CACHE.move_to_end(key)
            return _ENGINE_CACHE[key]
        engine = ScreeningEngine(Path(selected["path"]))
        _ENGINE_CACHE[key] = engine
        while len(_ENGINE_CACHE) > max(1, MAX_CACHED_ENGINES):
            _, old_engine = _ENGINE_CACHE.popitem(last=False)
            evicted.append(old_engine)

    if evicted:
        evicted.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return engine


@app.get("/")
def index() -> FileResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Web UI assets not found.")
    return FileResponse(index_file)


@app.get("/api/health")
def health() -> dict[str, Any]:
    checkpoints = discover_checkpoints(CHECKPOINTS_DIR)
    hardware = detect_hardware_profile()
    ollama_status = check_ollama_status(DEFAULT_OLLAMA_URL, DEFAULT_VLM_MODEL, hardware=hardware)
    recommended_ckpt = select_recommended_checkpoint(checkpoints, hardware)
    return {
        "status": "ok",
        "device": hardware["device"],
        "gpu_name": hardware["gpu_name"],
        "hardware": hardware,
        "recommended_run_name": recommended_ckpt["run_name"] if recommended_ckpt else None,
        "checkpoints_count": len(checkpoints),
        "ollama": ollama_status,
    }


def _extract_loss_from_run_name(run_name: str) -> str:
    if "_weighted_ce" in run_name:
        return "weighted_ce"
    if "_focal" in run_name:
        return "focal"
    if "_ce" in run_name:
        return "ce"
    return ""


@app.get("/api/models")
def list_models() -> dict[str, Any]:
    checkpoints = discover_checkpoints(CHECKPOINTS_DIR)
    hardware = detect_hardware_profile()
    enriched: list[dict[str, Any]] = []
    for item in checkpoints:
        run_name = item["run_name"]
        metrics_file = METRICS_DIR / f"{run_name}.json"
        meta: dict[str, Any] = {
            "run_name": run_name,
            "dataset": _extract_dataset_from_run_name(run_name) or None,
            "arch": _extract_arch_from_run_name(run_name) or None,
            "loss": _extract_loss_from_run_name(run_name) or None,
        }
        if metrics_file.exists():
            data = json.loads(metrics_file.read_text(encoding="utf-8"))
            meta.update(
                {
                    "dataset": data.get("dataset") or meta["dataset"],
                    "dataset_display_zh": data.get("dataset_display_zh"),
                    "arch": data.get("arch") or meta["arch"],
                    "loss": data.get("loss") or meta["loss"],
                    "temperature": data.get("temperature"),
                    "recommended_threshold": data.get("selective_prediction", {}).get("recommended_threshold_15pct"),
                    "accuracy": data.get("test_metrics_calibrated", {}).get("accuracy"),
                    "macro_f1": data.get("test_metrics_calibrated", {}).get("macro_f1"),
                    "roc_auc": data.get("test_metrics_calibrated", {}).get("roc_auc"),
                    "ece_after": data.get("test_calibration_after", {}).get("ece"),
                }
            )
        enriched.append(meta)

    recommended_ckpt = select_recommended_checkpoint(enriched or checkpoints, hardware)
    datasets = {
        name: {
            "display_name_zh": spec.display_name_zh,
            "modality_zh": spec.modality_zh,
            "num_classes": spec.num_classes,
            "class_names_zh": list(spec.class_names_zh),
            "description_zh": spec.description_zh,
        }
        for name, spec in DATASET_SPECS.items()
    }
    return {
        "models": enriched,
        "recommended_run_name": recommended_ckpt["run_name"] if recommended_ckpt else None,
        "hardware": hardware,
        "datasets": datasets,
    }


@app.get("/api/samples")
def list_samples(dataset: str | None = None) -> dict[str, Any]:
    manifest = SAMPLES_DIR / "manifest.json"
    if not manifest.exists():
        return {"samples": []}
    records = json.loads(manifest.read_text(encoding="utf-8"))
    if dataset:
        records = [r for r in records if r.get("dataset") == dataset.lower()]
    return {"samples": records}


def _resolve_sample_image_path(filename: str) -> Path:
    """Resolve a curated sample filename safely inside SAMPLES_DIR."""
    base = SAMPLES_DIR.resolve()
    target = (base / filename).resolve()
    if target.parent != base or not target.exists():
        raise HTTPException(status_code=404, detail="Sample image file missing.")
    return target


@app.get("/api/sample-image/{sample_id}")
def get_sample_image(sample_id: str) -> FileResponse:
    manifest = SAMPLES_DIR / "manifest.json"
    if not manifest.exists():
        raise HTTPException(status_code=404, detail="Sample manifest not found.")
    records = json.loads(manifest.read_text(encoding="utf-8"))
    match = next((r for r in records if r.get("id") == sample_id), None)
    if match is None:
        raise HTTPException(status_code=404, detail=f"Sample '{sample_id}' not found.")
    img_path = _resolve_sample_image_path(str(match["filename"]))
    return FileResponse(img_path)


@app.get("/api/metrics")
def get_all_metrics() -> dict[str, Any]:
    runs: list[dict[str, Any]] = []
    if METRICS_DIR.exists():
        for file in sorted(METRICS_DIR.glob("*.json")):
            if file.name in {"summary.json", "multiseed_summary.json"} or file.name.startswith("vlm_benchmark"):
                continue
            data = json.loads(file.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or "run_name" not in data:
                continue
            runs.append(
                {
                    "run_name": data["run_name"],
                    "dataset": data["dataset"],
                    "arch": data["arch"],
                    "loss": data["loss"],
                    "temperature": data["temperature"],
                    "train_time_seconds": data["train_time_seconds"],
                    "raw": data["test_metrics_raw"],
                    "calibrated": data["test_metrics_calibrated"],
                    "ece_before": data["test_calibration_before"]["ece"],
                    "ece_after": data["test_calibration_after"]["ece"],
                    "brier_before": data["test_calibration_before"]["brier"],
                    "brier_after": data["test_calibration_after"]["brier"],
                    "selective": data["selective_prediction"],
                }
            )

    vlm_benchmarks: list[dict[str, Any]] = []
    multiseed_summary: dict[str, Any] | None = None
    if METRICS_DIR.exists():
        for file in sorted(METRICS_DIR.glob("vlm_benchmark_*.json")):
            vlm_benchmarks.append(json.loads(file.read_text(encoding="utf-8")))
        ms_path = METRICS_DIR / "multiseed_summary.json"
        if ms_path.exists():
            multiseed_summary = json.loads(ms_path.read_text(encoding="utf-8"))

    return {"runs": runs, "vlm_benchmarks": vlm_benchmarks, "multiseed": multiseed_summary}


_FIGURE_TITLES: dict[str, str] = {
    "fig_dataset_dist.png": "DermaMNIST 与 PneumoniaMNIST 训练集类别长尾分布对比",
    "fig_training_curves.png": "多骨干网络与不平衡损失函数训练损失及验证集收敛轨迹",
    "fig_confusion_matrix.png": "ConvNeXt-Tiny 最优模型跨模态归一化混淆矩阵",
    "fig_calibration_reliability.png": "温度缩放与 MC Dropout 校准前后可靠性图 (ECE 对比)",
    "fig_selective_arc.png": "不确定性拒识-准确率提升曲线 (ARC) 与误诊拦截率",
    "fig_gradcam_cases.png": "典型病例 Grad-CAM 病灶热力图与高危漏诊拦截案例",
    "fig_vlm_comparison.png": "专有微调视觉模型与本地 Qwen2.5-VL-7B 分层对比",
    "fig_multiseed_robustness.png": "多种子实验稳定性、同学习率消融与跨模态选择性拒识提升",
}


@app.get("/api/figures")
def list_figures() -> dict[str, Any]:
    """List curated evaluation figures generated in outputs/figures."""
    if not FIGURES_DIR.exists():
        return {"figures": []}
    order = list(_FIGURE_TITLES.keys())
    pngs = sorted(
        FIGURES_DIR.glob("*.png"),
        key=lambda p: (order.index(p.name) if p.name in order else 999, p.name),
    )
    return {
        "figures": [
            {
                "filename": p.name,
                "title_zh": _FIGURE_TITLES.get(p.name, p.stem),
                "url": f"/api/figures/{p.name}",
            }
            for p in pngs
        ]
    }


@app.get("/api/figures/{filename}")
def get_figure(filename: str) -> FileResponse:
    """Serve a single PNG chart from outputs/figures safely."""
    base = FIGURES_DIR.resolve()
    target = (base / filename).resolve()
    if target.parent != base or target.suffix.lower() != ".png" or not target.exists():
        raise HTTPException(status_code=404, detail="Figure not found.")
    return FileResponse(target)


@app.post("/api/screen")
async def screen_scan(
    file: UploadFile | None = File(default=None),
    sample_id: str | None = Form(default=None),
    run_name: str | None = Form(default=None),
    uncertainty_threshold: float | None = Form(default=None),
    mc_passes: int = Form(default=8),
    with_vlm: bool = Form(default=False),
) -> dict[str, Any]:
    if uncertainty_threshold is not None and (
        not math.isfinite(uncertainty_threshold) or not (0.0 <= uncertainty_threshold <= 1.0)
    ):
        raise HTTPException(status_code=400, detail="拒识不确定性阈值 τ 必须位于 [0.0, 1.0] 范围内。")

    engine = await run_in_threadpool(_get_engine, run_name)
    ground_truth: dict[str, Any] | None = None

    if file is not None:
        chunks: list[bytes] = []
        total_bytes = 0
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="上传图像超过 10 MB 大小限制。")
            chunks.append(chunk)
        raw_bytes = b"".join(chunks)
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="上传的图像为空。")
        try:
            with Image.open(io.BytesIO(raw_bytes)) as opened:
                w, h = opened.size
                if w <= 0 or h <= 0 or (w * h) > MAX_IMAGE_PIXELS:
                    raise HTTPException(
                        status_code=413,
                        detail=f"图像分辨率过大 ({w}×{h})，单图总像素不能超过 {MAX_IMAGE_PIXELS:,}。",
                    )
                image = opened.convert("RGB")
        except HTTPException:
            raise
        except Image.DecompressionBombError as exc:
            raise HTTPException(
                status_code=413,
                detail=f"图像分辨率过大，单图总像素不能超过 {MAX_IMAGE_PIXELS:,}。",
            ) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"无法解析图像文件: {exc}") from exc
    elif sample_id:
        manifest = SAMPLES_DIR / "manifest.json"
        if not manifest.exists():
            raise HTTPException(status_code=404, detail="未找到内置测试样本清单。")
        records = json.loads(manifest.read_text(encoding="utf-8"))
        match = next((r for r in records if r.get("id") == sample_id), None)
        if match is None:
            raise HTTPException(status_code=404, detail=f"未找到示例样本: {sample_id}")
        sample_dataset = str(match.get("dataset", "")).lower()
        if sample_dataset and sample_dataset != engine.dataset_name:
            raise HTTPException(
                status_code=400,
                detail=f"内置样本 {sample_id} 属于 {sample_dataset}，与当前所选模型 ({engine.dataset_name}) 不匹配。",
            )
        img_path = _resolve_sample_image_path(str(match["filename"]))
        with Image.open(img_path) as opened:
            image = opened.convert("RGB")
        spec = get_dataset_spec(match["dataset"])
        gt_idx = int(match["true_label"])
        ground_truth = {
            "index": gt_idx,
            "label_en": spec.class_names_en[gt_idx],
            "label_zh": spec.class_names_zh[gt_idx],
        }
    else:
        raise HTTPException(status_code=400, detail="请上传影像文件或选择一个测试样本。")

    ollama_status: dict[str, Any] | None = None
    selected_vlm = DEFAULT_VLM_MODEL
    if with_vlm:
        hardware = detect_hardware_profile()
        ollama_status = await run_in_threadpool(check_ollama_status, DEFAULT_OLLAMA_URL, DEFAULT_VLM_MODEL, 3.0, hardware)
        selected_vlm = ollama_status.get("selected_vlm") or DEFAULT_VLM_MODEL

    result = await run_in_threadpool(
        engine.screen_image,
        image=image,
        uncertainty_threshold=uncertainty_threshold,
        mc_passes=max(1, min(mc_passes, 16)),
        with_vlm=with_vlm,
        vlm_model=selected_vlm,
        vlm_prechecked_status=ollama_status,
    )
    result["ground_truth"] = ground_truth
    return result
