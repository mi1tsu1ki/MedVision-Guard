"""Stratified paired benchmark comparing fine-tuned domain models vs local Ollama Qwen2.5-VL-7B."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medvision_guard.configs import get_dataset_spec
from medvision_guard.data import load_medmnist_splits
from medvision_guard.paths import CHECKPOINTS_DIR, METRICS_DIR, configure_local_caches
from medvision_guard.pipeline import ScreeningEngine
from medvision_guard.vlm import (
    DEFAULT_OLLAMA_URL,
    DEFAULT_VLM_MODEL,
    _is_loopback_url,
    check_ollama_status,
    classify_image_zero_shot,
)


def run_benchmark(
    dataset: str,
    run_name: str,
    per_class: int = 15,
    seed: int = 42,
    vlm_model: str = DEFAULT_VLM_MODEL,
) -> dict[str, object]:
    configure_local_caches()
    spec = get_dataset_spec(dataset)
    ckpt_path = CHECKPOINTS_DIR / f"{run_name}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ollama_info = check_ollama_status(DEFAULT_OLLAMA_URL, vlm_model)
    if not ollama_info["available"] or not ollama_info["vlm_ready"]:
        raise RuntimeError(f"Local Ollama VLM not ready: {ollama_info}")
    selected_vlm = str(ollama_info["selected_vlm"])

    _, _, test_ds = load_medmnist_splits(spec.name, image_size=224)
    labels = test_ds.labels
    rng = np.random.default_rng(seed)

    selected_indices: list[int] = []
    for cls_idx in range(spec.num_classes):
        cls_indices = np.where(labels == cls_idx)[0]
        chosen = rng.choice(cls_indices, size=min(per_class, len(cls_indices)), replace=False)
        selected_indices.extend(int(i) for i in chosen)

    # Phase 1: Run domain fine-tuned model first, then free VRAM before loading Ollama VLM.
    engine = ScreeningEngine(ckpt_path)
    engine_arch = engine.arch
    sample_items: list[tuple[int, int, Image.Image, dict[str, object], float]] = []
    for idx in selected_indices:
        pil_img, _ = test_ds.base_dataset[idx]
        if not isinstance(pil_img, Image.Image):
            pil_img = Image.fromarray(pil_img)
        pil_img = pil_img.convert("RGB")
        true_cls = int(labels[idx])

        t0 = time.perf_counter()
        cnn_res = engine.screen_image(pil_img, mc_passes=8, with_vlm=False)
        cnn_elapsed = time.perf_counter() - t0
        sample_items.append((idx, true_cls, pil_img, cnn_res, cnn_elapsed))

    del engine
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    y_true: list[int] = []
    cnn_preds: list[int] = []
    cnn_latencies: list[float] = []
    vlm_preds: list[int] = []
    vlm_latencies: list[float] = []
    parse_failures = 0
    records: list[dict[str, object]] = []

    # Phase 2: Evaluate local Ollama VLM on the exact same stratified subset.
    for k, (idx, true_cls, pil_img, cnn_res, cnn_elapsed) in enumerate(sample_items, start=1):
        cnn_pred = int(cnn_res["predicted_index"])

        vlm_res = classify_image_zero_shot(
            image=pil_img,
            spec=spec,
            model=selected_vlm,
            base_url=DEFAULT_OLLAMA_URL,
        )
        vlm_pred = vlm_res["pred_index"]
        if vlm_pred is None:
            parse_failures += 1
            vlm_pred_eval = -1
        else:
            vlm_pred_eval = int(vlm_pred)

        y_true.append(true_cls)
        cnn_preds.append(cnn_pred)
        cnn_latencies.append(cnn_elapsed)
        vlm_preds.append(vlm_pred_eval)
        vlm_latencies.append(float(vlm_res["elapsed_seconds"]))

        records.append(
            {
                "test_index": idx,
                "true_label": true_cls,
                "cnn_pred": cnn_pred,
                "cnn_confidence": cnn_res["confidence"],
                "cnn_uncertainty": cnn_res["combined_uncertainty"],
                "vlm_pred": vlm_pred,
                "vlm_latency_s": vlm_res["elapsed_seconds"],
                "vlm_raw": vlm_res["raw_response"][:200],
            }
        )
        if k % 10 == 0 or k == len(sample_items):
            print(f"[VLM Benchmark {spec.name}] {k}/{len(sample_items)} done...", flush=True)

    # Unload VLM from Ollama VRAM cleanly after finishing benchmark.
    try:
        with httpx.Client(timeout=10.0, trust_env=not _is_loopback_url(DEFAULT_OLLAMA_URL)) as client:
            client.post(f"{DEFAULT_OLLAMA_URL}/api/chat", json={"model": selected_vlm, "keep_alive": 0})
    except Exception:
        pass

    valid_mask = [p >= 0 for p in vlm_preds]
    y_true_arr = np.asarray(y_true)
    cnn_arr = np.asarray(cnn_preds)
    vlm_arr = np.asarray(vlm_preds)

    # Treat unparseable outputs as incorrect (-1) for strict overall accuracy
    vlm_overall_acc = float(np.mean(vlm_arr == y_true_arr))
    vlm_valid_f1 = (
        float(
            f1_score(
                y_true_arr[valid_mask],
                vlm_arr[valid_mask],
                labels=list(range(spec.num_classes)),
                average="macro",
                zero_division=0,
            )
        )
        if any(valid_mask)
        else 0.0
    )

    output = {
        "dataset": spec.name,
        "subset_size": len(selected_indices),
        "per_class": per_class,
        "seed": seed,
        "domain_model": {
            "run_name": run_name,
            "arch": engine_arch,
            "accuracy": float(accuracy_score(y_true_arr, cnn_arr)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true_arr, cnn_arr)),
            "macro_f1": float(f1_score(y_true_arr, cnn_arr, average="macro", zero_division=0)),
            "mean_latency_seconds": float(np.mean(cnn_latencies)),
        },
        "vlm_model": {
            "model_name": selected_vlm,
            "accuracy": vlm_overall_acc,
            "macro_f1_valid": vlm_valid_f1,
            "parse_failures": parse_failures,
            "parse_failure_rate": float(parse_failures / max(len(selected_indices), 1)),
            "mean_latency_seconds": float(np.mean(vlm_latencies)),
        },
        "records": records,
    }

    out_path = METRICS_DIR / f"vlm_benchmark_{spec.name}.json"
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved VLM benchmark to {out_path}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark fine-tuned model vs Ollama VLM.")
    parser.add_argument("--dataset", default="dermamnist")
    parser.add_argument("--run-name", default="dermamnist_convnext_tiny_weighted_ce_s42")
    parser.add_argument("--per-class", type=int, default=15)
    parser.add_argument("--vlm-model", default=DEFAULT_VLM_MODEL)
    args = parser.parse_args()
    run_benchmark(
        dataset=args.dataset,
        run_name=args.run_name,
        per_class=args.per_class,
        vlm_model=args.vlm_model,
    )


if __name__ == "__main__":
    main()
