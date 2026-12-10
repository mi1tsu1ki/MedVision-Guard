"""Local Ollama multimodal VLM client (Qwen2.5-VL) for clinical reporting and zero-shot benchmarking."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import time
from typing import Any
from urllib.parse import urlparse

import httpx
from PIL import Image

from .configs import DatasetSpec
from .hardware import detect_hardware_profile, select_best_ollama_vlm

DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
DEFAULT_VLM_MODEL = os.environ.get("MEDVISION_VLM_MODEL", "qwen2.5vl:7b")


def _is_loopback_url(url: str) -> bool:
    """Return True when the URL targets local loopback so system HTTP proxies are bypassed."""
    host = (urlparse(url).hostname or "").lower()
    return host in {"127.0.0.1", "localhost", "::1"}


def encode_image_b64(image: Image.Image, max_side: int = 512) -> str:
    """Resize if needed and encode a PIL image as base64 JPEG/PNG for Ollama vision input."""
    rgb = image.convert("RGB")
    if max(rgb.size) > max_side:
        rgb = rgb.copy()
        rgb.thumbnail((max_side, max_side), Image.BILINEAR)
    buf = io.BytesIO()
    rgb.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def check_ollama_status(
    base_url: str = DEFAULT_OLLAMA_URL,
    preferred_model: str = DEFAULT_VLM_MODEL,
    timeout: float = 3.0,
    hardware: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Probe local Ollama daemon and select the best installed vision model for the hardware."""
    hw = hardware if hardware is not None else detect_hardware_profile()
    try:
        with httpx.Client(timeout=timeout, trust_env=not _is_loopback_url(base_url)) as client:
            resp = client.get(f"{base_url.rstrip('/')}/api/tags")
            resp.raise_for_status()
            data = resp.json()
        raw_models = data.get("models", [])
        models = [m.get("name", "") for m in raw_models]
        selection = select_best_ollama_vlm(raw_models, hardware=hw, preferred_model=preferred_model)
        return {
            "available": True,
            "base_url": base_url,
            "installed_models": models,
            "selected_vlm": selection["selected_vlm"],
            "vlm_ready": selection["vlm_ready"],
            "vlm_candidates": selection["candidates"],
            "match_reason_zh": selection["match_reason_zh"],
        }
    except Exception as exc:
        return {
            "available": False,
            "base_url": base_url,
            "installed_models": [],
            "selected_vlm": preferred_model,
            "vlm_ready": False,
            "vlm_candidates": [],
            "match_reason_zh": "Ollama 服务未运行，已自动降级为纯视觉筛查模式",
            "error": str(exc),
        }


def _call_ollama_vision(
    prompt: str,
    image: Image.Image,
    model: str = DEFAULT_VLM_MODEL,
    base_url: str = DEFAULT_OLLAMA_URL,
    timeout: float = 90.0,
    temperature: float = 0.1,
) -> tuple[str, float]:
    """Send a single-turn vision chat request to Ollama and return (content, elapsed_sec)."""
    img_b64 = encode_image_b64(image)
    payload = {
        "model": model,
        "stream": False,
        "options": {"temperature": temperature},
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [img_b64],
            }
        ],
    }
    start = time.perf_counter()
    with httpx.Client(timeout=timeout, trust_env=not _is_loopback_url(base_url)) as client:
        resp = client.post(f"{base_url.rstrip('/')}/api/chat", json=payload)
        resp.raise_for_status()
        data = resp.json()
    elapsed = time.perf_counter() - start
    content = data.get("message", {}).get("content", "").strip()
    return content, elapsed


def generate_clinical_explanation(
    image: Image.Image,
    spec: DatasetSpec,
    screening_result: dict[str, Any],
    model: str = DEFAULT_VLM_MODEL,
    base_url: str = DEFAULT_OLLAMA_URL,
    prechecked_status: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate a structured Chinese clinical auxiliary observation grounded in classifier uncertainty."""
    pred_label = screening_result["predicted_label_zh"]
    conf_pct = screening_result["confidence"] * 100.0
    unc_score = screening_result["combined_uncertainty"]
    abstained = screening_result["abstained"]
    focus_ratio = screening_result.get("gradcam_stats", {}).get("high_attention_area_ratio", 0.0) * 100.0

    gate_instruction = (
        "注意：专有视觉模型对该影像给出了【高不确定性拒识 / 建议人工复核】信号，请重点描述影像形态学特征和需要医生核查的疑点，严禁给出确定性确诊结论。"
        if abstained
        else "专有视觉模型对该影像给出了低不确定性初筛倾向，请结合影像视觉征象补充结构化辅助说明。"
    )

    prompt = (
        f"你是一名严谨的医学影像辅助筛查助手，当前模态为：{spec.modality_zh}（任务：{spec.display_name_zh}）。\n"
        f"专有校准确信度模型输出参考：\n"
        f"- 初步预测类别：{pred_label}\n"
        f"- 校准后置信度：{conf_pct:.1f}%\n"
        f"- 综合不确定性评分：{unc_score:.3f}（是否触发拒识复核：{'是' if abstained else '否'}）\n"
        f"- Grad-CAM 高关注区域占比：{focus_ratio:.1f}%\n"
        f"{gate_instruction}\n\n"
        "请用中文按以下 3 点简明输出（总计不超过 220 字，避免空话）：\n"
        "1. 影像视觉征象观察：\n"
        "2. 结合不确定性门控的临床解读建议：\n"
        "3. 后续复核提示（明确注明本输出仅供辅助筛查参考，不能替代执业医师诊断）："
    )

    status = prechecked_status if prechecked_status is not None else check_ollama_status(base_url=base_url, preferred_model=model)
    if not status["available"] or not status["vlm_ready"]:
        return {
            "ok": False,
            "model": status["selected_vlm"],
            "elapsed_seconds": 0.0,
            "report": "",
            "error": (
                f"本地 Ollama 服务未连接 ({base_url})，已自动降级跳过多模态报告生成。"
                if not status["available"]
                else f"{status['match_reason_zh']}，已自动降级跳过多模态报告生成。"
            ),
        }

    selected_model = status["selected_vlm"]
    try:
        content, elapsed = _call_ollama_vision(
            prompt=prompt,
            image=image,
            model=selected_model,
            base_url=base_url,
            temperature=0.2,
        )
        return {
            "ok": True,
            "model": selected_model,
            "elapsed_seconds": float(elapsed),
            "report": content,
            "error": None,
        }
    except Exception as exc:
        return {
            "ok": False,
            "model": selected_model,
            "elapsed_seconds": 0.0,
            "report": "",
            "error": f"Ollama 调用失败: {exc}",
        }


def _match_class_name(text: str, class_names_en: tuple[str, ...]) -> int | None:
    """Match an English class label using exact lookup or unambiguous word-boundary matching."""
    cleaned = text.lower().strip()
    for i, name in enumerate(class_names_en):
        if cleaned == name.lower():
            return i
    matches = [
        i
        for i, name in enumerate(class_names_en)
        if re.search(rf"(?<![a-z0-9]){re.escape(name.lower())}(?![a-z0-9])", cleaned)
    ]
    return matches[0] if len(matches) == 1 else None


def parse_vlm_class_index(raw_text: str, class_names_en: tuple[str, ...]) -> int | None:
    """Extract predicted integer class index from a VLM JSON or free-form response."""
    num_classes = len(class_names_en)
    json_match = re.search(r"\{.*?\}", raw_text, flags=re.DOTALL)
    if json_match:
        try:
            obj = json.loads(json_match.group(0))
            if "class_index" in obj:
                idx = int(obj["class_index"])
                if 0 <= idx < num_classes:
                    return idx
            if "label" in obj:
                matched = _match_class_name(str(obj["label"]), class_names_en)
                if matched is not None:
                    return matched
        except Exception:
            pass

    digit_match = re.search(r'"?class_index"?\s*[:：]\s*(\d+)', raw_text)
    if digit_match:
        idx = int(digit_match.group(1))
        if 0 <= idx < num_classes:
            return idx

    return _match_class_name(raw_text, class_names_en)


def classify_image_zero_shot(
    image: Image.Image,
    spec: DatasetSpec,
    model: str = DEFAULT_VLM_MODEL,
    base_url: str = DEFAULT_OLLAMA_URL,
) -> dict[str, Any]:
    """Run zero-shot closed-set classification with a local Ollama VLM for benchmarking."""
    options_text = "\n".join(f"{i}: {name}" for i, name in enumerate(spec.class_names_en))
    prompt = (
        f"You are evaluating a medical image from dataset '{spec.display_name_en}' ({spec.modality_zh}).\n"
        f"Classify this image into EXACTLY ONE of the following classes:\n{options_text}\n\n"
        "Respond ONLY with a single JSON object in this exact format:\n"
        '{"class_index": <int>, "confidence": <float between 0 and 1>, "brief_reason": "<short phrase>"}'
    )
    raw, elapsed = _call_ollama_vision(
        prompt=prompt,
        image=image,
        model=model,
        base_url=base_url,
        temperature=0.0,
    )
    pred_idx = parse_vlm_class_index(raw, spec.class_names_en)
    return {
        "pred_index": pred_idx,
        "elapsed_seconds": float(elapsed),
        "raw_response": raw,
    }
