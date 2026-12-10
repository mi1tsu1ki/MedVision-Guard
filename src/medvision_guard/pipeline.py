"""Unified screening inference pipeline combining calibrated MC Dropout, abstention, Grad-CAM, and VLM."""

from __future__ import annotations

from contextlib import nullcontext
import json
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .configs import DatasetSpec, get_dataset_spec
from .data import build_eval_transform
from .explain import GradCAM, pil_to_base64_png, render_gradcam_overlay
from .hardware import select_torch_device
from .models import build_model, set_mc_dropout_mode
from .paths import CHECKPOINTS_DIR, METRICS_DIR, configure_local_caches
from .uncertainty import compute_uncertainty_scores
from .vlm import DEFAULT_OLLAMA_URL, DEFAULT_VLM_MODEL, generate_clinical_explanation


class ScreeningEngine:
    """Loaded calibrated medical imaging model with uncertainty gating and Grad-CAM."""

    def __init__(
        self,
        checkpoint_path: Path,
        device: torch.device | None = None,
    ) -> None:
        configure_local_caches()
        self.checkpoint_path = Path(checkpoint_path)
        self.device = device or select_torch_device()

        payload = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        self.run_name: str = payload["run_name"]
        self.dataset_name: str = payload["dataset"]
        self.arch: str = payload["arch"]
        self.loss_name: str = payload.get("loss", "weighted_ce")
        self.temperature: float = float(payload.get("temperature", 1.0))
        default_threshold = float(payload.get("recommended_threshold", 0.35))
        metrics_file = METRICS_DIR / f"{self.run_name}.json"
        if metrics_file.exists():
            try:
                metrics_data = json.loads(metrics_file.read_text(encoding="utf-8"))
                rec_thr = metrics_data.get("selective_prediction", {}).get("recommended_threshold_15pct")
                if rec_thr is not None:
                    default_threshold = float(rec_thr)
            except (OSError, ValueError, TypeError):
                pass
        self.default_threshold: float = default_threshold
        self.dropout_p: float = float(payload.get("dropout_p", 0.25))

        self.spec: DatasetSpec = get_dataset_spec(self.dataset_name)
        self.model = build_model(
            arch=self.arch,
            num_classes=self.spec.num_classes,
            pretrained=False,
            dropout_p=self.dropout_p,
        )
        self.model.load_state_dict(payload["state_dict"])
        self.model = self.model.to(self.device)
        self.model.eval()
        self.transform = build_eval_transform(224)
        self._lock = threading.Lock()

    @torch.no_grad()
    def _predict_probs(self, tensor: torch.Tensor, mc_passes: int) -> dict[str, np.ndarray]:
        use_amp = self.device.type == "cuda"
        autocast_ctx = torch.amp.autocast("cuda") if use_amp else nullcontext()

        if mc_passes > 1:
            passes: list[np.ndarray] = []
            set_mc_dropout_mode(self.model, enabled=True)
            try:
                for _ in range(mc_passes):
                    with autocast_ctx:
                        logits = self.model(tensor)
                    probs = F.softmax(logits.float() / max(self.temperature, 1e-4), dim=1).cpu().numpy()
                    passes.append(probs)
            finally:
                set_mc_dropout_mode(self.model, enabled=False)
            mc_probs = np.stack(passes, axis=0)
            return compute_uncertainty_scores(det_probs=mc_probs[0], mc_probs=mc_probs)

        set_mc_dropout_mode(self.model, enabled=False)
        with autocast_ctx:
            det_logits = self.model(tensor)
        det_probs = F.softmax(det_logits.float() / max(self.temperature, 1e-4), dim=1).cpu().numpy()
        return compute_uncertainty_scores(det_probs=det_probs, mc_probs=None)

    def screen_image(
        self,
        image: Image.Image,
        uncertainty_threshold: float | None = None,
        mc_passes: int = 8,
        with_vlm: bool = False,
        vlm_model: str = DEFAULT_VLM_MODEL,
        ollama_url: str = DEFAULT_OLLAMA_URL,
        vlm_prechecked_status: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run full screening: calibrated classification, MC Dropout uncertainty, abstention, Grad-CAM, optional VLM."""
        t_start = time.perf_counter()
        rgb = image.convert("RGB")
        resized_input = rgb.resize((224, 224), Image.BILINEAR)
        tensor = self.transform(rgb).unsqueeze(0).to(self.device)

        with self._lock:
            scores = self._predict_probs(tensor, mc_passes=mc_passes)
            probs = scores["mean_probs"][0]
            pred_idx = int(np.argmax(probs))
            confidence = float(scores["confidence"][0])
            entropy_norm = float(scores["entropy_norm"][0])
            bald_mi = float(scores["bald_mi"][0])
            combined_unc = float(scores["combined_uncertainty"][0])

            threshold = float(self.default_threshold if uncertainty_threshold is None else uncertainty_threshold)
            abstained = combined_unc >= threshold
            high_risk = pred_idx in self.spec.high_risk_indices

            cam = GradCAM(self.model, self.arch)
            heatmap, _, _ = cam.generate(tensor, target_class=pred_idx)
            overlay_img, gradcam_stats = render_gradcam_overlay(resized_input, heatmap)

        probabilities = [
            {
                "index": int(idx),
                "label_en": self.spec.class_names_en[int(idx)],
                "label_zh": self.spec.class_names_zh[int(idx)],
                "probability": float(probs[int(idx)]),
                "is_high_risk": int(idx) in self.spec.high_risk_indices,
            }
            for idx in np.argsort(-probs)
        ]

        if abstained:
            decision_status = "CLINICIAN_REVIEW"
            decision_text_zh = "高不确定性拒识：建议转交专科医师复核"
        elif high_risk:
            decision_status = "HIGH_RISK_ALERT"
            decision_text_zh = "低不确定性高危预警：建议优先安排临床复诊"
        else:
            decision_status = "AUTO_ACCEPTED"
            decision_text_zh = "低不确定性自动初筛通过（常规辅助参考）"

        result: dict[str, Any] = {
            "run_name": self.run_name,
            "dataset": self.dataset_name,
            "arch": self.arch,
            "temperature": self.temperature,
            "predicted_index": pred_idx,
            "predicted_label_en": self.spec.class_names_en[pred_idx],
            "predicted_label_zh": self.spec.class_names_zh[pred_idx],
            "is_high_risk_class": high_risk,
            "confidence": confidence,
            "entropy_norm": entropy_norm,
            "bald_mi": bald_mi,
            "combined_uncertainty": combined_unc,
            "uncertainty_threshold": threshold,
            "abstained": abstained,
            "decision_status": decision_status,
            "decision_text_zh": decision_text_zh,
            "probabilities": probabilities,
            "gradcam_stats": gradcam_stats,
            "input_preview_b64": pil_to_base64_png(resized_input),
            "gradcam_overlay_b64": pil_to_base64_png(overlay_img),
            "inference_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
            "vlm_report": None,
        }

        if with_vlm:
            result["vlm_report"] = generate_clinical_explanation(
                image=resized_input,
                spec=self.spec,
                screening_result=result,
                model=vlm_model,
                base_url=ollama_url,
                prechecked_status=vlm_prechecked_status,
            )

        return result


def discover_checkpoints(checkpoints_dir: Path = CHECKPOINTS_DIR) -> list[dict[str, str]]:
    """List saved checkpoint metadata sorted by filename."""
    if not checkpoints_dir.exists():
        return []
    items: list[dict[str, str]] = []
    for pt_file in sorted(checkpoints_dir.glob("*.pt")):
        items.append({"run_name": pt_file.stem, "path": str(pt_file)})
    return items
