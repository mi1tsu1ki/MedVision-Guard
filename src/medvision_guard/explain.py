"""Native PyTorch Grad-CAM lesion localization and heatmap overlay renderer."""

from __future__ import annotations

import base64
import io

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from .models import get_target_layer, set_mc_dropout_mode


class GradCAM:
    """Compute spatial Grad-CAM attribution maps for convolutional and ConvNeXt backbones."""

    def __init__(self, model: nn.Module, arch: str) -> None:
        self.model = model
        self.target_layer = get_target_layer(model, arch)
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._handles: list[object] = []

    def _register_hooks(self) -> None:
        def fwd_hook(_module: nn.Module, _inputs: tuple, output: torch.Tensor) -> None:
            self._activations = output.detach().clone()
            if output.requires_grad:
                output.register_hook(lambda grad: setattr(self, "_gradients", grad.detach().clone()))

        self._handles.append(self.target_layer.register_forward_hook(fwd_hook))

    def remove_hooks(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: int | None = None,
    ) -> tuple[np.ndarray, int, np.ndarray]:
        """Compute normalized [0, 1] Grad-CAM heatmap for a single image tensor (1, C, H, W)."""
        if input_tensor.ndim != 4 or input_tensor.shape[0] != 1:
            raise ValueError(f"Expected input_tensor shape (1, C, H, W), got {tuple(input_tensor.shape)}")

        self._register_hooks()
        try:
            with torch.enable_grad():
                set_mc_dropout_mode(self.model, enabled=False)
                self.model.zero_grad(set_to_none=True)

                logits = self.model(input_tensor)
                if target_class is None:
                    target_class = int(torch.argmax(logits, dim=1).item())
                score = logits[0, target_class]
                score.backward()

                if self._activations is None or self._gradients is None:
                    raise RuntimeError("Grad-CAM hooks failed to capture activations or gradients.")

                # Pool spatial gradients across height and width: (1, C, 1, 1)
                weights = self._gradients.mean(dim=(2, 3), keepdim=True)
                cam = torch.sum(weights * self._activations, dim=1, keepdim=True)
                cam = F.relu(cam)
                cam = F.interpolate(cam, size=input_tensor.shape[2:], mode="bilinear", align_corners=False)
                cam_np = cam.squeeze().cpu().numpy().astype(np.float32)

                cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
                if cam_max - cam_min > 1e-8:
                    cam_np = (cam_np - cam_min) / (cam_max - cam_min)
                else:
                    cam_np = np.zeros_like(cam_np)

                return cam_np, target_class, logits.detach().cpu().numpy()[0]
        finally:
            self.remove_hooks()


def render_gradcam_overlay(
    image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap: str = "jet",
) -> tuple[Image.Image, dict[str, float | list[int]]]:
    """Blend a [0, 1] Grad-CAM heatmap onto an RGB PIL image and compute focus stats."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    hm_img = Image.fromarray((np.clip(heatmap, 0.0, 1.0) * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
    hm_norm = np.asarray(hm_img, dtype=np.float32) / 255.0

    cmap = matplotlib.colormaps.get_cmap(colormap)
    colored = (cmap(hm_norm)[:, :, :3] * 255.0).astype(np.float32)
    base = np.asarray(rgb, dtype=np.float32)

    blended = np.clip((1.0 - alpha) * base + alpha * colored, 0, 255).astype(np.uint8)
    overlay_img = Image.fromarray(blended)

    # Compute high-attention spatial region (>= 0.5 normalized activation)
    hot_mask = hm_norm >= 0.5
    focus_ratio = float(np.mean(hot_mask))
    peak_yx = np.unravel_index(int(np.argmax(hm_norm)), hm_norm.shape)
    stats: dict[str, float | list[int]] = {
        "high_attention_area_ratio": focus_ratio,
        "peak_xy": [int(peak_yx[1]), int(peak_yx[0])],
        "mean_activation": float(np.mean(hm_norm)),
    }
    return overlay_img, stats


def pil_to_base64_png(image: Image.Image) -> str:
    """Encode a PIL image as a base64 PNG data string (without data URI prefix)."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")
