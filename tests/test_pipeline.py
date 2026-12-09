"""Unit tests for model factory, Grad-CAM localization, and VLM output parsing."""

from __future__ import annotations

import torch
from PIL import Image

from medvision_guard.configs import SUPPORTED_ARCHS, get_dataset_spec
from medvision_guard.explain import GradCAM, render_gradcam_overlay
from medvision_guard.models import build_model, set_mc_dropout_mode
from medvision_guard.vlm import parse_vlm_class_index


def test_all_backbones_and_gradcam_offline() -> None:
    x = torch.randn(1, 3, 224, 224)
    pil = Image.new("RGB", (224, 224), color=(120, 80, 90))

    for arch in SUPPORTED_ARCHS:
        model = build_model(arch=arch, num_classes=7, pretrained=False, dropout_p=0.25)
        set_mc_dropout_mode(model, enabled=True)
        out1 = model(x)
        assert out1.shape == (1, 7)

        cam = GradCAM(model, arch)
        hm, pred_cls, logits = cam.generate(x)
        assert hm.shape == (224, 224)
        assert 0.0 <= float(hm.min()) <= float(hm.max()) <= 1.0
        assert 0 <= pred_cls < 7
        assert logits.shape == (7,)

        overlay, stats = render_gradcam_overlay(pil, hm)
        assert overlay.size == (224, 224)
        assert "high_attention_area_ratio" in stats


def test_vlm_response_parser() -> None:
    spec = get_dataset_spec("dermamnist")
    assert parse_vlm_class_index('{"class_index": 4, "confidence": 0.8}', spec.class_names_en) == 4
    assert parse_vlm_class_index("The lesion is likely Melanoma.", spec.class_names_en) == 4
    assert parse_vlm_class_index("Unclear output", spec.class_names_en) is None


def test_gradcam_works_inside_no_grad_context() -> None:
    x = torch.randn(1, 3, 224, 224)
    model = build_model("convnext_tiny", num_classes=7, pretrained=False, dropout_p=0.25)
    cam = GradCAM(model, "convnext_tiny")
    with torch.no_grad():
        hm, pred_cls, _ = cam.generate(x)
    assert hm.shape == (224, 224)
    assert 0 <= pred_cls < 7
