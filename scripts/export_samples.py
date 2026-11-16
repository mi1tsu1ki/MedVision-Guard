"""Export stratified real MedMNIST test samples for Web UI demonstration."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medvision_guard.configs import DATASET_SPECS, get_dataset_spec
from medvision_guard.data import load_medmnist_splits
from medvision_guard.paths import SAMPLES_DIR, configure_local_caches


def export_curated_samples(per_class: int = 2, seed: int = 42) -> list[dict[str, object]]:
    configure_local_caches()
    rng = np.random.default_rng(seed)
    manifest: list[dict[str, object]] = []

    for dataset_name in DATASET_SPECS:
        spec = get_dataset_spec(dataset_name)
        _, _, test_ds = load_medmnist_splits(dataset_name, image_size=224)
        labels = test_ds.labels

        for cls_idx in range(spec.num_classes):
            indices = np.where(labels == cls_idx)[0]
            chosen = rng.choice(indices, size=min(per_class, len(indices)), replace=False)
            for rank, idx in enumerate(chosen, start=1):
                pil_img, _ = test_ds.base_dataset[int(idx)]
                if not isinstance(pil_img, Image.Image):
                    pil_img = Image.fromarray(pil_img)
                pil_img = pil_img.convert("RGB")
                sample_id = f"{dataset_name}_c{cls_idx}_{rank}"
                filename = f"{sample_id}.png"
                pil_img.save(SAMPLES_DIR / filename)
                manifest.append(
                    {
                        "id": sample_id,
                        "dataset": dataset_name,
                        "filename": filename,
                        "test_index": int(idx),
                        "true_label": int(cls_idx),
                        "label_zh": spec.class_names_zh[cls_idx],
                        "label_en": spec.class_names_en[cls_idx],
                        "is_high_risk": cls_idx in spec.high_risk_indices,
                    }
                )

    (SAMPLES_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Exported {len(manifest)} curated test samples to {SAMPLES_DIR}")
    return manifest


if __name__ == "__main__":
    export_curated_samples()
