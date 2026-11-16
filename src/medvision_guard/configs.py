"""Dataset metadata, clinical labels, and model registry."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetSpec:
    """Metadata describing a supported medical imaging benchmark."""

    name: str
    display_name_zh: str
    display_name_en: str
    modality_zh: str
    num_classes: int
    class_names_en: tuple[str, ...]
    class_names_zh: tuple[str, ...]
    high_risk_indices: tuple[int, ...]
    description_zh: str


DATASET_SPECS: dict[str, DatasetSpec] = {
    "dermamnist": DatasetSpec(
        name="dermamnist",
        display_name_zh="皮肤镜病变七分类 (DermaMNIST / HAM10000)",
        display_name_en="Dermatoscopy Skin Lesion (DermaMNIST)",
        modality_zh="皮肤镜彩色影像 (RGB Dermoscopy)",
        num_classes=7,
        class_names_en=(
            "Actinic keratoses and intraepithelial carcinoma",
            "Basal cell carcinoma",
            "Benign keratosis-like lesions",
            "Dermatofibroma",
            "Melanoma",
            "Melanocytic nevi",
            "Vascular lesions",
        ),
        class_names_zh=(
            "光化性角化病/上皮内癌 (AKIEC)",
            "基底细胞癌 (BCC)",
            "良性角化病样病变 (BKL)",
            "皮肤纤维瘤 (DF)",
            "恶性黑色素瘤 (MEL)",
            "黑素细胞痣 (NV)",
            "血管病变 (VASC)",
        ),
        high_risk_indices=(0, 1, 4),
        description_zh="源自 HAM10000 的临床皮肤镜多分类长尾基准（10,015 张），含黑色素瘤等高危恶性类别。",
    ),
    "pneumoniamnist": DatasetSpec(
        name="pneumoniamnist",
        display_name_zh="胸部 X 光肺炎筛查 (PneumoniaMNIST)",
        display_name_en="Pediatric Chest X-Ray Pneumonia (PneumoniaMNIST)",
        modality_zh="胸部 X 光正位片 (Chest Radiograph)",
        num_classes=2,
        class_names_en=("Normal", "Pneumonia"),
        class_names_zh=("正常肺野 (Normal)", "肺炎影像表现 (Pneumonia)"),
        high_risk_indices=(1,),
        description_zh="源自 Kermany 临床儿科胸片数据集（5,856 张），用于辅助筛查正常与肺炎渗出征象。",
    ),
}

SUPPORTED_ARCHS: tuple[str, ...] = ("resnet50", "densenet121", "convnext_tiny")
SUPPORTED_LOSSES: tuple[str, ...] = ("ce", "weighted_ce", "focal")


def get_dataset_spec(dataset_name: str) -> DatasetSpec:
    """Look up a validated dataset specification by lowercase name."""
    key = dataset_name.lower().strip()
    if key not in DATASET_SPECS:
        supported = ", ".join(sorted(DATASET_SPECS))
        raise ValueError(f"Unsupported dataset '{dataset_name}'. Choose from: {supported}")
    return DATASET_SPECS[key]
