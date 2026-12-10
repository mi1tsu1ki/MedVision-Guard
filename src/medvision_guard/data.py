"""Dataset loading, preprocessing, and class-weight calculation for MedMNIST benchmarks."""

from __future__ import annotations

from typing import Callable

import httpx
import medmnist
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .configs import get_dataset_spec
from .paths import DATA_DIR, configure_local_caches

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

MEDMNIST_CLASSES = {
    "dermamnist": medmnist.DermaMNIST,
    "pneumoniamnist": medmnist.PneumoniaMNIST,
}

HF_MIRROR_URLS = {
    ("dermamnist", 224): "https://hf-mirror.com/datasets/convergedmachine/Enhanced-MedMNIST/resolve/main/dermamnist_224.npz",
    ("pneumoniamnist", 224): "https://hf-mirror.com/datasets/convergedmachine/Enhanced-MedMNIST/resolve/main/pneumoniamnist_224.npz",
}

OFFICIAL_SPLIT_SIZES: dict[str, tuple[int, int, int]] = {
    "dermamnist": (7007, 1003, 2005),
    "pneumoniamnist": (4708, 524, 624),
}


class MedMNISTWrapper(Dataset):
    """Wrap a MedMNIST split so images are RGB PIL images and targets are scalar ints."""

    def __init__(self, base_dataset: Dataset, transform: Callable | None = None) -> None:
        self.base_dataset = base_dataset
        self.transform = transform
        self.labels = np.asarray(base_dataset.labels).reshape(-1).astype(np.int64)

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor | Image.Image, int]:
        img, target = self.base_dataset[index]
        if not isinstance(img, Image.Image):
            img = Image.fromarray(img)
        if img.mode != "RGB":
            img = img.convert("RGB")
        label = int(np.asarray(target).reshape(-1)[0])
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def build_train_transform(dataset_name: str, image_size: int = 224) -> transforms.Compose:
    """Build clinical-safe data augmentation pipeline for training."""
    ops: list[Callable] = [
        transforms.Resize((image_size, image_size)),
        transforms.RandomAffine(degrees=12, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        transforms.ColorJitter(brightness=0.12, contrast=0.12),
    ]
    # Dermatoscopy has no anatomical left/right orientation; horizontal flip is safe.
    if dataset_name.lower() == "dermamnist":
        ops.append(transforms.RandomHorizontalFlip(p=0.5))
        ops.append(transforms.RandomVerticalFlip(p=0.2))
    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return transforms.Compose(ops)


def build_eval_transform(image_size: int = 224) -> transforms.Compose:
    """Build deterministic preprocessing pipeline for validation, test, and inference."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def ensure_medmnist_npz(dataset_name: str, image_size: int = 224) -> bool:
    """Download MedMNIST NPZ to DATA_DIR using fast mirror and normalize keys if needed."""
    suffix = "" if image_size == 28 else f"_{image_size}"
    target_path = DATA_DIR / f"{dataset_name}{suffix}.npz"

    def _is_standard_medmnist_archive(path) -> bool:
        try:
            with np.load(path) as zf:
                return "train_images" in zf.files and "val_images" in zf.files and "test_images" in zf.files
        except Exception:
            return False

    if target_path.exists() and target_path.stat().st_size > 1_000_000 and _is_standard_medmnist_archive(target_path):
        return True

    mirror_url = HF_MIRROR_URLS.get((dataset_name, image_size))
    if not mirror_url:
        return False

    tmp_path = DATA_DIR / f"{dataset_name}{suffix}.npz.part"
    try:
        if not target_path.exists() or target_path.stat().st_size <= 1_000_000:
            print(f"Downloading {target_path.name} from fast mirror: {mirror_url}", flush=True)
            with httpx.stream("GET", mirror_url, follow_redirects=True, timeout=180.0) as resp:
                resp.raise_for_status()
                with open(tmp_path, "wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                        fh.write(chunk)
            tmp_path.replace(target_path)
            print(f"Saved {target_path.name} ({target_path.stat().st_size / 1e6:.1f} MB)", flush=True)

        if not _is_standard_medmnist_archive(target_path):
            # Enhanced-MedMNIST concatenates official [train, val, test] into images/labels.
            converted = False
            split_sizes = OFFICIAL_SPLIT_SIZES.get(dataset_name)
            if split_sizes is not None:
                n_train, n_val, n_test = split_sizes
                with np.load(target_path) as packed:
                    if "images" in packed.files and "labels" in packed.files:
                        imgs = packed["images"]
                        lbls = packed["labels"]
                        if len(imgs) == (n_train + n_val + n_test):
                            print(f"Converting concatenated {target_path.name} to standard train/val/test keys...", flush=True)
                            with open(tmp_path, "wb") as out_fh:
                                np.savez(
                                    out_fh,
                                    train_images=imgs[:n_train],
                                    train_labels=lbls[:n_train],
                                    val_images=imgs[n_train : n_train + n_val],
                                    val_labels=lbls[n_train : n_train + n_val],
                                    test_images=imgs[n_train + n_val :],
                                    test_labels=lbls[n_train + n_val :],
                                )
                            converted = True
            if converted:
                tmp_path.replace(target_path)
        if _is_standard_medmnist_archive(target_path):
            return True
        if target_path.exists():
            target_path.unlink(missing_ok=True)
        return False
    except Exception as exc:
        print(f"Mirror download/conversion failed ({exc}); falling back to medmnist downloader.", flush=True)
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        if target_path.exists() and not _is_standard_medmnist_archive(target_path):
            target_path.unlink(missing_ok=True)
        return False


def load_medmnist_splits(
    dataset_name: str,
    image_size: int = 224,
) -> tuple[MedMNISTWrapper, MedMNISTWrapper, MedMNISTWrapper]:
    """Download (to D-drive DATA_DIR) and wrap train/val/test splits."""
    configure_local_caches()
    spec = get_dataset_spec(dataset_name)
    cls = MEDMNIST_CLASSES[spec.name]
    has_local = ensure_medmnist_npz(spec.name, image_size=image_size)
    need_download = not has_local

    train_base = cls(split="train", download=need_download, size=image_size, as_rgb=True, root=str(DATA_DIR))
    val_base = cls(split="val", download=need_download, size=image_size, as_rgb=True, root=str(DATA_DIR))
    test_base = cls(split="test", download=need_download, size=image_size, as_rgb=True, root=str(DATA_DIR))

    train_ds = MedMNISTWrapper(train_base, transform=build_train_transform(spec.name, image_size))
    val_ds = MedMNISTWrapper(val_base, transform=build_eval_transform(image_size))
    test_ds = MedMNISTWrapper(test_base, transform=build_eval_transform(image_size))
    return train_ds, val_ds, test_ds


def compute_class_weights(labels: np.ndarray, num_classes: int, power: float = 0.5) -> torch.Tensor:
    """Compute smoothed inverse-frequency weights w_c ~ (N / (K * N_c))^power."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    raw = (labels.size / (num_classes * counts)) ** power
    normalized = raw / raw.mean()
    return torch.tensor(normalized, dtype=torch.float32)


def build_dataloaders(
    dataset_name: str,
    batch_size: int = 64,
    num_workers: int = 0,
    image_size: int = 224,
) -> tuple[DataLoader, DataLoader, DataLoader, dict[str, object]]:
    """Build train/val/test DataLoaders and return dataset summary statistics."""
    spec = get_dataset_spec(dataset_name)
    train_ds, val_ds, test_ds = load_medmnist_splits(spec.name, image_size=image_size)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)

    train_counts = np.bincount(train_ds.labels, minlength=spec.num_classes).tolist()
    val_counts = np.bincount(val_ds.labels, minlength=spec.num_classes).tolist()
    test_counts = np.bincount(test_ds.labels, minlength=spec.num_classes).tolist()
    stats = {
        "dataset": spec.name,
        "num_classes": spec.num_classes,
        "train_size": len(train_ds),
        "val_size": len(val_ds),
        "test_size": len(test_ds),
        "train_class_counts": train_counts,
        "val_class_counts": val_counts,
        "test_class_counts": test_counts,
        "class_weights": compute_class_weights(train_ds.labels, spec.num_classes),
    }
    return train_loader, val_loader, test_loader, stats
