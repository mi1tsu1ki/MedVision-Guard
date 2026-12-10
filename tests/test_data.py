"""Unit tests for mirror NPZ conversion and corrupted-archive cleanup in data.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from medvision_guard import data


def test_ensure_medmnist_npz_converts_pneumoniamnist(tmp_path: Path, monkeypatch) -> None:
    archive_path = tmp_path / "pneumoniamnist_224.npz"
    # Create > 1 MB uncompressed concatenated archive (4708 + 524 + 624 = 5856 samples).
    images = np.zeros((5856, 16, 16), dtype=np.uint8)
    labels = np.zeros((5856, 1), dtype=np.uint8)
    labels[4708:] = 1
    np.savez(archive_path, images=images, labels=labels)
    assert archive_path.stat().st_size > 1_000_000

    monkeypatch.setattr(data, "DATA_DIR", tmp_path)
    ok = data.ensure_medmnist_npz("pneumoniamnist", image_size=224)
    assert ok is True

    with np.load(archive_path) as zf:
        assert "train_images" in zf.files
        assert "val_images" in zf.files
        assert "test_images" in zf.files
        assert len(zf["train_images"]) == 4708
        assert len(zf["val_images"]) == 524
        assert len(zf["test_images"]) == 624


def test_ensure_medmnist_npz_unlinks_invalid_archive(tmp_path: Path, monkeypatch) -> None:
    archive_path = tmp_path / "pneumoniamnist_224.npz"
    np.savez(archive_path, unexpected=np.zeros((1_100_000,), dtype=np.uint8))
    assert archive_path.stat().st_size > 1_000_000

    monkeypatch.setattr(data, "DATA_DIR", tmp_path)
    monkeypatch.setattr(data, "HF_MIRROR_URLS", {("pneumoniamnist", 224): "http://127.0.0.1:9/invalid.npz"})

    ok = data.ensure_medmnist_npz("pneumoniamnist", image_size=224)
    assert ok is False
    assert not archive_path.exists()
