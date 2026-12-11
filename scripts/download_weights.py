"""Download pre-trained ConvNeXt-Tiny and DenseNet121 checkpoints from GitHub Release v0.1.0."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from medvision_guard.paths import CHECKPOINTS_DIR, configure_local_caches

RELEASE_TAG = "v0.1.0"
GITHUB_RELEASE_BASE = f"https://github.com/mi1tsu1ki/MedVision-Guard/releases/download/{RELEASE_TAG}"

WEIGHT_ASSETS: tuple[dict[str, str], ...] = (
    {
        "filename": "dermamnist_convnext_tiny_weighted_ce_s42.pt",
        "sha256": "eba76356357bdc5581bcd7f08b706c9ecc3455e0aed2626d9dcfd279b1cb49f8",
        "desc": "DermaMNIST 7-class skin lesion GPU flagship (ConvNeXt-Tiny + Weighted-CE, Macro-F1 87.19%)",
        "tier": "flagship",
    },
    {
        "filename": "pneumoniamnist_convnext_tiny_weighted_ce_s42.pt",
        "sha256": "d1180318c1008de70c205a3041019e5e005a07a5adc21448b2acf471070bacbc",
        "desc": "PneumoniaMNIST chest X-ray GPU flagship (ConvNeXt-Tiny + Weighted-CE, Macro-F1 95.28%)",
        "tier": "flagship",
    },
    {
        "filename": "dermamnist_densenet121_weighted_ce_s42.pt",
        "sha256": "83892f336127ac36005d3b03f40fc54d7b67934da81f5476c5a1d35c3991c296",
        "desc": "DermaMNIST lightweight CPU/compact-VRAM adaptive model (DenseNet121, 27 MB, Macro-F1 83.01%)",
        "tier": "lightweight",
    },
)


def sha256_file(path: Path) -> str:
    """Compute lowercase hexadecimal SHA256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def download_asset(url: str, dest: Path, expected_sha256: str) -> None:
    """Stream download a checkpoint to a temp file and verify its SHA256 digest."""
    tmp_path = dest.with_suffix(".pt.tmp")
    try:
        with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length") or 0)
            downloaded = 0
            with tmp_path.open("wb") as out:
                for chunk in resp.iter_bytes(chunk_size=1024 * 512):
                    out.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = downloaded * 100.0 / total
                        print(f"\r  Downloading {dest.name}: {downloaded / 1e6:.1f}/{total / 1e6:.1f} MB ({pct:.1f}%)", end="", flush=True)
            print()
        actual = sha256_file(tmp_path)
        if actual != expected_sha256.lower():
            raise RuntimeError(f"SHA256 mismatch for {dest.name}: expected {expected_sha256}, got {actual}")
        tmp_path.replace(dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Download pre-trained MedVision-Guard checkpoints.")
    parser.add_argument(
        "--base-url",
        default=GITHUB_RELEASE_BASE,
        help=f"Base URL hosting the release files (default: {GITHUB_RELEASE_BASE})",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if valid file exists.")
    parser.add_argument("--flagship-only", action="store_true", help="Only download the two ConvNeXt-Tiny flagship models.")
    args = parser.parse_args()

    configure_local_caches()
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    base = args.base_url.rstrip("/")

    selected_assets = [a for a in WEIGHT_ASSETS if not (args.flagship_only and a["tier"] != "flagship")]
    for asset in selected_assets:
        dest = CHECKPOINTS_DIR / asset["filename"]
        expected = asset["sha256"].lower()
        if dest.exists() and not args.force and sha256_file(dest) == expected:
            print(f"[SKIP] {dest.name} already exists and SHA256 matches.")
            continue
        url = f"{base}/{asset['filename']}"
        print(f"[GET ] {asset['desc']}")
        download_asset(url, dest, expected)
        print(f"[OK  ] Saved to {dest}")

    print("\nAll flagship checkpoints are ready. Run `python -m medvision_guard.cli serve` to launch Web UI.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
