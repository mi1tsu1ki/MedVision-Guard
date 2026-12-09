"""Command-line interface for training, evaluating, VLM benchmarking, and serving MedVision-Guard."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import uvicorn

from .configs import SUPPORTED_ARCHS, SUPPORTED_LOSSES, DATASET_SPECS
from .paths import PROJECT_ROOT
from .train import train_and_evaluate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="medvision-guard", description="MedVision-Guard CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    train_p = sub.add_parser("train", help="Train, calibrate, and evaluate one model.")
    train_p.add_argument("--dataset", choices=sorted(DATASET_SPECS), default="dermamnist")
    train_p.add_argument("--arch", choices=SUPPORTED_ARCHS, default="convnext_tiny")
    train_p.add_argument("--loss", choices=SUPPORTED_LOSSES, default="weighted_ce")
    train_p.add_argument("--epochs", type=int, default=12)
    train_p.add_argument("--batch-size", type=int, default=64)
    train_p.add_argument("--lr", type=float, default=3e-4)
    train_p.add_argument("--dropout", type=float, default=0.25)
    train_p.add_argument("--mc-passes", type=int, default=10)
    train_p.add_argument("--seed", type=int, default=42)

    serve_p = sub.add_parser("serve", help="Start FastAPI clinical screening web server.")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8000)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "train":
        train_and_evaluate(
            dataset=args.dataset,
            arch=args.arch,
            loss_name=args.loss,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            dropout_p=args.dropout,
            mc_passes=args.mc_passes,
            seed=args.seed,
        )
        return 0

    if args.command == "serve":
        root_str = str(PROJECT_ROOT)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        uvicorn.run("app.server:app", host=args.host, port=args.port, reload=False)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
