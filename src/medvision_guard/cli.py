"""Command-line interface for training, evaluating, VLM benchmarking, and serving MedVision-Guard."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import socket
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.request
import webbrowser

import uvicorn

from .configs import SUPPORTED_ARCHS, SUPPORTED_LOSSES, DATASET_SPECS
from .paths import PROJECT_ROOT, configure_local_caches


def _resolve_browser_url(host: str, port: int) -> str:
    """Convert wildcard bind hosts into a loopback URL that browsers can open."""
    cleaned = host.strip()
    if cleaned in {"", "0.0.0.0"}:
        target = "127.0.0.1"
    elif cleaned in {"::", "[::]"}:
        target = "[::1]"
    elif ":" in cleaned and not cleaned.startswith("["):
        target = f"[{cleaned}]"
    else:
        target = cleaned
    return f"http://{target}:{port}"


def _wait_until_ready_and_open(
    url: str,
    stop_event: threading.Event | None = None,
    opener: Callable[[str], Any] | None = None,
    timeout_seconds: float = 15.0,
    poll_interval: float = 0.1,
) -> bool:
    """Poll the local HTTP server (bypassing system proxies) and open browser once ready."""
    launch = opener if opener is not None else webbrowser.open
    probe_url = f"{url.rstrip('/')}/"
    http_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout_seconds

    while time.monotonic() < deadline:
        if stop_event is not None and stop_event.is_set():
            return False
        try:
            req = urllib.request.Request(probe_url, method="GET")
            with http_opener.open(req, timeout=0.6) as resp:
                if resp.status < 500:
                    launch(url)
                    return True
        except urllib.error.HTTPError as exc:
            if exc.code < 500:
                launch(url)
                return True
        except (urllib.error.URLError, OSError, TimeoutError):
            pass

        if stop_event is not None:
            if stop_event.wait(poll_interval):
                return False
        else:
            time.sleep(poll_interval)
    return False


class _AutoOpenServer(uvicorn.Server):
    """Uvicorn server that launches the browser only after socket bind and HTTP readiness."""

    def __init__(self, config: uvicorn.Config, open_browser: bool = False) -> None:
        super().__init__(config)
        self._open_browser = open_browser
        self._stop_open_event = threading.Event()

    def _resolve_bound_port(self) -> int:
        for srv in getattr(self, "servers", []) or []:
            for sock in getattr(srv, "sockets", None) or []:
                try:
                    return int(sock.getsockname()[1])
                except (OSError, IndexError, ValueError):
                    continue
        return int(self.config.port)

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await super().startup(sockets=sockets)
        if self._open_browser and self.started:
            url = _resolve_browser_url(self.config.host, self._resolve_bound_port())
            thread = threading.Thread(
                target=_wait_until_ready_and_open,
                args=(url, self._stop_open_event),
                name="medvision-auto-open",
                daemon=True,
            )
            thread.start()

    async def shutdown(self, sockets: list[socket.socket] | None = None) -> None:
        self._stop_open_event.set()
        await super().shutdown(sockets=sockets)


def _resolve_default_lr(arch: str, lr: float | None) -> float:
    """Match paper/experiment-suite defaults when --lr is omitted (1.5e-4 for ConvNeXt-Tiny, 3e-4 otherwise)."""
    if lr is not None:
        return float(lr)
    return 1.5e-4 if arch.lower().strip() == "convnext_tiny" else 3e-4


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="medvision-guard", description="MedVision-Guard CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    train_p = sub.add_parser("train", help="Train, calibrate, and evaluate one model.")
    train_p.add_argument("--dataset", choices=sorted(DATASET_SPECS), default="dermamnist")
    train_p.add_argument("--arch", choices=SUPPORTED_ARCHS, default="convnext_tiny")
    train_p.add_argument("--loss", choices=SUPPORTED_LOSSES, default="weighted_ce")
    train_p.add_argument("--epochs", type=int, default=12)
    train_p.add_argument("--batch-size", type=int, default=64)
    train_p.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Initial learning rate (defaults to 1.5e-4 for convnext_tiny, 3e-4 otherwise).",
    )
    train_p.add_argument("--dropout", type=float, default=0.25)
    train_p.add_argument("--mc-passes", type=int, default=10)
    train_p.add_argument("--seed", type=int, default=42)

    serve_p = sub.add_parser("serve", help="Start FastAPI clinical screening web server.")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8000)
    serve_p.add_argument(
        "--open",
        action="store_true",
        help="Automatically open the web UI in your browser after the server is ready.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "train":
        configure_local_caches()
        from .train import train_and_evaluate

        train_and_evaluate(
            dataset=args.dataset,
            arch=args.arch,
            loss_name=args.loss,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=_resolve_default_lr(args.arch, args.lr),
            dropout_p=args.dropout,
            mc_passes=args.mc_passes,
            seed=args.seed,
        )
        return 0

    if args.command == "serve":
        configure_local_caches()
        root_str = str(PROJECT_ROOT)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        config = uvicorn.Config("app.server:app", host=args.host, port=args.port, reload=False)
        config.load_app()
        server = _AutoOpenServer(config=config, open_browser=args.open)
        try:
            server.run()
        except KeyboardInterrupt:
            pass
        return 0 if server.started else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
