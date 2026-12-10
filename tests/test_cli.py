"""CLI and auto-browser launch readiness tests."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import socket
import threading
import time

from fastapi import FastAPI
import uvicorn

from medvision_guard.cli import _AutoOpenServer, _resolve_browser_url, _resolve_default_lr, _wait_until_ready_and_open, build_parser


def _reserve_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_cli_serve_open_flag_parsing() -> None:
    parser = build_parser()
    default_args = parser.parse_args(["serve"])
    assert default_args.open is False
    open_args = parser.parse_args(["serve", "--host", "0.0.0.0", "--port", "8080", "--open"])
    assert open_args.host == "0.0.0.0"
    assert open_args.port == 8080
    assert open_args.open is True


def test_resolve_browser_url_normalizes_wildcards() -> None:
    assert _resolve_browser_url("127.0.0.1", 8000) == "http://127.0.0.1:8000"
    assert _resolve_browser_url("0.0.0.0", 8000) == "http://127.0.0.1:8000"
    assert _resolve_browser_url("::", 8015) == "http://[::1]:8015"
    assert _resolve_browser_url("localhost", 9000) == "http://localhost:9000"


def test_wait_until_ready_opens_only_after_server_listens() -> None:
    port = _reserve_free_port()
    target_url = f"http://127.0.0.1:{port}"
    server_started = threading.Event()
    opened_urls: list[tuple[str, bool]] = []
    opened_done = threading.Event()
    httpd_holder: list[HTTPServer] = []

    class _OkHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, format: str, *args) -> None:
            return

    def start_delayed_server() -> None:
        time.sleep(0.2)
        httpd = HTTPServer(("127.0.0.1", port), _OkHandler)
        httpd_holder.append(httpd)
        server_started.set()
        httpd.serve_forever(poll_interval=0.05)

    def fake_opener(url: str) -> bool:
        opened_urls.append((url, server_started.is_set()))
        opened_done.set()
        return True

    srv_thread = threading.Thread(target=start_delayed_server, daemon=True)
    srv_thread.start()
    try:
        result = _wait_until_ready_and_open(target_url, opener=fake_opener, timeout_seconds=5.0, poll_interval=0.05)
        assert result is True
        assert opened_done.wait(timeout=1.0)
        assert opened_urls == [(target_url, True)]
    finally:
        for httpd in httpd_holder:
            httpd.shutdown()
            httpd.server_close()


def test_wait_until_ready_respects_stop_event() -> None:
    port = _reserve_free_port()
    stop_event = threading.Event()
    stop_event.set()
    called: list[str] = []

    result = _wait_until_ready_and_open(
        f"http://127.0.0.1:{port}",
        stop_event=stop_event,
        opener=called.append,
        timeout_seconds=1.0,
    )
    assert result is False
    assert called == []


def test_auto_open_server_launches_after_uvicorn_startup(monkeypatch) -> None:
    mini_app = FastAPI()

    @mini_app.get("/")
    def root() -> dict[str, str]:
        return {"status": "ok"}

    opened_event = threading.Event()
    events: list[tuple[str, bool]] = []
    config = uvicorn.Config(mini_app, host="127.0.0.1", port=0, log_level="warning")
    server = _AutoOpenServer(config=config, open_browser=True)

    def fake_webbrowser_open(url: str) -> bool:
        events.append((url, bool(server.started)))
        opened_event.set()
        return True

    monkeypatch.setattr("medvision_guard.cli.webbrowser.open", fake_webbrowser_open)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        assert opened_event.wait(timeout=5.0)
        expected_url = f"http://127.0.0.1:{server._resolve_bound_port()}"
        assert events == [(expected_url, True)]
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


def test_cli_train_default_lr_adapts_by_arch() -> None:
    parser = build_parser()
    args = parser.parse_args(["train", "--arch", "convnext_tiny"])
    assert args.lr is None
    assert _resolve_default_lr("convnext_tiny", None) == 1.5e-4
    assert _resolve_default_lr("resnet50", None) == 3e-4
    assert _resolve_default_lr("densenet121", None) == 3e-4
    assert _resolve_default_lr("convnext_tiny", 2e-4) == 2e-4
