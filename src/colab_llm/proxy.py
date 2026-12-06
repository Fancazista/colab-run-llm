"""Local HTTP/SSE keepalive proxy between cloudflared and llama-server."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
import hmac
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import queue
import threading
from typing import Any
from urllib.parse import urlsplit

from colab_llm.logging_mgr import redact_text

_SSE_STREAM_PATHS = frozenset({"/v1/chat/completions", "/v1/completions"})
_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "proxy-connection",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
        "host",
    }
)


def _is_valid_bearer(auth_header: str | None, api_key: str) -> bool:
    if not api_key:
        return True
    if not auth_header or not auth_header.startswith("Bearer "):
        return False
    token = auth_header[7:].strip()
    return hmac.compare_digest(token, api_key)


def _is_sse_stream_request(method: str, path: str, body: bytes) -> bool:
    if method.upper() != "POST":
        return False
    if urlsplit(path).path not in _SSE_STREAM_PATHS:
        return False
    if not body:
        return False
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False
    return isinstance(payload, dict) and payload.get("stream") is True


def _build_upstream_headers(
    headers: http.client.HTTPMessage,
    upstream_host: str,
    upstream_port: int,
    body_len: int | None,
) -> dict[str, str]:
    forwarded: dict[str, str] = {}
    for key, value in headers.items():
        if key.lower() in _HOP_BY_HOP_HEADERS:
            continue
        forwarded[key] = value
    forwarded["Host"] = f"{upstream_host}:{upstream_port}"
    forwarded["Connection"] = "close"
    if body_len is not None:
        forwarded["Content-Length"] = str(body_len)
    return forwarded


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class KeepaliveProxyServer:
    """Stdlib HTTP/SSE proxy that forces Connection: close and emits SSE keepalives."""

    def __init__(
        self,
        upstream_host: str = "127.0.0.1",
        upstream_port: int = 18080,
        listen_host: str = "127.0.0.1",
        listen_port: int = 18081,
        api_key: str = "",
        keepalive_interval_s: float = 15.0,
        upstream_timeout_s: float = 600.0,
        log_path: Path | None = None,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self._upstream_host = upstream_host
        self._upstream_port = upstream_port
        self._listen_host = listen_host
        self._listen_port = listen_port
        self._api_key = api_key
        self._keepalive_interval_s = keepalive_interval_s
        self._upstream_timeout_s = upstream_timeout_s
        self._log_path = Path(log_path) if log_path is not None else None
        self._on_event = on_event
        self._log_lock = threading.Lock()
        self._server: _ReusableThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def _emit_event(self, event: str, details: dict[str, Any] | None = None) -> None:
        payload_details = dict(details) if details else {}
        if self._log_path is not None:
            record = {
                "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "event": event,
                "details": payload_details,
            }
            line = redact_text(json.dumps(record, separators=(",", ":")) + "\n", [self._api_key])
            with self._log_lock:
                self._log_path.parent.mkdir(parents=True, exist_ok=True)
                with self._log_path.open("a", encoding="utf-8") as fh:
                    fh.write(line)
        if self._on_event is not None:
            self._on_event(event, payload_details)

    @property
    def port(self) -> int:
        if self._server is not None:
            return int(self._server.server_address[1])
        return self._listen_port

    def start(self) -> None:
        if self.is_alive():
            return
        proxy = self

        class ProxyHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:
                self._handle()

            def do_POST(self) -> None:
                self._handle()

            def do_PUT(self) -> None:
                self._handle()

            def do_DELETE(self) -> None:
                self._handle()

            def do_PATCH(self) -> None:
                self._handle()

            def do_HEAD(self) -> None:
                self._handle()

            def do_OPTIONS(self) -> None:
                self._handle()

            def _read_request_body(self) -> bytes:
                raw_len = self.headers.get("Content-Length")
                if not raw_len:
                    return b""
                try:
                    length = int(raw_len)
                except ValueError:
                    return b""
                return self.rfile.read(length) if length > 0 else b""

            def _send_json_error(self, status: int, message: str, err_type: str) -> None:
                payload = json.dumps({"error": {"message": message, "type": err_type}}).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(payload)
                self.wfile.flush()

            def _handle(self) -> None:
                body = self._read_request_body()
                if _is_sse_stream_request(self.command, self.path, body):
                    self._handle_sse_stream(body)
                else:
                    self._handle_transparent(body)

            def _handle_sse_stream(self, body: bytes) -> None:
                if not _is_valid_bearer(self.headers.get("Authorization"), proxy._api_key):
                    proxy._emit_event("auth_failed", {"method": self.command, "path": urlsplit(self.path).path})
                    self._send_json_error(401, "Invalid API key", "authentication_error")
                    return

                chunk_queue: queue.Queue[bytes | None | Exception] = queue.Queue()
                upstream_headers = _build_upstream_headers(
                    self.headers,
                    proxy._upstream_host,
                    proxy._upstream_port,
                    len(body),
                )

                def _fetch_upstream() -> None:
                    conn = http.client.HTTPConnection(
                        proxy._upstream_host,
                        proxy._upstream_port,
                        timeout=proxy._upstream_timeout_s,
                    )
                    try:
                        conn.request(self.command, self.path, body=body, headers=upstream_headers)
                        resp = conn.getresponse()
                        while True:
                            chunk = resp.read1(4096)
                            if not chunk:
                                break
                            chunk_queue.put(chunk)
                        chunk_queue.put(None)
                    except Exception as exc:  # noqa: BLE001
                        chunk_queue.put(exc)
                    finally:
                        conn.close()

                worker = threading.Thread(target=_fetch_upstream, daemon=True)
                worker.start()

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

                try:
                    while True:
                        try:
                            item = chunk_queue.get(timeout=proxy._keepalive_interval_s)
                        except queue.Empty:
                            proxy._emit_event("sse_keepalive", {"path": urlsplit(self.path).path})
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                            continue

                        if item is None:
                            break
                        if isinstance(item, Exception):
                            proxy._emit_event(
                                "upstream_error",
                                {"path": urlsplit(self.path).path, "error": str(item)},
                            )
                            break
                        self.wfile.write(item)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError) as exc:
                    proxy._emit_event(
                        "client_disconnect",
                        {"path": urlsplit(self.path).path, "error": type(exc).__name__},
                    )

            def _handle_transparent(self, body: bytes) -> None:
                upstream_headers = _build_upstream_headers(
                    self.headers,
                    proxy._upstream_host,
                    proxy._upstream_port,
                    len(body) if body else None,
                )
                conn = http.client.HTTPConnection(
                    proxy._upstream_host,
                    proxy._upstream_port,
                    timeout=proxy._upstream_timeout_s,
                )
                try:
                    conn.request(
                        self.command,
                        self.path,
                        body=body if body else None,
                        headers=upstream_headers,
                    )
                    resp = conn.getresponse()
                    resp_body = resp.read()
                    self.send_response(resp.status, resp.reason)
                    for key, value in resp.getheaders():
                        lower = key.lower()
                        if lower in _HOP_BY_HOP_HEADERS or lower == "content-length":
                            continue
                        self.send_header(key, value)
                    self.send_header("Content-Length", str(len(resp_body)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    if self.command != "HEAD" and resp_body:
                        self.wfile.write(resp_body)
                        self.wfile.flush()
                except (OSError, http.client.HTTPException) as exc:
                    proxy._emit_event(
                        "upstream_error",
                        {"method": self.command, "path": urlsplit(self.path).path, "error": str(exc)},
                    )
                    self._send_json_error(502, f"Upstream error: {exc}", "upstream_error")
                finally:
                    conn.close()

        self._server = _ReusableThreadingHTTPServer((self._listen_host, self._listen_port), ProxyHandler)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.2},
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def is_alive(self) -> bool:
        return bool(self._thread is not None and self._thread.is_alive())
