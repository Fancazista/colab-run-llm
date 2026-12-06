"""Unit tests for the local HTTP/SSE keepalive proxy."""

from __future__ import annotations

import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request

from colab_llm.proxy import KeepaliveProxyServer


class _FakeUpstreamState:
    def __init__(self) -> None:
        self.received_connections: list[str | None] = []
        self.stream_requests: int = 0
        self.delay_s: float = 0.0
        self.api_key: str = "test-secret-key"


def _start_fake_upstream(state: _FakeUpstreamState) -> tuple[ThreadingHTTPServer, threading.Thread]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            state.received_connections.append(self.headers.get("Connection"))
            if self.path == "/v1/models":
                auth = self.headers.get("Authorization")
                if auth != f"Bearer {state.api_key}":
                    payload = json.dumps({"error": "unauthorized"}).encode("utf-8")
                    self.send_response(401)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return

                payload = json.dumps({"data": [{"id": "test-model"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            state.received_connections.append(self.headers.get("Connection"))
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b""
            body = json.loads(raw.decode("utf-8")) if raw else {}

            if self.path == "/v1/chat/completions" and body.get("stream") is True:
                state.stream_requests += 1
                if state.delay_s > 0:
                    time.sleep(state.delay_s)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n')
                self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            payload = json.dumps({"id": "non-stream", "echo": body}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    return server, thread


def test_sse_stream_emits_keepalive_before_slow_upstream_chunks() -> None:
    state = _FakeUpstreamState()
    state.delay_s = 0.25
    upstream, upstream_thread = _start_fake_upstream(state)
    proxy = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        listen_host="127.0.0.1",
        listen_port=0,
        api_key=state.api_key,
        keepalive_interval_s=0.05,
    )
    proxy.start()
    try:
        assert proxy.is_alive()
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5)
        body = json.dumps({"model": "test-model", "stream": True, "messages": [{"role": "user", "content": "hi"}]})
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=body.encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {state.api_key}",
            },
        )
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        conn.close()

        assert resp.status == 200
        assert "text/event-stream" in (resp.getheader("Content-Type") or "")
        assert ": keepalive\n\n" in raw
        assert 'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n' in raw
        assert raw.index(": keepalive\n\n") < raw.index('data: {"choices":')
        assert "data: [DONE]\n\n" in raw
        assert state.received_connections == ["close"]
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=2)


def test_sse_stream_rejects_invalid_or_missing_bearer_with_401() -> None:
    state = _FakeUpstreamState()
    upstream, upstream_thread = _start_fake_upstream(state)
    proxy = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        listen_host="127.0.0.1",
        listen_port=0,
        api_key=state.api_key,
        keepalive_interval_s=0.05,
    )
    proxy.start()
    try:
        body = json.dumps({"model": "test-model", "stream": True, "messages": []}).encode("utf-8")
        for headers in (
            {"Content-Type": "application/json"},
            {"Content-Type": "application/json", "Authorization": "Bearer wrong-key"},
        ):
            req = urllib.request.Request(
                f"http://127.0.0.1:{proxy.port}/v1/chat/completions",
                data=body,
                headers=headers,
                method="POST",
            )
            try:
                urllib.request.urlopen(req, timeout=5)
                raise AssertionError("Expected HTTPError 401")
            except urllib.error.HTTPError as exc:
                assert exc.code == 401
        assert state.stream_requests == 0
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=2)


def test_non_streaming_get_models_forwards_auth_status_and_forces_connection_close() -> None:
    state = _FakeUpstreamState()
    upstream, upstream_thread = _start_fake_upstream(state)
    proxy = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        listen_host="127.0.0.1",
        listen_port=0,
        api_key=state.api_key,
        keepalive_interval_s=0.05,
    )
    proxy.start()
    try:
        # Without auth -> 401 forwarded from upstream
        req_unauth = urllib.request.Request(f"http://127.0.0.1:{proxy.port}/v1/models", method="GET")
        try:
            urllib.request.urlopen(req_unauth, timeout=5)
            raise AssertionError("Expected HTTPError 401")
        except urllib.error.HTTPError as exc:
            assert exc.code == 401

        # With valid auth -> 200 forwarded from upstream
        req_auth = urllib.request.Request(
            f"http://127.0.0.1:{proxy.port}/v1/models",
            headers={"Authorization": f"Bearer {state.api_key}"},
            method="GET",
        )
        with urllib.request.urlopen(req_auth, timeout=5) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["data"][0]["id"] == "test-model"

        assert state.received_connections == ["close", "close"]
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=2)


def test_proxy_logs_events_and_never_leaks_authorization(tmp_path: Path) -> None:
    state = _FakeUpstreamState()
    state.delay_s = 0.15
    upstream, upstream_thread = _start_fake_upstream(state)
    events: list[tuple[str, dict[str, object]]] = []
    log_file = tmp_path / "proxy.log"

    proxy = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        listen_host="127.0.0.1",
        listen_port=0,
        api_key=state.api_key,
        keepalive_interval_s=0.05,
        log_path=log_file,
        on_event=lambda name, details: events.append((name, details)),
    )
    proxy.start()
    try:
        # 1) Trigger auth_failed (401)
        body = json.dumps({"model": "test-model", "stream": True, "messages": []}).encode("utf-8")
        req_401 = urllib.request.Request(
            f"http://127.0.0.1:{proxy.port}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json", "Authorization": "Bearer wrong-secret-xyz"},
            method="POST",
        )
        try:
            urllib.request.urlopen(req_401, timeout=5)
        except urllib.error.HTTPError as exc:
            assert exc.code == 401

        # 2) Trigger sse_keepalive
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5)
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {state.api_key}"},
        )
        resp = conn.getresponse()
        _ = resp.read()
        conn.close()

        # 3) Stop upstream to trigger upstream_error (502)
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=2)

        req_502 = urllib.request.Request(f"http://127.0.0.1:{proxy.port}/v1/models", method="GET")
        try:
            urllib.request.urlopen(req_502, timeout=5)
        except urllib.error.HTTPError as exc:
            assert exc.code == 502

        event_names = [name for name, _ in events]
        assert "auth_failed" in event_names
        assert "sse_keepalive" in event_names
        assert "upstream_error" in event_names

        log_text = log_file.read_text(encoding="utf-8")
        assert state.api_key not in log_text
        assert "wrong-secret-xyz" not in log_text
        assert "Authorization" not in log_text
        parsed = [json.loads(line) for line in log_text.splitlines() if line.strip()]
        assert any(row["event"] == "auth_failed" for row in parsed)
        assert any(row["event"] == "sse_keepalive" for row in parsed)
        assert any(row["event"] == "upstream_error" for row in parsed)
    finally:
        proxy.stop()
