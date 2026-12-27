"""Unit tests for the local HTTP/SSE keepalive proxy."""

from __future__ import annotations

import http.client
import json
import socket
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from colab_llm.proxy import KeepaliveProxyServer, _AbortableHTTPConnection
from colab_llm.web_ui import render_chat_html


class _FakeUpstreamState:
    def __init__(self) -> None:
        self.received_connections: list[str | None] = []
        self.received_post_bodies: list[dict[str, object]] = []
        self.stream_requests: int = 0
        self.delay_s: float = 0.0
        self.chunk_delay_s: float = 0.0
        self.api_key: str = "test-secret-key"
        self.sse_chunks: list[bytes] | None = None
        self.non_stream_response: dict[str, object] | None = None


def _start_fake_upstream(state: _FakeUpstreamState) -> tuple[ThreadingHTTPServer, threading.Thread]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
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
            state.received_post_bodies.append(body)

            if (
                self.path in ("/v1/chat/completions", "/v1/messages", "/v1/responses")
                and body.get("stream") is True
            ):
                state.stream_requests += 1
                if state.delay_s > 0:
                    time.sleep(state.delay_s)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                chunks = (
                    state.sse_chunks
                    if state.sse_chunks is not None
                    else [
                        b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n',
                        b"data: [DONE]\n\n",
                    ]
                )
                try:
                    for chunk in chunks:
                        self.wfile.write(chunk)
                        self.wfile.flush()
                        if state.chunk_delay_s > 0:
                            time.sleep(state.chunk_delay_s)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return

            payload_obj = (
                state.non_stream_response
                if state.non_stream_response is not None
                else {"id": "non-stream", "echo": body}
            )
            payload = json.dumps(payload_obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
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
        body = json.dumps(
            {"model": "test-model", "stream": True, "messages": [{"role": "user", "content": "hi"}]}
        )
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
        req_unauth = urllib.request.Request(
            f"http://127.0.0.1:{proxy.port}/v1/models", method="GET"
        )
        try:
            urllib.request.urlopen(req_unauth, timeout=5)
            raise AssertionError("Expected HTTPError 401")
        except urllib.error.HTTPError as exc:
            assert exc.code == 401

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
        body = json.dumps({"model": "test-model", "stream": True, "messages": []}).encode("utf-8")
        req_401 = urllib.request.Request(
            f"http://127.0.0.1:{proxy.port}/v1/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer wrong-secret-xyz",
            },
            method="POST",
        )
        try:
            urllib.request.urlopen(req_401, timeout=5)
        except urllib.error.HTTPError as exc:
            assert exc.code == 401

        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5)
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {state.api_key}",
            },
        )
        resp = conn.getresponse()
        _ = resp.read()
        conn.close()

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


def test_proxy_sse_streaming_collects_timings_and_ttft() -> None:
    state = _FakeUpstreamState()
    state.delay_s = 0.03
    state.sse_chunks = [
        b'data: {"choices":[{"delta":{"reasoning_content":"secret-thought"}}]}\n\n',
        b'data: {"choices":[{"delta":{"content":"secret-answer"},"finish_reason":"stop"}]}\n\n',
        (
            b'data: {"choices":[],"usage":{"prompt_tokens":1000,"completion_tokens":50,'
            b'"prompt_tokens_details":{"cached_tokens":800}},'
            b'"timings":{"cache_n":800,"prompt_n":200,"prompt_ms":250.0,'
            b'"prompt_per_second":800.0,"predicted_n":50,"predicted_ms":1000.0,'
            b'"predicted_per_second":50.0}}\n\n'
        ),
        b"data: [DONE]\n\n",
    ]
    upstream, upstream_thread = _start_fake_upstream(state)
    collected: list[dict[str, object]] = []
    proxy = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        listen_host="127.0.0.1",
        listen_port=0,
        api_key=state.api_key,
        keepalive_interval_s=0.5,
        on_request_metrics=collected.append,
    )
    proxy.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5)
        body = json.dumps(
            {
                "model": "qwen4-35b-a3b",
                "stream": True,
                "stream_options": {"include_usage": True},
                "messages": [{"role": "user", "content": "private-user-prompt"}],
            }
        )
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
        _ = resp.read()
        conn.close()

        assert len(collected) == 1
        rec = collected[0]
        assert rec["endpoint"] == "/v1/chat/completions"
        assert rec["model"] == "qwen4-35b-a3b"
        assert rec["stream"] is True
        assert rec["status_code"] == 200
        assert isinstance(rec["ttft_ms"], float) and rec["ttft_ms"] > 0
        assert (
            isinstance(rec["total_duration_ms"], float)
            and rec["total_duration_ms"] >= rec["ttft_ms"]
        )
        assert rec["cached_input_tokens"] == 800
        assert rec["prompt_eval_tokens"] == 200
        assert rec["input_tokens_total"] == 1000
        assert rec["output_tokens"] == 50
        assert rec["cache_hit_rate_pct"] == pytest.approx(80.0, rel=1e-4)
        assert rec["prompt_eval_tok_s"] == pytest.approx(800.0, rel=1e-4)
        assert rec["eval_tok_s"] == pytest.approx(50.0, rel=1e-4)
        assert rec["finish_reason"] == "stop"
        assert rec["client_disconnected"] is False

        serialized = json.dumps(rec)
        assert "private-user-prompt" not in serialized
        assert "secret-thought" not in serialized
        assert "secret-answer" not in serialized
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=2)


def test_proxy_sse_streaming_tracks_ttft_for_tool_calls_only() -> None:
    state = _FakeUpstreamState()
    state.delay_s = 0.03
    state.sse_chunks = [
        (
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1",'
            b'"type":"function","function":{"name":"read_file","arguments":"{\\"path\\":\\""}}]}}]}\n\n'
        ),
        (
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,'
            b'"function":{"arguments":"README.md\\"}"}}]},"finish_reason":"tool_calls"}]}\n\n'
        ),
        (
            b'data: {"choices":[],"usage":{"prompt_tokens":35129,"completion_tokens":75,'
            b'"prompt_tokens_details":{"cached_tokens":35076}},'
            b'"timings":{"cache_n":35076,"prompt_n":53,"prompt_ms":601.183,'
            b'"prompt_per_second":88.16,"predicted_n":75,"predicted_ms":2164.534,'
            b'"predicted_per_second":34.187}}\n\n'
        ),
        b"data: [DONE]\n\n",
    ]
    upstream, upstream_thread = _start_fake_upstream(state)
    collected: list[dict[str, object]] = []
    proxy = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        listen_host="127.0.0.1",
        listen_port=0,
        api_key=state.api_key,
        keepalive_interval_s=0.5,
        on_request_metrics=collected.append,
    )
    proxy.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5)
        body = json.dumps(
            {
                "model": "qwen4-35b-a3b",
                "stream": True,
                "stream_options": {"include_usage": True},
                "messages": [{"role": "user", "content": "read README.md"}],
            }
        )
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
        _ = resp.read()
        conn.close()

        assert len(collected) == 1
        rec = collected[0]
        assert rec["finish_reason"] == "tool_calls"
        assert rec["output_tokens"] == 75
        assert isinstance(rec["ttft_ms"], float) and rec["ttft_ms"] > 0
        assert (
            isinstance(rec["total_duration_ms"], float)
            and rec["total_duration_ms"] >= rec["ttft_ms"]
        )
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=2)


def test_proxy_injects_and_strips_synthetic_usage_chunk() -> None:
    state = _FakeUpstreamState()
    state.sse_chunks = [
        b'data: {"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}\n\n',
        b'data: {"choices":[],"usage":{"prompt_tokens":120,"completion_tokens":20,"prompt_tokens_details":{"cached_tokens":90}}}\n\n',
        b"data: [DONE]\n\n",
    ]
    upstream, upstream_thread = _start_fake_upstream(state)
    collected: list[dict[str, object]] = []
    proxy = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        listen_host="127.0.0.1",
        listen_port=0,
        api_key=state.api_key,
        keepalive_interval_s=0.5,
        on_request_metrics=collected.append,
        inject_include_usage=True,
    )
    proxy.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5)
        body = json.dumps(
            {"model": "test-model", "stream": True, "messages": [{"role": "user", "content": "hi"}]}
        )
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

        assert state.received_post_bodies[0]["stream_options"] == {"include_usage": True}
        assert '"choices":[]' not in raw
        assert '"content":"hi"' in raw
        assert "data: [DONE]\n\n" in raw
        assert len(collected) == 1
        assert collected[0]["cached_input_tokens"] == 90
        assert collected[0]["prompt_eval_tokens"] == 30
        assert collected[0]["input_tokens_total"] == 120
        assert collected[0]["output_tokens"] == 20
        assert collected[0]["cache_hit_rate_pct"] == pytest.approx(75.0, rel=1e-4)
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=2)


def test_proxy_preserves_client_include_usage_chunk() -> None:
    state = _FakeUpstreamState()
    usage_chunk = b'data: {"choices":[],"usage":{"prompt_tokens":50,"completion_tokens":10}}\n\n'
    state.sse_chunks = [
        b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n',
        usage_chunk,
        b"data: [DONE]\n\n",
    ]
    upstream, upstream_thread = _start_fake_upstream(state)
    collected: list[dict[str, object]] = []
    proxy = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        listen_host="127.0.0.1",
        listen_port=0,
        api_key=state.api_key,
        keepalive_interval_s=0.5,
        on_request_metrics=collected.append,
        inject_include_usage=True,
    )
    proxy.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5)
        body = json.dumps(
            {
                "model": "test-model",
                "stream": True,
                "stream_options": {"include_usage": True},
                "messages": [{"role": "user", "content": "ok"}],
            }
        )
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

        assert usage_chunk.decode("utf-8") in raw
        assert "data: [DONE]\n\n" in raw
        assert len(collected) == 1
        assert collected[0]["input_tokens_total"] == 50
        assert collected[0]["output_tokens"] == 10
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=2)


def test_proxy_non_streaming_collects_metrics() -> None:
    state = _FakeUpstreamState()
    state.non_stream_response = {
        "id": "chatcmpl-1",
        "model": "qwen4-35b-a3b",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "answer"},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 500,
            "completion_tokens": 40,
            "prompt_tokens_details": {"cached_tokens": 400},
        },
        "timings": {
            "cache_n": 400,
            "prompt_n": 100,
            "prompt_ms": 200.0,
            "prompt_per_second": 500.0,
            "predicted_n": 40,
            "predicted_ms": 800.0,
            "predicted_per_second": 50.0,
        },
    }
    upstream, upstream_thread = _start_fake_upstream(state)
    collected: list[dict[str, object]] = []
    proxy = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        listen_host="127.0.0.1",
        listen_port=0,
        api_key=state.api_key,
        on_request_metrics=collected.append,
    )
    proxy.start()
    try:
        body = json.dumps(
            {
                "model": "qwen4-35b-a3b",
                "stream": False,
                "messages": [{"role": "user", "content": "q"}],
            }
        )
        req = urllib.request.Request(
            f"http://127.0.0.1:{proxy.port}/v1/chat/completions",
            data=body.encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {state.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["choices"][0]["message"]["content"] == "answer"

        assert len(collected) == 1
        rec = collected[0]
        assert rec["stream"] is False
        assert rec["status_code"] == 200
        assert rec["cached_input_tokens"] == 400
        assert rec["prompt_eval_tokens"] == 100
        assert rec["input_tokens_total"] == 500
        assert rec["output_tokens"] == 40
        assert rec["cache_hit_rate_pct"] == pytest.approx(80.0, rel=1e-4)
        assert rec["prompt_eval_tok_s"] == pytest.approx(500.0, rel=1e-4)
        assert rec["eval_tok_s"] == pytest.approx(50.0, rel=1e-4)
        assert rec["finish_reason"] == "stop"
        assert rec["client_disconnected"] is False
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=2)


def test_proxy_client_disconnect_marks_aborted() -> None:
    state = _FakeUpstreamState()
    state.chunk_delay_s = 0.05
    state.sse_chunks = [
        b'data: {"choices":[{"delta":{"content":"part1"}}]}\n\n',
        b'data: {"choices":[{"delta":{"content":"part2"}}]}\n\n',
        b'data: {"choices":[{"delta":{"content":"part3"}}]}\n\n',
        b'data: {"choices":[{"delta":{"content":"part4"}}]}\n\n',
        b"data: [DONE]\n\n",
    ]
    upstream, upstream_thread = _start_fake_upstream(state)
    collected: list[dict[str, object]] = []
    done_event = threading.Event()

    def _on_metrics(rec: dict[str, object]) -> None:
        collected.append(rec)
        done_event.set()

    proxy = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        listen_host="127.0.0.1",
        listen_port=0,
        api_key=state.api_key,
        keepalive_interval_s=0.5,
        on_request_metrics=_on_metrics,
    )
    proxy.start()
    try:
        body = json.dumps(
            {"model": "test-model", "stream": True, "messages": [{"role": "user", "content": "hi"}]}
        ).encode("utf-8")
        sock = socket.create_connection(("127.0.0.1", proxy.port), timeout=5)
        raw_req = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{proxy.port}\r\n"
            f"Authorization: Bearer {state.api_key}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode() + body
        sock.sendall(raw_req)
        _ = sock.recv(4096)
        sock.close()

        assert done_event.wait(timeout=3.0)
        assert len(collected) == 1
        rec = collected[0]
        assert rec["client_disconnected"] is True
        assert rec["finish_reason"] == "client_disconnect"
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=2)


def test_proxy_zero_overhead_when_telemetry_disabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import colab_llm.proxy as proxy_mod

    def _forbid_collector(*args: object, **kwargs: object) -> object:
        raise AssertionError("_SseMetricsCollector must not be instantiated in zero-overhead mode")

    def _forbid_metric(*args: object, **kwargs: object) -> object:
        raise AssertionError("_build_request_metric must not be called in zero-overhead mode")

    monkeypatch.setattr(proxy_mod, "_SseMetricsCollector", _forbid_collector)
    monkeypatch.setattr(proxy_mod, "_build_request_metric", _forbid_metric)

    state = _FakeUpstreamState()
    raw_chunks = [
        b"data: not-json-payload\n\n",
        b'data: {"choices":[{"delta":{"content":"fast"}}]}\n\n',
        b'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5}}\n\n',
        b"data: [DONE]\n\n",
    ]
    state.sse_chunks = raw_chunks
    state.non_stream_response = {
        "id": "fast-non-stream",
        "choices": [{"message": {"content": "ok"}}],
    }
    upstream, upstream_thread = _start_fake_upstream(state)
    proxy = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        listen_host="127.0.0.1",
        listen_port=0,
        api_key=state.api_key,
        keepalive_interval_s=0.5,
        log_path=None,
        on_event=None,
        on_request_metrics=None,
        inject_include_usage=False,
    )
    proxy.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5)
        stream_req_body = json.dumps(
            {"model": "test-model", "stream": True, "messages": [{"role": "user", "content": "hi"}]}
        ).encode("utf-8")
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=stream_req_body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {state.api_key}",
            },
        )
        resp = conn.getresponse()
        raw_out = resp.read()
        conn.close()

        assert resp.status == 200
        assert "stream_options" not in state.received_post_bodies[0]
        assert raw_out == b"".join(raw_chunks)

        non_stream_body = json.dumps(
            {
                "model": "test-model",
                "stream": False,
                "messages": [{"role": "user", "content": "hi"}],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{proxy.port}/v1/chat/completions",
            data=non_stream_body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {state.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp2:
            assert resp2.status == 200
            assert json.loads(resp2.read().decode("utf-8")) == state.non_stream_response

        assert list(tmp_path.iterdir()) == []
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=2)


def test_build_request_metric_guards_near_zero_eval_ms() -> None:
    from colab_llm.proxy import _build_request_metric

    rec = _build_request_metric(
        endpoint="/v1/chat/completions",
        model="qwen4-35b-a3b",
        stream=True,
        status_code=200,
        ttft_ms=15.0,
        total_duration_ms=15.001,
        timings={
            "prompt_n": 1,
            "prompt_ms": 0.001,
            "prompt_per_second": 1_000_000.0,
            "predicted_n": 1,
            "predicted_ms": 0.001,
            "predicted_per_second": 1_000_000.0,
        },
        usage={"prompt_tokens": 1, "completion_tokens": 1},
        finish_reason="stop",
        client_disconnected=False,
    )
    assert rec["prompt_eval_tok_s"] is None
    assert rec["eval_tok_s"] is None


def test_proxy_rejects_oversized_prompt_with_413_and_logs_event() -> None:
    state = _FakeUpstreamState()
    upstream, upstream_thread = _start_fake_upstream(state)
    events: list[tuple[str, dict[str, object]]] = []
    proxy = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        listen_host="127.0.0.1",
        listen_port=0,
        api_key=state.api_key,
        on_event=lambda name, details: events.append((name, details)),
        max_input_tokens=50,
    )
    proxy.start()
    try:
        oversized_body = json.dumps(
            {
                "model": "test-model",
                "stream": True,
                "messages": [{"role": "user", "content": "x" * 400}],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{proxy.port}/v1/chat/completions",
            data=oversized_body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {state.api_key}",
            },
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req, timeout=5)

        assert exc_info.value.code == 413
        err_payload = json.loads(exc_info.value.read().decode("utf-8"))
        assert err_payload == {
            "error": {
                "message": "Input prompt exceeds configured max_input_tokens limit",
                "type": "invalid_request_error",
            }
        }
        assert state.stream_requests == 0
        assert len(state.received_post_bodies) == 0
        assert any(name == "input_tokens_exceeded" for name, _ in events)

        small_body = json.dumps(
            {
                "model": "test-model",
                "stream": False,
                "messages": [{"role": "user", "content": "hi"}],
            }
        ).encode("utf-8")
        req_ok = urllib.request.Request(
            f"http://127.0.0.1:{proxy.port}/v1/chat/completions",
            data=small_body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {state.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req_ok, timeout=5) as resp:
            assert resp.status == 200
        assert len(state.received_post_bodies) == 1
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=2)


@pytest.mark.parametrize("with_metrics", [True, False])
def test_sse_client_disconnect_aborts_upstream_during_streaming(with_metrics: bool) -> None:
    upstream_closed = threading.Event()
    first_chunk_sent = threading.Event()

    class StreamingUpstreamHandler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 0:
                self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                for i in range(200):
                    chunk = f'data: {{"choices":[{{"delta":{{"content":"tok{i}"}}}}]}}\n\n'.encode()
                    self.wfile.write(chunk)
                    self.wfile.flush()
                    if i == 0:
                        first_chunk_sent.set()
                    time.sleep(0.05)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                upstream_closed.set()

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), StreamingUpstreamHandler)
    upstream.daemon_threads = True
    upstream_thread = threading.Thread(
        target=upstream.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    upstream_thread.start()

    metrics: list[dict[str, object]] = []
    proxy = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        listen_host="127.0.0.1",
        listen_port=0,
        api_key="test-secret-key",
        keepalive_interval_s=15.0,
        on_request_metrics=metrics.append if with_metrics else None,
        inject_include_usage=with_metrics,
    )
    proxy.start()
    try:
        body = json.dumps(
            {"model": "test-model", "stream": True, "messages": [{"role": "user", "content": "hi"}]}
        ).encode("utf-8")
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5)
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=body,
            headers={"Content-Type": "application/json", "Authorization": "Bearer test-secret-key"},
        )
        resp = conn.getresponse()
        assert resp.status == 200
        assert first_chunk_sent.wait(timeout=2.0)
        _ = resp.read1(128)
        resp.close()
        conn.close()

        assert upstream_closed.wait(timeout=1.5), (
            "Upstream connection was not aborted after client disconnect"
        )
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=2)


def test_sse_client_disconnect_aborts_upstream_during_prefill() -> None:
    import select as _select

    upstream_closed = threading.Event()
    prefill_started = threading.Event()

    class SlowPrefillUpstreamHandler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 0:
                self.rfile.read(length)
            prefill_started.set()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                readable, _, _ = _select.select([self.connection], [], [], 0.05)
                if readable:
                    try:
                        data = self.connection.recv(1, socket.MSG_PEEK)
                    except OSError:
                        data = b""
                    if not data:
                        upstream_closed.set()
                        return

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), SlowPrefillUpstreamHandler)
    upstream.daemon_threads = True
    upstream_thread = threading.Thread(
        target=upstream.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    upstream_thread.start()

    proxy = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        listen_host="127.0.0.1",
        listen_port=0,
        api_key="test-secret-key",
        keepalive_interval_s=15.0,
    )
    proxy.start()
    try:
        body = json.dumps(
            {"model": "test-model", "stream": True, "messages": [{"role": "user", "content": "hi"}]}
        ).encode("utf-8")
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5)
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=body,
            headers={"Content-Type": "application/json", "Authorization": "Bearer test-secret-key"},
        )
        assert prefill_started.wait(timeout=2.0)
        time.sleep(0.05)
        conn.close()

        assert upstream_closed.wait(timeout=1.5), (
            "Upstream prefill was not aborted after client disconnect"
        )
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=2)


def test_proxy_anthropic_messages_sse_keepalive_no_include_usage_and_metrics() -> None:
    state = _FakeUpstreamState()
    state.delay_s = 0.2
    state.sse_chunks = [
        b'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":40,"cache_read_input_tokens":10}}}\n\n',
        b'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"type":"text_delta","text":"hi"}}\n\n',
        b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":7}}\n\n',
        b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
    ]
    upstream, upstream_thread = _start_fake_upstream(state)
    collected: list[dict[str, object]] = []
    proxy = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        listen_host="127.0.0.1",
        listen_port=0,
        api_key=state.api_key,
        keepalive_interval_s=0.05,
        on_request_metrics=collected.append,
        inject_include_usage=True,
    )
    proxy.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5)
        body = json.dumps(
            {
                "model": "test-model",
                "max_tokens": 128,
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            }
        ).encode("utf-8")
        conn.request(
            "POST",
            "/v1/messages",
            body=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {state.api_key}",
            },
        )
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        conn.close()

        assert resp.status == 200
        assert ": keepalive\n\n" in raw
        assert "event: message_stop" in raw
        assert len(state.received_post_bodies) == 1
        assert "stream_options" not in state.received_post_bodies[0]
        assert len(collected) == 1
        assert collected[0]["endpoint"] == "/v1/messages"
        assert collected[0]["ttft_ms"] is not None
        assert collected[0]["input_tokens_total"] == 50
        assert collected[0]["cached_input_tokens"] == 10
        assert collected[0]["output_tokens"] == 7
        assert collected[0]["finish_reason"] == "end_turn"
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=2)


def test_proxy_anthropic_messages_rejects_unauthenticated_stream() -> None:
    state = _FakeUpstreamState()
    upstream, upstream_thread = _start_fake_upstream(state)
    proxy = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        listen_host="127.0.0.1",
        listen_port=0,
        api_key=state.api_key,
    )
    proxy.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5)
        body = json.dumps(
            {
                "model": "test-model",
                "max_tokens": 16,
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            }
        ).encode("utf-8")
        conn.request(
            "POST", "/v1/messages", body=body, headers={"Content-Type": "application/json"}
        )
        resp = conn.getresponse()
        resp.read()
        conn.close()
        assert resp.status == 401
        assert state.stream_requests == 0
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=2)


def test_proxy_serves_chat_ui_without_leaking_api_key() -> None:
    state = _FakeUpstreamState()
    upstream, upstream_thread = _start_fake_upstream(state)
    html_bytes = render_chat_html(model_id="demo/model")
    proxy = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        listen_host="127.0.0.1",
        listen_port=0,
        api_key=state.api_key,
        chat_ui_html=html_bytes,
    )
    proxy.start()
    try:
        for path in ("/", "/chat"):
            conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5)
            conn.request("GET", path)
            resp = conn.getresponse()
            body = resp.read()
            conn.close()
            assert resp.status == 200
            assert "text/html" in (resp.getheader("Content-Type") or "")
            assert resp.getheader("Cache-Control") == "no-store"
            assert resp.getheader("Referrer-Policy") == "no-referrer"
            assert resp.getheader("X-Content-Type-Options") == "nosniff"
            csp = resp.getheader("Content-Security-Policy") or ""
            assert "connect-src 'self'" in csp
            assert state.api_key.encode("utf-8") not in body
            text = body.decode("utf-8")
            assert "Samuele Lucariello" in text
            assert "https://samuele.lol" in text
            assert "https://github.com/Fancazista/colab-run-llm" in text
            assert "img.shields.io" not in text
            assert "/writing/" not in text
            assert b"demo/model" in body

        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5)
        conn.request("HEAD", "/")
        resp = conn.getresponse()
        head_body = resp.read()
        conn.close()
        assert resp.status == 200
        assert head_body == b""

        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5)
        stream_body = json.dumps(
            {"model": "demo/model", "stream": True, "messages": [{"role": "user", "content": "hi"}]}
        ).encode("utf-8")
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=stream_body,
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        resp.read()
        conn.close()
        assert resp.status == 401
        assert state.stream_requests == 0
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=2)


def test_proxy_chat_ui_disabled_passes_root_to_upstream() -> None:
    state = _FakeUpstreamState()
    upstream, upstream_thread = _start_fake_upstream(state)
    proxy = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        listen_host="127.0.0.1",
        listen_port=0,
        api_key=state.api_key,
        chat_ui_html=None,
    )
    proxy.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5)
        conn.request("GET", "/")
        resp = conn.getresponse()
        resp.read()
        conn.close()
        assert resp.status == 404
        assert len(state.received_connections) == 1
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=2)


def test_proxy_sse_emits_error_event_when_upstream_refused() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        dead_port = s.getsockname()[1]

    proxy = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=dead_port,
        listen_host="127.0.0.1",
        listen_port=0,
        api_key="test-secret-key",
        keepalive_interval_s=0.1,
    )
    proxy.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5)
        body = json.dumps(
            {"model": "demo/model", "stream": True, "messages": [{"role": "user", "content": "hi"}]}
        ).encode("utf-8")
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer test-secret-key",
            },
        )
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        conn.close()
        assert resp.status == 200
        assert "data: " in raw
        assert '"type": "upstream_error"' in raw
        assert "still starting up" in raw
    finally:
        proxy.stop()


def test_sse_client_disconnect_before_worker_request_skips_upstream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream_hits: list[str] = []
    client_disconnected = threading.Event()
    release_worker = threading.Event()
    worker_finished = threading.Event()
    worker_started = threading.Event()

    class RecordingUpstreamHandler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            return

        def do_POST(self) -> None:
            upstream_hits.append(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            if length > 0:
                self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), RecordingUpstreamHandler)
    upstream.daemon_threads = True
    upstream_thread = threading.Thread(
        target=upstream.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    upstream_thread.start()

    real_thread = threading.Thread
    captured_abort: list[threading.Event] = []
    real_conn_init = _AbortableHTTPConnection.__init__

    def _recording_init(
        self: _AbortableHTTPConnection,
        host: str,
        port: int,
        timeout: float,
        abort_event: threading.Event,
    ) -> None:
        captured_abort.append(abort_event)
        real_conn_init(self, host, port, timeout, abort_event)

    class DelayedWorkerThread(real_thread):
        def __init__(
            self,
            target: object = None,
            args: tuple[object, ...] = (),
            kwargs: dict[str, object] | None = None,
            daemon: bool | None = None,
        ) -> None:
            if callable(target) and getattr(target, "__name__", "") == "_fetch_upstream":
                fetch_fn = target

                def _delayed() -> None:
                    worker_started.set()
                    release_worker.wait(timeout=5.0)
                    try:
                        fetch_fn()
                    finally:
                        worker_finished.set()

                super().__init__(target=_delayed, daemon=daemon)
                return
            super().__init__(
                target=target if callable(target) else None,
                args=args,
                kwargs=kwargs or {},
                daemon=daemon,
            )

    monkeypatch.setattr(_AbortableHTTPConnection, "__init__", _recording_init)
    monkeypatch.setattr(threading, "Thread", DelayedWorkerThread)

    def _on_event(event: str, _details: dict[str, object]) -> None:
        if event == "client_disconnect":
            client_disconnected.set()

    proxy = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        listen_host="127.0.0.1",
        listen_port=0,
        api_key="test-secret-key",
        keepalive_interval_s=15.0,
        on_event=_on_event,
    )
    proxy.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5)
        body = json.dumps(
            {"model": "test-model", "stream": True, "messages": [{"role": "user", "content": "hi"}]}
        ).encode("utf-8")
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=body,
            headers={"Content-Type": "application/json", "Authorization": "Bearer test-secret-key"},
        )
        assert worker_started.wait(timeout=2.0)
        conn.close()
        assert client_disconnected.wait(timeout=2.0)
        assert len(captured_abort) == 1
        assert captured_abort[0].wait(timeout=2.0)
        release_worker.set()
        assert worker_finished.wait(timeout=2.0)
        assert upstream_hits == [], f"Upstream received request after abort: {upstream_hits}"
    finally:
        release_worker.set()
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=2)


def test_abortable_http_connection_closes_socket_when_aborted_during_connect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    abort_event = threading.Event()
    closed_sockets: list[object] = []

    class _FakeSocket:
        def close(self) -> None:
            closed_sockets.append(self)

    def _fake_create_connection(addr: tuple[str, int], timeout: float) -> _FakeSocket:
        abort_event.set()
        return _FakeSocket()

    monkeypatch.setattr(socket, "create_connection", _fake_create_connection)
    conn = _AbortableHTTPConnection("127.0.0.1", 18080, timeout=5.0, abort_event=abort_event)
    with pytest.raises(OSError, match="during connect"):
        conn.connect()
    assert conn.sock is None
    assert len(closed_sockets) == 1

    called_before = False

    def _should_not_be_called(addr: tuple[str, int], timeout: float) -> _FakeSocket:
        nonlocal called_before
        called_before = True
        return _FakeSocket()

    monkeypatch.setattr(socket, "create_connection", _should_not_be_called)
    with pytest.raises(OSError, match="before connect"):
        conn.connect()
    assert not called_before


def test_runtime_config_endpoint_requires_auth_and_updates_atomically() -> None:
    state = _FakeUpstreamState()
    upstream, upstream_thread = _start_fake_upstream(state)
    proxy = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        listen_port=0,
        api_key="session-key",
        runtime_config={
            "schema_version": 1,
            "model": "qwen/qwen3-32b",
            "context_window": 65536,
            "base_url": "https://old.trycloudflare.com",
        },
    )
    proxy.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5.0)
        conn.request("GET", "/v1/colab-config")
        resp = conn.getresponse()
        assert resp.status == 401
        resp.read()
        conn.close()

        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5.0)
        conn.request("GET", "/v1/colab-config", headers={"Authorization": "Bearer wrong"})
        resp = conn.getresponse()
        assert resp.status == 401
        resp.read()
        conn.close()

        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5.0)
        conn.request("GET", "/v1/colab-config", headers={"Authorization": "Bearer session-key"})
        resp = conn.getresponse()
        assert resp.status == 200
        assert resp.getheader("Cache-Control") == "no-store"
        assert resp.getheader("X-Content-Type-Options") == "nosniff"
        body = json.loads(resp.read().decode("utf-8"))
        conn.close()
        assert body["model"] == "qwen/qwen3-32b"
        assert body["base_url"] == "https://old.trycloudflare.com"
        assert "session-key" not in json.dumps(body)

        proxy.set_runtime_config(
            {
                "schema_version": 1,
                "model": "qwen/qwen3-32b",
                "context_window": 65536,
                "base_url": "https://new.trycloudflare.com",
            }
        )
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5.0)
        conn.request("HEAD", "/v1/colab-config", headers={"Authorization": "Bearer session-key"})
        resp = conn.getresponse()
        assert resp.status == 200
        assert resp.read() == b""
        conn.close()

        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5.0)
        conn.request("GET", "/v1/colab-config", headers={"Authorization": "Bearer session-key"})
        resp = conn.getresponse()
        updated = json.loads(resp.read().decode("utf-8"))
        conn.close()
        assert updated["base_url"] == "https://new.trycloudflare.com"
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=2.0)


def test_runtime_config_endpoint_prefers_config_api_key_and_fails_closed_when_empty() -> None:
    state = _FakeUpstreamState()
    upstream, upstream_thread = _start_fake_upstream(state)
    proxy_scoped = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        listen_port=0,
        api_key="session-key",
        config_api_key="config-only-key",
        runtime_config={"schema_version": 1, "model": "demo/model"},
    )
    proxy_empty = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        listen_port=0,
        api_key="",
        config_api_key=None,
        runtime_config={"schema_version": 1, "model": "demo/model"},
    )
    proxy_scoped.start()
    proxy_empty.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", proxy_scoped.port, timeout=5.0)
        conn.request("GET", "/v1/colab-config", headers={"Authorization": "Bearer session-key"})
        resp = conn.getresponse()
        assert resp.status == 401
        resp.read()
        conn.close()

        conn = http.client.HTTPConnection("127.0.0.1", proxy_scoped.port, timeout=5.0)
        conn.request("GET", "/v1/colab-config", headers={"Authorization": "Bearer config-only-key"})
        resp = conn.getresponse()
        assert resp.status == 200
        assert json.loads(resp.read().decode("utf-8"))["model"] == "demo/model"
        conn.close()

        conn = http.client.HTTPConnection("127.0.0.1", proxy_empty.port, timeout=5.0)
        conn.request("GET", "/v1/colab-config")
        resp = conn.getresponse()
        assert resp.status == 401
        resp.read()
        conn.close()
    finally:
        proxy_scoped.stop()
        proxy_empty.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=2.0)


def test_sse_auth_fails_closed_when_api_key_is_empty() -> None:
    state = _FakeUpstreamState()
    upstream, upstream_thread = _start_fake_upstream(state)
    proxy = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        listen_port=0,
        api_key="",
    )
    proxy.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5.0)
        body = json.dumps({"model": "demo", "stream": True, "messages": []}).encode("utf-8")
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=body,
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        assert resp.status == 401
        resp.read()
        conn.close()
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=2.0)


def test_proxy_rejects_oversized_invalid_and_chunked_request_bodies() -> None:
    state = _FakeUpstreamState()
    upstream, upstream_thread = _start_fake_upstream(state)
    proxy = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        listen_port=0,
        api_key="test-key",
        max_body_bytes=64,
    )
    proxy.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5.0)
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=b"x" * 100,
            headers={"Content-Type": "application/json", "Authorization": "Bearer test-key"},
        )
        resp = conn.getresponse()
        assert resp.status == 413
        resp.read()
        conn.close()

        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5.0)
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=b"5\r\nhello\r\n0\r\n\r\n",
            headers={
                "Content-Type": "application/json",
                "Transfer-Encoding": "chunked",
                "Authorization": "Bearer test-key",
            },
        )
        resp = conn.getresponse()
        assert resp.status == 501
        resp.read()
        conn.close()

        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5.0)
        conn.putrequest("POST", "/v1/chat/completions")
        conn.putheader("Content-Length", "not-a-number")
        conn.endheaders()
        resp = conn.getresponse()
        assert resp.status == 400
        resp.read()
        conn.close()
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=2.0)


def test_proxy_sse_concurrency_limit_returns_503() -> None:
    state = _FakeUpstreamState()
    state.delay_s = 0.35
    upstream, upstream_thread = _start_fake_upstream(state)
    proxy = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        listen_port=0,
        api_key=state.api_key,
        max_concurrent_streams=1,
    )
    proxy.start()
    body = json.dumps({"model": "demo", "stream": True, "messages": []}).encode("utf-8")
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {state.api_key}"}
    first_result: list[int] = []

    def run_first() -> None:
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5.0)
        conn.request("POST", "/v1/chat/completions", body=body, headers=headers)
        resp = conn.getresponse()
        first_result.append(resp.status)
        resp.read()
        conn.close()

    try:
        t = threading.Thread(target=run_first)
        t.start()
        deadline = time.monotonic() + 2.0
        while not first_result and time.monotonic() < deadline:
            time.sleep(0.02)

        conn2 = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5.0)
        conn2.request("POST", "/v1/chat/completions", body=body, headers=headers)
        resp2 = conn2.getresponse()
        assert resp2.status == 503
        resp2.read()
        conn2.close()
        t.join(timeout=5.0)
        assert first_result == [200]
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=2.0)


def test_transparent_streams_large_response_intact() -> None:
    payload = b"A" * (40 * 1024)

    class LargeHandler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            return

        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), LargeHandler)
    upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    upstream_thread.start()
    proxy = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        listen_port=0,
        api_key="test-key",
    )
    proxy.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5.0)
        conn.request("GET", "/large")
        resp = conn.getresponse()
        assert resp.status == 200
        assert resp.read() == payload
        conn.close()
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=2.0)


def test_proxy_responses_sse_keepalive_no_include_usage_and_metrics() -> None:
    state = _FakeUpstreamState()
    state.delay_s = 0.2
    state.sse_chunks = [
        b'event: response.created\ndata: {"type":"response.created","response":{"id":"resp_1","status":"in_progress"}}\n\n',
        b'event: response.reasoning_text.delta\ndata: {"type":"response.reasoning_text.delta","delta":"thinking"}\n\n',
        b'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"hello"}\n\n',
        (
            b"event: response.completed\n"
            b'data: {"type":"response.completed","response":{"id":"resp_1","object":"response",'
            b'"status":"completed","usage":{"input_tokens":120,"output_tokens":30,'
            b'"input_tokens_details":{"cached_tokens":90},"total_tokens":150}},'
            b'"timings":{"cache_n":90,"prompt_n":30,"prompt_ms":100.0,'
            b'"prompt_per_second":300.0,"predicted_n":30,"predicted_ms":600.0,'
            b'"predicted_per_second":50.0}}\n\n'
        ),
    ]
    upstream, upstream_thread = _start_fake_upstream(state)
    collected: list[dict[str, object]] = []
    proxy = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        listen_host="127.0.0.1",
        listen_port=0,
        api_key=state.api_key,
        keepalive_interval_s=0.05,
        on_request_metrics=collected.append,
        inject_include_usage=True,
    )
    proxy.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5)
        body = json.dumps(
            {
                "model": "qwen4-35b-a3b",
                "stream": True,
                "instructions": "Be terse.",
                "input": "hi",
            }
        ).encode("utf-8")
        conn.request(
            "POST",
            "/v1/responses",
            body=body,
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
        assert "event: response.completed" in raw
        assert len(state.received_post_bodies) == 1
        assert "stream_options" not in state.received_post_bodies[0]
        assert len(collected) == 1
        rec = collected[0]
        assert rec["endpoint"] == "/v1/responses"
        assert rec["model"] == "qwen4-35b-a3b"
        assert rec["stream"] is True
        assert rec["status_code"] == 200
        assert isinstance(rec["ttft_ms"], float) and rec["ttft_ms"] > 0
        assert rec["cached_input_tokens"] == 90
        assert rec["prompt_eval_tokens"] == 30
        assert rec["input_tokens_total"] == 120
        assert rec["output_tokens"] == 30
        assert rec["cache_hit_rate_pct"] == pytest.approx(75.0, rel=1e-4)
        assert rec["prompt_eval_tok_s"] == pytest.approx(300.0, rel=1e-4)
        assert rec["eval_tok_s"] == pytest.approx(50.0, rel=1e-4)
        assert rec["finish_reason"] == "completed"
        assert rec["client_disconnected"] is False
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=2)


@pytest.mark.parametrize(
    "event_name,expected_status",
    [("response.failed", "failed"), ("response.incomplete", "incomplete")],
)
def test_proxy_responses_sse_terminal_non_completed_events(
    event_name: str, expected_status: str
) -> None:
    state = _FakeUpstreamState()
    state.sse_chunks = [
        b'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"partial"}\n\n',
        (
            f"event: {event_name}\n"
            f'data: {{"type":"{event_name}","response":{{"status":"{expected_status}",'
            f'"usage":{{"input_tokens":50,"output_tokens":10}}}}}}\n\n'
        ).encode(),
    ]
    upstream, upstream_thread = _start_fake_upstream(state)
    collected: list[dict[str, object]] = []
    proxy = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        listen_host="127.0.0.1",
        listen_port=0,
        api_key=state.api_key,
        on_request_metrics=collected.append,
        inject_include_usage=True,
    )
    proxy.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5)
        body = json.dumps({"model": "test-model", "stream": True, "input": "hi"}).encode("utf-8")
        conn.request(
            "POST",
            "/v1/responses",
            body=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {state.api_key}",
            },
        )
        resp = conn.getresponse()
        _ = resp.read()
        conn.close()

        assert resp.status == 200
        assert "stream_options" not in state.received_post_bodies[0]
        assert len(collected) == 1
        assert collected[0]["finish_reason"] == expected_status
        assert collected[0]["input_tokens_total"] == 50
        assert collected[0]["output_tokens"] == 10
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=2)


def test_proxy_responses_rejects_unauth_and_empty_key() -> None:
    state = _FakeUpstreamState()
    upstream, upstream_thread = _start_fake_upstream(state)
    proxy = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        listen_host="127.0.0.1",
        listen_port=0,
        api_key=state.api_key,
    )
    proxy_empty = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        listen_host="127.0.0.1",
        listen_port=0,
        api_key="",
    )
    proxy.start()
    proxy_empty.start()
    try:
        body = json.dumps({"model": "test-model", "stream": True, "input": "hi"}).encode("utf-8")
        for target_proxy, headers in (
            (proxy, {"Content-Type": "application/json"}),
            (proxy, {"Content-Type": "application/json", "Authorization": "Bearer wrong-key"}),
            (proxy_empty, {"Content-Type": "application/json"}),
            (proxy_empty, {"Content-Type": "application/json", "Authorization": "Bearer anything"}),
        ):
            conn = http.client.HTTPConnection("127.0.0.1", target_proxy.port, timeout=5)
            conn.request("POST", "/v1/responses", body=body, headers=headers)
            resp = conn.getresponse()
            resp.read()
            conn.close()
            assert resp.status == 401
        assert state.stream_requests == 0
    finally:
        proxy.stop()
        proxy_empty.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=2)


@pytest.mark.parametrize(
    "payload,stream",
    [
        ({"model": "test-model", "stream": True, "input": "x" * 400}, True),
        (
            {
                "model": "test-model",
                "stream": True,
                "input": [{"role": "user", "content": "x" * 400}],
            },
            True,
        ),
        (
            {
                "model": "test-model",
                "stream": False,
                "instructions": "x" * 400,
                "input": "hi",
            },
            False,
        ),
    ],
)
def test_proxy_responses_max_input_tokens_413(payload: dict[str, object], stream: bool) -> None:
    state = _FakeUpstreamState()
    upstream, upstream_thread = _start_fake_upstream(state)
    events: list[tuple[str, dict[str, object]]] = []
    proxy = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        listen_host="127.0.0.1",
        listen_port=0,
        api_key=state.api_key,
        on_event=lambda name, details: events.append((name, details)),
        max_input_tokens=50,
    )
    proxy.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5)
        conn.request(
            "POST",
            "/v1/responses",
            body=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {state.api_key}",
            },
        )
        resp = conn.getresponse()
        resp.read()
        conn.close()
        assert resp.status == 413
        assert state.stream_requests == 0
        assert len(state.received_post_bodies) == 0
        assert any(
            name == "input_tokens_exceeded" and details.get("path") == "/v1/responses"
            for name, details in events
        )
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=2)


def test_proxy_responses_concurrency_limit_returns_503() -> None:
    state = _FakeUpstreamState()
    state.delay_s = 0.35
    upstream, upstream_thread = _start_fake_upstream(state)
    proxy = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        listen_port=0,
        api_key=state.api_key,
        max_concurrent_streams=1,
    )
    proxy.start()
    body = json.dumps({"model": "demo", "stream": True, "input": "hi"}).encode("utf-8")
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {state.api_key}"}
    first_result: list[int] = []

    def run_first() -> None:
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5.0)
        conn.request("POST", "/v1/responses", body=body, headers=headers)
        resp = conn.getresponse()
        first_result.append(resp.status)
        resp.read()
        conn.close()

    try:
        t = threading.Thread(target=run_first)
        t.start()
        deadline = time.monotonic() + 2.0
        while not first_result and time.monotonic() < deadline:
            time.sleep(0.02)

        conn2 = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5.0)
        conn2.request("POST", "/v1/responses", body=body, headers=headers)
        resp2 = conn2.getresponse()
        assert resp2.status == 503
        resp2.read()
        conn2.close()
        t.join(timeout=5.0)
        assert first_result == [200]
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=2.0)


def test_proxy_responses_client_disconnect_aborts_upstream() -> None:
    upstream_closed = threading.Event()
    first_chunk_sent = threading.Event()

    class StreamingUpstreamHandler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 0:
                self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                for i in range(200):
                    chunk = (
                        f"event: response.output_text.delta\n"
                        f'data: {{"type":"response.output_text.delta","delta":"tok{i}"}}\n\n'
                    ).encode()
                    self.wfile.write(chunk)
                    self.wfile.flush()
                    if i == 0:
                        first_chunk_sent.set()
                    time.sleep(0.05)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                upstream_closed.set()

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), StreamingUpstreamHandler)
    upstream.daemon_threads = True
    upstream_thread = threading.Thread(
        target=upstream.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    upstream_thread.start()

    proxy = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        listen_host="127.0.0.1",
        listen_port=0,
        api_key="test-secret-key",
        keepalive_interval_s=15.0,
    )
    proxy.start()
    try:
        body = json.dumps({"model": "test-model", "stream": True, "input": "hi"}).encode("utf-8")
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5)
        conn.request(
            "POST",
            "/v1/responses",
            body=body,
            headers={"Content-Type": "application/json", "Authorization": "Bearer test-secret-key"},
        )
        resp = conn.getresponse()
        assert resp.status == 200
        assert first_chunk_sent.wait(timeout=2.0)
        _ = resp.read1(128)
        resp.close()
        conn.close()

        assert upstream_closed.wait(timeout=1.5), (
            "Upstream /v1/responses connection was not aborted after client disconnect"
        )
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=2)


def test_proxy_responses_non_streaming_transparent_and_metrics() -> None:
    state = _FakeUpstreamState()
    state.non_stream_response = {
        "id": "resp_123",
        "object": "response",
        "model": "qwen4-35b-a3b",
        "status": "completed",
        "usage": {
            "input_tokens": 200,
            "output_tokens": 40,
            "input_tokens_details": {"cached_tokens": 150},
        },
        "timings": {
            "cache_n": 150,
            "prompt_n": 50,
            "prompt_ms": 100.0,
            "prompt_per_second": 500.0,
            "predicted_n": 40,
            "predicted_ms": 800.0,
            "predicted_per_second": 50.0,
        },
    }
    upstream, upstream_thread = _start_fake_upstream(state)
    collected: list[dict[str, object]] = []
    proxy = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        listen_host="127.0.0.1",
        listen_port=0,
        api_key=state.api_key,
        on_request_metrics=collected.append,
    )
    proxy_no_metrics = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        listen_host="127.0.0.1",
        listen_port=0,
        api_key=state.api_key,
        on_request_metrics=None,
        inject_include_usage=False,
    )
    proxy.start()
    proxy_no_metrics.start()
    try:
        body = json.dumps({"model": "qwen4-35b-a3b", "stream": False, "input": "q"}).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {state.api_key}",
        }
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5)
        conn.request("POST", "/v1/responses", body=body, headers=headers)
        resp = conn.getresponse()
        assert resp.status == 200
        assert json.loads(resp.read().decode("utf-8"))["id"] == "resp_123"
        conn.close()

        assert len(collected) == 1
        rec = collected[0]
        assert rec["endpoint"] == "/v1/responses"
        assert rec["stream"] is False
        assert rec["status_code"] == 200
        assert rec["cached_input_tokens"] == 150
        assert rec["prompt_eval_tokens"] == 50
        assert rec["input_tokens_total"] == 200
        assert rec["output_tokens"] == 40
        assert rec["cache_hit_rate_pct"] == pytest.approx(75.0, rel=1e-4)
        assert rec["finish_reason"] == "completed"

        conn2 = http.client.HTTPConnection("127.0.0.1", proxy_no_metrics.port, timeout=5)
        conn2.request("POST", "/v1/responses", body=body, headers=headers)
        resp2 = conn2.getresponse()
        assert resp2.status == 200
        assert json.loads(resp2.read().decode("utf-8")) == state.non_stream_response
        conn2.close()
        assert len(collected) == 1
    finally:
        proxy.stop()
        proxy_no_metrics.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=2)


def test_sse_metrics_record_upstream_http_400_status() -> None:
    class _BadRequestHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            payload = json.dumps({"error": {"message": "vision encoder missing"}}).encode("utf-8")
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            return

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _BadRequestHandler)
    upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    upstream_thread.start()
    collected: list[dict[str, object]] = []
    proxy = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        listen_host="127.0.0.1",
        listen_port=0,
        api_key="test-key",
        on_request_metrics=collected.append,
    )
    proxy.start()
    try:
        body = json.dumps({"model": "qwen4-35b-a3b", "stream": True, "messages": []}).encode(
            "utf-8"
        )
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=5)
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=body,
            headers={"Content-Type": "application/json", "Authorization": "Bearer test-key"},
        )
        resp = conn.getresponse()
        # Wire status stays 200 for Cloudflare SSE keepalive contract.
        assert resp.status == 200
        wire_body = resp.read().decode("utf-8")
        conn.close()

        assert "data: " in wire_body
        assert "data: [DONE]" in wire_body
        assert '"type": "upstream_error"' in wire_body
        assert '"code": 400' in wire_body

        assert len(collected) == 1
        assert collected[0]["status_code"] == 400
        assert isinstance(collected[0]["error_preview"], str)
        assert len(collected[0]["error_preview"]) > 0
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=2)
