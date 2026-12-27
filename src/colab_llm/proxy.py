"""Local HTTP and SSE keepalive proxy between cloudflared and the inference server."""

from __future__ import annotations

import contextlib
import hmac
import http.client
import json
import queue
import select
import socket
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from colab_llm.logging_mgr import (
    MIN_EVAL_MS,
    MIN_PROMPT_MS,
    MIN_THROUGHPUT_TOKENS,
    redact_text,
)

_INCLUDE_USAGE_PATHS = frozenset({"/v1/chat/completions", "/v1/completions"})
_SSE_STREAM_PATHS = _INCLUDE_USAGE_PATHS | frozenset({"/v1/responses", "/v1/messages"})
_RESPONSES_TTFT_EVENTS = frozenset(
    {
        "response.output_text.delta",
        "response.reasoning_text.delta",
        "response.reasoning_summary_text.delta",
        "response.function_call_arguments.delta",
        "response.custom_tool_call_input.delta",
    }
)
_RESPONSES_TERMINAL_EVENTS = frozenset(
    {"response.completed", "response.incomplete", "response.failed"}
)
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


_DEFAULT_MAX_BODY_BYTES = 32 * 1024 * 1024
_DEFAULT_MAX_CONCURRENT_STREAMS = 32
_STREAM_CHUNK_BYTES = 16 * 1024


def _is_valid_bearer(auth_header: str | None, api_key: str) -> bool:
    if not api_key:
        return False
    if not auth_header or not auth_header.startswith("Bearer "):
        return False
    token = auth_header[7:].strip()
    return hmac.compare_digest(token, api_key)


def _parse_json_object(raw: bytes) -> dict[str, Any] | None:
    if not raw:
        return None
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _normalize_responses_usage(raw_usage: dict[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    in_tok = raw_usage.get("input_tokens")
    out_tok = raw_usage.get("output_tokens")
    in_details = raw_usage.get("input_tokens_details")
    if _is_int(in_tok):
        normalized["prompt_tokens"] = in_tok
    if _is_int(out_tok):
        normalized["completion_tokens"] = out_tok
    if isinstance(in_details, dict) and _is_int(in_details.get("cached_tokens")):
        normalized["prompt_tokens_details"] = {"cached_tokens": in_details["cached_tokens"]}
    return normalized


def _is_sse_stream_request(method: str, path: str, body: bytes) -> bool:
    if method.upper() != "POST":
        return False
    if urlsplit(path).path not in _SSE_STREAM_PATHS:
        return False
    payload = _parse_json_object(body)
    return payload is not None and payload.get("stream") is True


def _build_request_metric(
    *,
    endpoint: str,
    model: str | None,
    stream: bool,
    status_code: int,
    ttft_ms: float | None,
    total_duration_ms: float,
    timings: dict[str, Any] | None,
    usage: dict[str, Any] | None,
    finish_reason: str | None,
    client_disconnected: bool,
    error_preview: str | None = None,
) -> dict[str, Any]:
    t = timings or {}
    u = usage or {}
    prompt_details = u.get("prompt_tokens_details")
    if not isinstance(prompt_details, dict):
        prompt_details = {}

    cached_tokens: int | None = None
    if isinstance(t.get("cache_n"), int):
        cached_tokens = int(t["cache_n"])
    elif isinstance(prompt_details.get("cached_tokens"), int):
        cached_tokens = int(prompt_details["cached_tokens"])

    prompt_eval_tokens: int | None = None
    if isinstance(t.get("prompt_n"), int):
        prompt_eval_tokens = int(t["prompt_n"])
    elif isinstance(u.get("prompt_tokens"), int):
        p_total = int(u["prompt_tokens"])
        prompt_eval_tokens = (
            max(0, p_total - cached_tokens) if cached_tokens is not None else p_total
        )

    input_tokens_total: int | None = None
    if isinstance(t.get("prompt_n"), int):
        input_tokens_total = (cached_tokens or 0) + int(t["prompt_n"])
    elif isinstance(u.get("prompt_tokens"), int):
        input_tokens_total = int(u["prompt_tokens"])

    output_tokens: int | None = None
    if isinstance(t.get("predicted_n"), int):
        output_tokens = int(t["predicted_n"])
    elif isinstance(u.get("completion_tokens"), int):
        output_tokens = int(u["completion_tokens"])

    cache_hit_rate_pct: float | None = None
    if input_tokens_total is not None and input_tokens_total > 0 and cached_tokens is not None:
        cache_hit_rate_pct = round((cached_tokens / input_tokens_total) * 100.0, 2)

    prompt_eval_ms: float | None = (
        float(t["prompt_ms"]) if isinstance(t.get("prompt_ms"), (int, float)) else None
    )
    eval_ms: float | None = (
        float(t["predicted_ms"]) if isinstance(t.get("predicted_ms"), (int, float)) else None
    )
    if eval_ms is None and ttft_ms is not None and output_tokens is not None and output_tokens > 0:
        est = total_duration_ms - ttft_ms
        if est > 0:
            eval_ms = round(est, 3)

    prompt_timing_valid = (
        prompt_eval_tokens is not None
        and prompt_eval_tokens >= MIN_THROUGHPUT_TOKENS
        and prompt_eval_ms is not None
        and prompt_eval_ms >= MIN_PROMPT_MS
    )
    prompt_eval_tok_s: float | None = None
    if prompt_timing_valid:
        if isinstance(t.get("prompt_per_second"), (int, float)):
            prompt_eval_tok_s = round(float(t["prompt_per_second"]), 3)
        else:
            prompt_eval_tok_s = round(prompt_eval_tokens / (prompt_eval_ms / 1_000.0), 3)

    eval_timing_valid = (
        output_tokens is not None
        and output_tokens >= MIN_THROUGHPUT_TOKENS
        and eval_ms is not None
        and eval_ms >= MIN_EVAL_MS
    )
    eval_tok_s: float | None = None
    if eval_timing_valid:
        if isinstance(t.get("predicted_per_second"), (int, float)):
            eval_tok_s = round(float(t["predicted_per_second"]), 3)
        else:
            eval_tok_s = round(output_tokens / (eval_ms / 1_000.0), 3)

    return {
        "schema_version": 1,
        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "endpoint": endpoint,
        "model": model,
        "stream": stream,
        "status_code": status_code,
        "ttft_ms": round(ttft_ms, 3) if ttft_ms is not None else None,
        "total_duration_ms": round(total_duration_ms, 3),
        "cached_input_tokens": cached_tokens,
        "prompt_eval_tokens": prompt_eval_tokens,
        "input_tokens_total": input_tokens_total,
        "output_tokens": output_tokens,
        "cache_hit_rate_pct": cache_hit_rate_pct,
        "prompt_eval_ms": round(prompt_eval_ms, 3) if prompt_eval_ms is not None else None,
        "eval_ms": round(eval_ms, 3) if eval_ms is not None else None,
        "prompt_eval_tok_s": prompt_eval_tok_s,
        "eval_tok_s": eval_tok_s,
        "finish_reason": finish_reason,
        "client_disconnected": client_disconnected,
        "error_preview": error_preview,
    }


class _SseMetricsCollector:
    """Incremental line-by-line SSE telemetry extractor with optional synthetic usage stripping."""

    def __init__(self, start_monotonic: float, strip_synthetic_usage: bool = False) -> None:
        self._start_monotonic = start_monotonic
        self._strip_synthetic_usage = strip_synthetic_usage
        self._pending = b""
        self._skip_next_blank = False
        self.ttft_ms: float | None = None
        self.finish_reason: str | None = None
        self.timings: dict[str, Any] | None = None
        self.usage: dict[str, Any] | None = None

    def _inspect_line(self, line: bytes) -> bool:
        """Inspect a single SSE line. Return True if it is a synthetic usage-only chunk."""
        stripped = line.strip()
        if not stripped.startswith(b"data:"):
            return False
        payload_bytes = stripped[5:].strip()
        if not payload_bytes or payload_bytes == b"[DONE]":
            return False
        try:
            obj = json.loads(payload_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return False
        if not isinstance(obj, dict):
            return False

        if isinstance(obj.get("timings"), dict):
            self.timings = obj["timings"]
        if isinstance(obj.get("usage"), dict) and "type" not in obj:
            self.usage = obj["usage"]

        event_type = obj.get("type")
        if event_type == "message_start":
            msg = obj.get("message")
            msg_usage = msg.get("usage") if isinstance(msg, dict) else None
            if isinstance(msg_usage, dict):
                merged = dict(self.usage) if isinstance(self.usage, dict) else {}
                in_tok = msg_usage.get("input_tokens")
                cache_read = msg_usage.get("cache_read_input_tokens")
                if isinstance(in_tok, int):
                    total_prompt = in_tok + (cache_read if isinstance(cache_read, int) else 0)
                    merged["prompt_tokens"] = total_prompt
                if isinstance(cache_read, int):
                    merged["prompt_tokens_details"] = {"cached_tokens": cache_read}
                self.usage = merged
            return False
        if event_type == "content_block_delta":
            if self.ttft_ms is None:
                delta = obj.get("delta")
                if isinstance(delta, dict) and (
                    delta.get("text") or delta.get("thinking") or delta.get("partial_json")
                ):
                    self.ttft_ms = (time.monotonic() - self._start_monotonic) * 1_000.0
            return False
        if event_type == "message_delta":
            delta = obj.get("delta")
            if isinstance(delta, dict):
                sr = delta.get("stop_reason")
                if isinstance(sr, str) and sr:
                    self.finish_reason = sr
            d_usage = obj.get("usage")
            if isinstance(d_usage, dict) and isinstance(d_usage.get("output_tokens"), int):
                merged = dict(self.usage) if isinstance(self.usage, dict) else {}
                merged["completion_tokens"] = d_usage["output_tokens"]
                self.usage = merged
            return False
        if event_type in _RESPONSES_TTFT_EVENTS:
            if self.ttft_ms is None and obj.get("delta"):
                self.ttft_ms = (time.monotonic() - self._start_monotonic) * 1_000.0
            return False
        if event_type in _RESPONSES_TERMINAL_EVENTS:
            resp_obj = obj.get("response")
            if isinstance(resp_obj, dict):
                status = resp_obj.get("status")
                if isinstance(status, str) and status:
                    self.finish_reason = status
                else:
                    self.finish_reason = event_type.removeprefix("response.")
                resp_usage = resp_obj.get("usage")
                if isinstance(resp_usage, dict):
                    self.usage = _normalize_responses_usage(resp_usage)
                if self.timings is None and isinstance(resp_obj.get("timings"), dict):
                    self.timings = resp_obj["timings"]
            else:
                self.finish_reason = event_type.removeprefix("response.")
            return False

        choices = obj.get("choices")
        if isinstance(choices, list):
            if len(choices) == 0 and isinstance(obj.get("usage"), dict):
                return True
            if choices and isinstance(choices[0], dict):
                first = choices[0]
                if self.ttft_ms is None:
                    delta = first.get("delta")
                    has_delta = isinstance(delta, dict) and bool(
                        delta.get("content")
                        or delta.get("reasoning_content")
                        or delta.get("tool_calls")
                        or delta.get("function_call")
                    )
                    has_text = bool(first.get("text"))
                    if has_delta or has_text:
                        self.ttft_ms = (time.monotonic() - self._start_monotonic) * 1_000.0
                fr = first.get("finish_reason")
                if isinstance(fr, str) and fr:
                    self.finish_reason = fr
        return False

    def feed(self, chunk: bytes) -> bytes:
        """Process an incoming SSE chunk and return bytes to forward to the client."""
        data = self._pending + chunk
        lines = data.splitlines(keepends=True)
        if lines and not lines[-1].endswith((b"\n", b"\r")):
            self._pending = lines.pop()
        else:
            self._pending = b""

        if not self._strip_synthetic_usage:
            for line in lines:
                self._inspect_line(line)
            return chunk

        out_parts: list[bytes] = []
        for line in lines:
            if self._skip_next_blank and line in (b"\n", b"\r\n"):
                self._skip_next_blank = False
                continue
            self._skip_next_blank = False
            is_synthetic = self._inspect_line(line)
            if is_synthetic:
                self._skip_next_blank = True
                continue
            out_parts.append(line)
        return b"".join(out_parts)

    def flush(self) -> bytes:
        """Flush any trailing incomplete line at stream end."""
        if not self._pending:
            return b""
        rem = self._pending
        self._pending = b""
        is_synthetic = self._inspect_line(rem)
        if self._strip_synthetic_usage and is_synthetic:
            return b""
        return rem if self._strip_synthetic_usage else b""


def _is_client_socket_closed(sock: socket.socket) -> bool:
    """Return True if the client TCP socket has received EOF/FIN or been reset."""
    try:
        readable, _, _ = select.select([sock], [], [], 0)
        if not readable:
            return False
        return sock.recv(1, socket.MSG_PEEK) == b""
    except (BlockingIOError, InterruptedError):
        return False
    except OSError:
        return True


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


def _prepare_sse_upstream_request(
    body: bytes,
    endpoint: str,
    *,
    inject_include_usage: bool,
    telemetry_enabled: bool,
) -> tuple[bytes, str | None, _SseMetricsCollector | None, float]:
    if not telemetry_enabled:
        return body, None, None, 0.0
    req_payload = _parse_json_object(body)
    model = (
        req_payload.get("model")
        if isinstance(req_payload, dict) and isinstance(req_payload.get("model"), str)
        else None
    )
    upstream_body = body
    strip_synthetic_usage = False
    if inject_include_usage and endpoint in _INCLUDE_USAGE_PATHS and isinstance(req_payload, dict):
        stream_opts = req_payload.get("stream_options")
        client_requested_usage = (
            isinstance(stream_opts, dict) and stream_opts.get("include_usage") is True
        )
        if not client_requested_usage:
            patched = dict(req_payload)
            merged_opts = dict(stream_opts) if isinstance(stream_opts, dict) else {}
            merged_opts["include_usage"] = True
            patched["stream_options"] = merged_opts
            upstream_body = json.dumps(patched, separators=(",", ":")).encode("utf-8")
            strip_synthetic_usage = True
    t_start = time.monotonic()
    collector = _SseMetricsCollector(t_start, strip_synthetic_usage=strip_synthetic_usage)
    return upstream_body, model, collector, t_start


_MAX_ERROR_BODY_BYTES = 16 * 1024
_MAX_ERROR_PREVIEW_CHARS = 240


def _extract_error_preview(raw_body: bytes, *, max_chars: int = _MAX_ERROR_PREVIEW_CHARS) -> str:
    parsed = _parse_json_object(raw_body)
    msg = ""
    if parsed is not None:
        err = parsed.get("error")
        if isinstance(err, dict) and isinstance(err.get("message"), str):
            msg = err["message"]
        elif isinstance(err, str):
            msg = err
        elif isinstance(parsed.get("message"), str):
            msg = parsed["message"]
    if not msg:
        msg = raw_body.decode("utf-8", errors="replace")
    collapsed = " ".join(msg.split())
    return collapsed[:max_chars] if len(collapsed) > max_chars else collapsed


def _sse_error_frame(message: str, *, code: int | None = None) -> bytes:
    err_obj: dict[str, Any] = {"message": message, "type": "upstream_error"}
    if code is not None:
        err_obj["code"] = code
    err_payload = json.dumps({"error": err_obj}).encode("utf-8")
    return b"data: " + err_payload + b"\n\n"


def _sse_upstream_error_frame(exc: Exception) -> bytes:
    err_msg = (
        "Model server is still starting up or unreachable. Wait until Colab Cell 4 finishes."
        if isinstance(exc, ConnectionRefusedError)
        else "Upstream model server error."
    )
    return _sse_error_frame(err_msg)


def _extract_non_stream_metrics(
    resp_json: dict[str, Any], fallback_model: str | None
) -> tuple[str | None, dict[str, Any] | None, dict[str, Any] | None, str | None]:
    timings = resp_json.get("timings") if isinstance(resp_json.get("timings"), dict) else None
    raw_usage = resp_json.get("usage") if isinstance(resp_json.get("usage"), dict) else None
    usage = (
        _normalize_responses_usage(raw_usage)
        if raw_usage is not None
        and ("input_tokens" in raw_usage or "output_tokens" in raw_usage)
        and "prompt_tokens" not in raw_usage
        else raw_usage
    )
    finish_reason: str | None = None
    choices = resp_json.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        fr = choices[0].get("finish_reason")
        if isinstance(fr, str) and fr:
            finish_reason = fr
    elif resp_json.get("object") == "response" and isinstance(resp_json.get("status"), str):
        finish_reason = resp_json["status"] or None
    resp_model = (
        resp_json.get("model") if isinstance(resp_json.get("model"), str) else fallback_model
    )
    return resp_model, timings, usage, finish_reason


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    proxy: KeepaliveProxyServer


class _AbortableHTTPConnection(http.client.HTTPConnection):
    def __init__(
        self,
        host: str,
        port: int,
        timeout: float,
        abort_event: threading.Event,
    ) -> None:
        super().__init__(host, port=port, timeout=timeout)
        self._abort_event = abort_event

    def connect(self) -> None:
        if self._abort_event.is_set():
            raise OSError("Upstream request aborted before connect")
        sock = socket.create_connection((self.host, self.port), self.timeout)
        if self._abort_event.is_set():
            with contextlib.suppress(OSError):
                sock.close()
            raise OSError("Upstream request aborted during connect")
        self.sock = sock


class KeepaliveProxyServer:
    """Standard-library HTTP and SSE proxy that forces Connection: close and emits SSE keepalives."""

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
        on_request_metrics: Callable[[dict[str, Any]], None] | None = None,
        inject_include_usage: bool = True,
        max_input_tokens: int | None = None,
        chat_ui_html: bytes | None = None,
        runtime_config: dict[str, Any] | None = None,
        config_api_key: str | None = None,
        max_body_bytes: int = _DEFAULT_MAX_BODY_BYTES,
        max_concurrent_streams: int = _DEFAULT_MAX_CONCURRENT_STREAMS,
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
        self._on_request_metrics = on_request_metrics
        self._inject_include_usage = inject_include_usage
        self._max_input_tokens = max_input_tokens
        self._chat_ui_html = chat_ui_html
        self._runtime_config: dict[str, Any] | None = (
            dict(runtime_config) if runtime_config is not None else None
        )
        self._config_api_key = config_api_key
        self._max_body_bytes = max(1, int(max_body_bytes))
        self._stream_slots = threading.BoundedSemaphore(max(1, int(max_concurrent_streams)))
        self._log_lock = threading.Lock()
        self._server: _ReusableThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def set_runtime_config(self, config: dict[str, Any] | None) -> None:
        """Atomically replace the JSON payload served at GET/HEAD /v1/colab-config."""
        self._runtime_config = dict(config) if config is not None else None

    def _emit_request_metrics(self, record: dict[str, Any]) -> None:
        if self._on_request_metrics is not None:
            self._on_request_metrics(record)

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
        self._server = _ReusableThreadingHTTPServer(
            (self._listen_host, self._listen_port), _ProxyHandler
        )
        self._server.proxy = self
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


class _ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _ReusableThreadingHTTPServer

    @property
    def _proxy(self) -> KeepaliveProxyServer:
        return self.server.proxy

    def log_message(self, *args: object) -> None:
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

    def _read_request_body(self) -> bytes | None:
        transfer_encoding = self.headers.get("Transfer-Encoding", "")
        if "chunked" in transfer_encoding.lower():
            self._send_json_error(
                501, "Chunked request bodies are not supported", "invalid_request_error"
            )
            return None
        raw_len = self.headers.get("Content-Length")
        if not raw_len:
            return b""
        try:
            length = int(raw_len)
        except ValueError:
            self._send_json_error(400, "Invalid Content-Length", "invalid_request_error")
            return None
        if length < 0:
            self._send_json_error(400, "Invalid Content-Length", "invalid_request_error")
            return None
        if length > self._proxy._max_body_bytes:
            self._proxy._emit_event(
                "body_size_exceeded",
                {"path": urlsplit(self.path).path, "content_length": length},
            )
            self._send_json_error(
                413,
                f"Request body exceeds max_body_bytes ({self._proxy._max_body_bytes})",
                "invalid_request_error",
            )
            return None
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

    def _send_chat_ui(self) -> None:
        payload = self._proxy._chat_ui_html or b""
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
            "connect-src 'self'; img-src 'self' data:",
        )
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        if self.command.upper() != "HEAD":
            self.wfile.write(payload)
            self.wfile.flush()

    def _send_runtime_config(self, runtime_config: dict[str, Any]) -> None:
        expected_key = self._proxy._config_api_key or self._proxy._api_key
        if not expected_key or not _is_valid_bearer(
            self.headers.get("Authorization"), expected_key
        ):
            self._proxy._emit_event(
                "auth_failed", {"method": self.command, "path": "/v1/colab-config"}
            )
            self._send_json_error(401, "Invalid API key", "authentication_error")
            return
        payload = json.dumps(runtime_config, separators=(",", ":")).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        if self.command.upper() != "HEAD":
            self.wfile.write(payload)
            self.wfile.flush()

    def _handle(self) -> None:
        proxy = self._proxy
        endpoint = urlsplit(self.path).path
        if (
            proxy._chat_ui_html is not None
            and self.command.upper() in ("GET", "HEAD")
            and endpoint in ("/", "/chat")
        ):
            self._send_chat_ui()
            return
        runtime_config = proxy._runtime_config
        if (
            runtime_config is not None
            and self.command.upper() in ("GET", "HEAD")
            and endpoint == "/v1/colab-config"
        ):
            self._send_runtime_config(runtime_config)
            return
        body = self._read_request_body()
        if body is None:
            return
        if (
            proxy._max_input_tokens is not None
            and proxy._max_input_tokens > 0
            and self.command.upper() == "POST"
            and endpoint in _SSE_STREAM_PATHS
        ):
            estimated_tokens = len(body) // 4
            if estimated_tokens > proxy._max_input_tokens:
                proxy._emit_event(
                    "input_tokens_exceeded",
                    {
                        "path": endpoint,
                        "estimated_tokens": estimated_tokens,
                        "max_input_tokens": proxy._max_input_tokens,
                    },
                )
                self._send_json_error(
                    413,
                    "Input prompt exceeds configured max_input_tokens limit",
                    "invalid_request_error",
                )
                return
        if _is_sse_stream_request(self.command, self.path, body):
            self._handle_sse_stream(body)
        else:
            self._handle_transparent(body)

    def _handle_sse_stream(self, body: bytes) -> None:
        proxy = self._proxy
        endpoint = urlsplit(self.path).path
        if not _is_valid_bearer(self.headers.get("Authorization"), proxy._api_key):
            proxy._emit_event("auth_failed", {"method": self.command, "path": endpoint})
            self._send_json_error(401, "Invalid API key", "authentication_error")
            return
        if not proxy._stream_slots.acquire(blocking=False):
            proxy._emit_event("stream_limit_reached", {"path": endpoint})
            self._send_json_error(503, "Too many concurrent streams", "server_overloaded")
            return
        try:
            self._stream_sse_response(endpoint, body)
        finally:
            proxy._stream_slots.release()

    def _write_sse_headers(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

    def _stream_sse_response(self, endpoint: str, body: bytes) -> None:
        proxy = self._proxy
        telemetry_enabled = proxy._on_request_metrics is not None or proxy._inject_include_usage
        upstream_body, model, collector, t_start = _prepare_sse_upstream_request(
            body,
            endpoint,
            inject_include_usage=proxy._inject_include_usage,
            telemetry_enabled=telemetry_enabled,
        )
        chunk_queue: queue.Queue[bytes | int | None | Exception] = queue.Queue()
        upstream_headers = _build_upstream_headers(
            self.headers,
            proxy._upstream_host,
            proxy._upstream_port,
            len(upstream_body),
        )
        abort_event = threading.Event()
        conn = _AbortableHTTPConnection(
            proxy._upstream_host,
            proxy._upstream_port,
            timeout=proxy._upstream_timeout_s,
            abort_event=abort_event,
        )

        def _abort_upstream() -> None:
            abort_event.set()
            sock = conn.sock
            if sock is not None:
                with contextlib.suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)
            with contextlib.suppress(OSError):
                conn.close()

        def _fetch_upstream() -> None:
            if abort_event.is_set():
                return
            try:
                conn.request(self.command, self.path, body=upstream_body, headers=upstream_headers)
                resp = conn.getresponse()
                if not abort_event.is_set():
                    chunk_queue.put(resp.status)
                while not abort_event.is_set():
                    chunk = resp.read1(4096)
                    if not chunk:
                        break
                    if abort_event.is_set():
                        break
                    chunk_queue.put(chunk)
                if not abort_event.is_set():
                    chunk_queue.put(None)
            except Exception as exc:
                if not abort_event.is_set():
                    chunk_queue.put(exc)
            finally:
                with contextlib.suppress(OSError):
                    conn.close()

        worker = threading.Thread(target=_fetch_upstream, daemon=True)
        worker.start()
        self._write_sse_headers()

        client_disconnected = False
        upstream_failed = False
        upstream_status: int | None = None
        error_body = bytearray()
        error_preview: str | None = None
        next_keepalive = time.monotonic() + proxy._keepalive_interval_s
        try:
            while True:
                remaining = next_keepalive - time.monotonic()
                wait_s = max(0.01, min(0.25, remaining))
                try:
                    item = chunk_queue.get(timeout=wait_s)
                except queue.Empty:
                    if _is_client_socket_closed(self.connection):
                        raise ConnectionResetError("Client closed SSE connection") from None
                    if time.monotonic() >= next_keepalive:
                        proxy._emit_event("sse_keepalive", {"path": endpoint})
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                        next_keepalive = time.monotonic() + proxy._keepalive_interval_s
                    continue

                next_keepalive = time.monotonic() + proxy._keepalive_interval_s
                if isinstance(item, int) and not isinstance(item, bool):
                    upstream_status = item
                    continue
                if item is None:
                    if upstream_status is not None and upstream_status >= 400:
                        error_preview = _extract_error_preview(bytes(error_body)) or (
                            f"Upstream HTTP {upstream_status}"
                        )
                        self.wfile.write(_sse_error_frame(error_preview, code=upstream_status))
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    elif collector is not None:
                        tail = collector.flush()
                        if tail:
                            self.wfile.write(tail)
                            self.wfile.flush()
                    break
                if isinstance(item, Exception):
                    upstream_failed = True
                    proxy._emit_event("upstream_error", {"path": endpoint, "error": str(item)})
                    self.wfile.write(_sse_upstream_error_frame(item))
                    self.wfile.flush()
                    break
                if upstream_status is not None and upstream_status >= 400:
                    remaining_err = _MAX_ERROR_BODY_BYTES - len(error_body)
                    if remaining_err > 0:
                        error_body.extend(item[:remaining_err])
                    continue
                forwarded = collector.feed(item) if collector is not None else item
                if forwarded:
                    self.wfile.write(forwarded)
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError) as exc:
            client_disconnected = True
            proxy._emit_event("client_disconnect", {"path": endpoint, "error": type(exc).__name__})
        finally:
            _abort_upstream()
            worker.join(timeout=1.0)
            if proxy._on_request_metrics is not None and collector is not None:
                finish_reason = collector.finish_reason
                if client_disconnected:
                    finish_reason = "client_disconnect"
                elif upstream_failed:
                    finish_reason = "upstream_error"
                total_ms = (time.monotonic() - t_start) * 1_000.0
                proxy._emit_request_metrics(
                    _build_request_metric(
                        endpoint=endpoint,
                        model=model,
                        stream=True,
                        status_code=502
                        if upstream_failed
                        else (upstream_status if upstream_status is not None else 200),
                        ttft_ms=collector.ttft_ms,
                        total_duration_ms=total_ms,
                        timings=collector.timings,
                        usage=collector.usage,
                        finish_reason=finish_reason,
                        client_disconnected=client_disconnected,
                        error_preview=error_preview,
                    )
                )

    def _handle_transparent(self, body: bytes) -> None:
        proxy = self._proxy
        endpoint = urlsplit(self.path).path
        collect_metrics = (
            proxy._on_request_metrics is not None
            and self.command.upper() == "POST"
            and endpoint in _SSE_STREAM_PATHS
        )
        model: str | None = None
        t_start = 0.0
        if collect_metrics:
            req_payload = _parse_json_object(body)
            model = (
                req_payload.get("model")
                if isinstance(req_payload, dict) and isinstance(req_payload.get("model"), str)
                else None
            )
            t_start = time.monotonic()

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
            if not collect_metrics:
                self.send_response(resp.status, resp.reason)
                for key, value in resp.getheaders():
                    if key.lower() in _HOP_BY_HOP_HEADERS:
                        continue
                    self.send_header(key, value)
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                if self.command != "HEAD":
                    while chunk := resp.read1(_STREAM_CHUNK_BYTES):
                        self.wfile.write(chunk)
                    self.wfile.flush()
                return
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

            resp_model, timings, usage, finish_reason = _extract_non_stream_metrics(
                _parse_json_object(resp_body) or {}, model
            )
            proxy._emit_request_metrics(
                _build_request_metric(
                    endpoint=endpoint,
                    model=resp_model,
                    stream=False,
                    status_code=resp.status,
                    ttft_ms=None,
                    total_duration_ms=(time.monotonic() - t_start) * 1_000.0,
                    timings=timings,
                    usage=usage,
                    finish_reason=finish_reason,
                    client_disconnected=False,
                    error_preview=(
                        _extract_error_preview(resp_body) if resp.status >= 400 else None
                    ),
                )
            )
        except (OSError, http.client.HTTPException) as exc:
            proxy._emit_event(
                "upstream_error",
                {"method": self.command, "path": endpoint, "error": str(exc)},
            )
            if collect_metrics:
                proxy._emit_request_metrics(
                    _build_request_metric(
                        endpoint=endpoint,
                        model=model,
                        stream=False,
                        status_code=502,
                        ttft_ms=None,
                        total_duration_ms=(time.monotonic() - t_start) * 1_000.0,
                        timings=None,
                        usage=None,
                        finish_reason="upstream_error",
                        client_disconnected=False,
                    )
                )
            self._send_json_error(502, f"Upstream error: {exc}", "upstream_error")
        finally:
            conn.close()
