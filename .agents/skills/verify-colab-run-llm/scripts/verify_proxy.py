#!/usr/bin/env python3
"""Isolated local verification harness for KeepaliveProxyServer."""

from __future__ import annotations

import argparse
import http.client
import json
import secrets
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "src"))

from colab_llm.proxy import KeepaliveProxyServer  # noqa: E402
from colab_llm.web_ui import render_chat_html  # noqa: E402


class _StubUpstreamHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    sse_delay_s = 0.6
    last_messages_body: dict[str, Any] | None = None
    last_responses_body: dict[str, Any] | None = None

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:
        if self.path.startswith("/health"):
            self._send_json(200, {"status": "ok"})
            return
        if self.path.startswith("/v1/models"):
            self._send_json(200, {"object": "list", "data": [{"id": "stub-model"}]})
            return
        if self.path.startswith("/large"):
            payload = b"A" * (40 * 1024)
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        self._send_json(404, {"error": {"message": "not found"}})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or "0")
        raw_body = self.rfile.read(length) if length > 0 else b""
        if self.path.startswith("/v1/responses"):
            try:
                _StubUpstreamHandler.last_responses_body = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                _StubUpstreamHandler.last_responses_body = None
            time.sleep(self.sse_delay_s)
            body = (
                b'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"hi"}\n\n'
                b'event: response.completed\ndata: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":5,"output_tokens":1}}}\n\n'
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
            return
        if self.path.startswith("/v1/messages"):
            try:
                _StubUpstreamHandler.last_messages_body = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                _StubUpstreamHandler.last_messages_body = None
            time.sleep(self.sse_delay_s)
            body = (
                b'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"type":"text_delta","text":"hi"}}\n\n'
                b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
            return
        if self.path.startswith("/v1/chat/completions"):
            time.sleep(self.sse_delay_s)
            body = (
                b'data: {"id":"stub-1","choices":[{"delta":{"content":"hello"}}]}\n\n'
                b"data: [DONE]\n\n"
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
            return
        self._send_json(404, {"error": {"message": "not found"}})

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)


def _request(
    port: int,
    method: str,
    path: str,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
    timeout: float = 10.0,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        data = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, data
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify KeepaliveProxyServer locally.")
    parser.add_argument(
        "--evidence-dir",
        required=True,
        type=Path,
        help="Directory to write report.json and proxy-events.jsonl",
    )
    parser.add_argument(
        "--keepalive-interval-s",
        type=float,
        default=0.15,
        help="Keepalive comment interval in seconds (default: 0.15)",
    )
    parser.add_argument(
        "--sse-delay-s",
        type=float,
        default=0.55,
        help="Stub upstream prefill delay in seconds (default: 0.55)",
    )
    parser.add_argument(
        "--max-input-tokens",
        type=int,
        default=64,
        help="Proxy max_input_tokens guard for 413 test (default: 64)",
    )
    args = parser.parse_args(argv)

    evidence_dir: Path = args.evidence_dir
    evidence_dir.mkdir(parents=True, exist_ok=True)
    log_path = evidence_dir / "proxy-events.jsonl"
    report_path = evidence_dir / "report.json"

    _StubUpstreamHandler.sse_delay_s = args.sse_delay_s
    _StubUpstreamHandler.last_messages_body = None
    _StubUpstreamHandler.last_responses_body = None
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _StubUpstreamHandler)
    upstream_port = int(upstream.server_address[1])
    upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    upstream_thread.start()

    api_key = f"verify-{secrets.token_urlsafe(18)}"
    config_api_key = f"verify-cfg-{secrets.token_urlsafe(18)}"
    proxy = KeepaliveProxyServer(
        upstream_host="127.0.0.1",
        upstream_port=upstream_port,
        listen_host="127.0.0.1",
        listen_port=0,
        api_key=api_key,
        config_api_key=config_api_key,
        keepalive_interval_s=args.keepalive_interval_s,
        log_path=log_path,
        on_request_metrics=None,
        inject_include_usage=False,
        max_input_tokens=args.max_input_tokens,
        chat_ui_html=render_chat_html(model_id="stub-model"),
        runtime_config={
            "schema_version": 1,
            "model": "stub-model",
            "base_url": "https://old.example.com",
        },
    )

    report: dict[str, Any] = {
        "upstream_port": upstream_port,
        "proxy_port": None,
        "api_key_redacted": "REDACTED",
        "doctor": {},
        "checks": {},
        "passed": False,
    }

    try:
        proxy.start()
        report["proxy_port"] = proxy.port

        up_status, _, up_body = _request(upstream_port, "GET", "/health")
        doctor_ok = up_status == 200 and proxy.is_alive()
        report["doctor"] = {
            "upstream_health_status": up_status,
            "upstream_health_body": up_body.decode("utf-8", errors="replace"),
            "proxy_alive": proxy.is_alive(),
            "ok": doctor_ok,
        }
        if not doctor_ok:
            raise RuntimeError("Doctor check failed")

        sse_body = json.dumps(
            {
                "model": "stub-model",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            }
        ).encode("utf-8")
        unauth_sse_headers = {
            "Content-Type": "application/json",
            "Content-Length": str(len(sse_body)),
        }
        status_401, _, _ = _request(
            proxy.port,
            "POST",
            "/v1/chat/completions",
            headers=unauth_sse_headers,
            body=sse_body,
        )
        report["checks"]["auth_unauthenticated_sse"] = {
            "status": status_401,
            "ok": status_401 == 401,
        }

        auth_headers = {"Authorization": f"Bearer {api_key}"}
        status_200, _, body_200 = _request(proxy.port, "GET", "/v1/models", headers=auth_headers)
        models_payload = json.loads(body_200.decode("utf-8"))
        report["checks"]["transparent_models"] = {
            "status": status_200,
            "model_ids": [m.get("id") for m in models_payload.get("data", [])],
            "ok": status_200 == 200
            and models_payload.get("data", [{}])[0].get("id") == "stub-model",
        }

        sse_headers = {
            **auth_headers,
            "Content-Type": "application/json",
            "Content-Length": str(len(sse_body)),
        }
        sse_status, sse_resp_headers, sse_raw = _request(
            proxy.port, "POST", "/v1/chat/completions", headers=sse_headers, body=sse_body
        )
        sse_text = sse_raw.decode("utf-8", errors="replace")
        keepalive_count = sse_text.count(": keepalive")
        has_done = "data: [DONE]" in sse_text
        content_type = sse_resp_headers.get("content-type", "")
        report["checks"]["sse_keepalive"] = {
            "status": sse_status,
            "content_type": content_type,
            "keepalive_count": keepalive_count,
            "has_done": has_done,
            "ok": (
                sse_status == 200
                and "text/event-stream" in content_type
                and keepalive_count >= 1
                and has_done
            ),
        }

        resp_body_req = json.dumps(
            {
                "model": "stub-model",
                "stream": True,
                "input": "hi",
            }
        ).encode("utf-8")
        resp_unauth_status, _, _ = _request(
            proxy.port,
            "POST",
            "/v1/responses",
            headers={
                "Content-Type": "application/json",
                "Content-Length": str(len(resp_body_req)),
            },
            body=resp_body_req,
        )
        resp_status, resp_sse_headers, resp_raw = _request(
            proxy.port,
            "POST",
            "/v1/responses",
            headers={
                **auth_headers,
                "Content-Type": "application/json",
                "Content-Length": str(len(resp_body_req)),
            },
            body=resp_body_req,
        )
        resp_text = resp_raw.decode("utf-8", errors="replace")
        resp_stream_options_absent = (
            isinstance(_StubUpstreamHandler.last_responses_body, dict)
            and "stream_options" not in _StubUpstreamHandler.last_responses_body
        )
        report["checks"]["responses_sse"] = {
            "unauth_status": resp_unauth_status,
            "status": resp_status,
            "content_type": resp_sse_headers.get("content-type", ""),
            "keepalive_count": resp_text.count(": keepalive"),
            "has_response_completed": "event: response.completed" in resp_text,
            "stream_options_absent": resp_stream_options_absent,
            "ok": (
                resp_unauth_status == 401
                and resp_status == 200
                and "text/event-stream" in resp_sse_headers.get("content-type", "")
                and resp_text.count(": keepalive") >= 1
                and "event: response.completed" in resp_text
                and resp_stream_options_absent
            ),
        }

        msg_body = json.dumps(
            {
                "model": "stub-model",
                "max_tokens": 32,
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            }
        ).encode("utf-8")
        msg_unauth_status, _, _ = _request(
            proxy.port,
            "POST",
            "/v1/messages",
            headers={"Content-Type": "application/json", "Content-Length": str(len(msg_body))},
            body=msg_body,
        )
        msg_status, msg_resp_headers, msg_raw = _request(
            proxy.port,
            "POST",
            "/v1/messages",
            headers={
                **auth_headers,
                "Content-Type": "application/json",
                "Content-Length": str(len(msg_body)),
            },
            body=msg_body,
        )
        msg_text = msg_raw.decode("utf-8", errors="replace")
        stream_options_absent = (
            isinstance(_StubUpstreamHandler.last_messages_body, dict)
            and "stream_options" not in _StubUpstreamHandler.last_messages_body
        )
        report["checks"]["anthropic_messages_sse"] = {
            "unauth_status": msg_unauth_status,
            "status": msg_status,
            "content_type": msg_resp_headers.get("content-type", ""),
            "keepalive_count": msg_text.count(": keepalive"),
            "has_message_stop": "event: message_stop" in msg_text,
            "stream_options_absent": stream_options_absent,
            "ok": (
                msg_unauth_status == 401
                and msg_status == 200
                and "text/event-stream" in msg_resp_headers.get("content-type", "")
                and msg_text.count(": keepalive") >= 1
                and "event: message_stop" in msg_text
                and stream_options_absent
            ),
        }

        cfg_unauth_status, _, _ = _request(proxy.port, "GET", "/v1/colab-config")
        cfg_wrong_status, _, _ = _request(
            proxy.port, "GET", "/v1/colab-config", headers=auth_headers
        )
        cfg_headers = {"Authorization": f"Bearer {config_api_key}"}
        cfg_ok_status, cfg_resp_headers, cfg_raw = _request(
            proxy.port, "GET", "/v1/colab-config", headers=cfg_headers
        )
        cfg_body_text = cfg_raw.decode("utf-8", errors="replace")
        cfg_payload = json.loads(cfg_body_text) if cfg_ok_status == 200 else {}
        proxy.set_runtime_config(
            {
                "schema_version": 1,
                "model": "stub-model",
                "base_url": "https://updated.example.com",
            }
        )
        cfg_head_status, _, cfg_head_raw = _request(
            proxy.port, "HEAD", "/v1/colab-config", headers=cfg_headers
        )
        cfg_updated_status, _, cfg_updated_raw = _request(
            proxy.port, "GET", "/v1/colab-config", headers=cfg_headers
        )
        cfg_updated = json.loads(cfg_updated_raw.decode("utf-8")) if cfg_updated_status == 200 else {}
        cfg_key_leaked = api_key in cfg_body_text or config_api_key in cfg_body_text
        report["checks"]["colab_config"] = {
            "unauth_status": cfg_unauth_status,
            "wrong_key_status": cfg_wrong_status,
            "status": cfg_ok_status,
            "head_status": cfg_head_status,
            "updated_base_url": cfg_updated.get("base_url"),
            "cache_control": cfg_resp_headers.get("cache-control", ""),
            "referrer_policy": cfg_resp_headers.get("referrer-policy", ""),
            "nosniff": cfg_resp_headers.get("x-content-type-options", ""),
            "secret_leaked": cfg_key_leaked,
            "ok": (
                cfg_unauth_status == 401
                and cfg_wrong_status == 401
                and cfg_ok_status == 200
                and cfg_payload.get("model") == "stub-model"
                and cfg_head_status == 200
                and cfg_head_raw == b""
                and cfg_updated_status == 200
                and cfg_updated.get("base_url") == "https://updated.example.com"
                and cfg_resp_headers.get("cache-control") == "no-store"
                and cfg_resp_headers.get("referrer-policy") == "no-referrer"
                and cfg_resp_headers.get("x-content-type-options") == "nosniff"
                and not cfg_key_leaked
            ),
        }

        oversized = json.dumps(
            {
                "model": "stub-model",
                "stream": False,
                "messages": [{"role": "user", "content": "x" * (args.max_input_tokens * 5)}],
            }
        ).encode("utf-8")
        ov_headers = {
            **auth_headers,
            "Content-Type": "application/json",
            "Content-Length": str(len(oversized)),
        }
        ov_status, _, ov_raw = _request(
            proxy.port, "POST", "/v1/chat/completions", headers=ov_headers, body=oversized
        )
        report["checks"]["max_input_tokens_413"] = {
            "status": ov_status,
            "body": ov_raw.decode("utf-8", errors="replace"),
            "ok": ov_status == 413,
        }

        log_text = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
        leaked = api_key in log_text
        report["checks"]["log_redaction"] = {
            "log_exists": log_path.exists(),
            "log_bytes": len(log_text.encode("utf-8")),
            "api_key_leaked": leaked,
            "ok": log_path.exists() and not leaked,
        }

        ui_status, ui_headers, ui_raw = _request(proxy.port, "GET", "/")
        chat_status, _, _ = _request(proxy.port, "GET", "/chat")
        ui_leaked = api_key.encode("utf-8") in ui_raw
        ui_csp = ui_headers.get("content-security-policy", "")
        report["checks"]["chat_ui_root"] = {
            "root_status": ui_status,
            "chat_status": chat_status,
            "content_type": ui_headers.get("content-type", ""),
            "cache_control": ui_headers.get("cache-control", ""),
            "referrer_policy": ui_headers.get("referrer-policy", ""),
            "nosniff": ui_headers.get("x-content-type-options", ""),
            "has_csp_connect_self": "connect-src 'self'" in ui_csp,
            "api_key_leaked": ui_leaked,
            "ok": (
                ui_status == 200
                and chat_status == 200
                and "text/html" in ui_headers.get("content-type", "")
                and ui_headers.get("cache-control") == "no-store"
                and ui_headers.get("referrer-policy") == "no-referrer"
                and ui_headers.get("x-content-type-options") == "nosniff"
                and "connect-src 'self'" in ui_csp
                and not ui_leaked
            ),
        }

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as closed_sock:
            closed_sock.bind(("127.0.0.1", 0))
            closed_port = int(closed_sock.getsockname()[1])
        dead_proxy = KeepaliveProxyServer(
            upstream_host="127.0.0.1",
            upstream_port=closed_port,
            listen_host="127.0.0.1",
            listen_port=0,
            api_key=api_key,
            keepalive_interval_s=args.keepalive_interval_s,
            inject_include_usage=False,
        )
        dead_proxy.start()
        try:
            ref_status, _, ref_raw = _request(
                dead_proxy.port,
                "POST",
                "/v1/chat/completions",
                headers=sse_headers,
                body=sse_body,
            )
            ref_text = ref_raw.decode("utf-8", errors="replace")
            report["checks"]["upstream_refused_sse_error"] = {
                "status": ref_status,
                "has_upstream_error": '"type": "upstream_error"' in ref_text,
                "ok": ref_status == 200 and '"type": "upstream_error"' in ref_text,
            }
        finally:
            dead_proxy.stop()

        empty_key_proxy = KeepaliveProxyServer(
            upstream_host="127.0.0.1",
            upstream_port=upstream_port,
            listen_host="127.0.0.1",
            listen_port=0,
            api_key="",
        )
        empty_key_proxy.start()
        try:
            ek_status, _, _ = _request(
                empty_key_proxy.port,
                "POST",
                "/v1/chat/completions",
                headers={"Content-Type": "application/json"},
                body=sse_body,
            )
            report["checks"]["empty_key_sse_401"] = {
                "status": ek_status,
                "ok": ek_status == 401,
            }
        finally:
            empty_key_proxy.stop()

        cap_proxy = KeepaliveProxyServer(
            upstream_host="127.0.0.1",
            upstream_port=upstream_port,
            listen_host="127.0.0.1",
            listen_port=0,
            api_key=api_key,
            max_body_bytes=64,
            max_concurrent_streams=1,
        )
        cap_proxy.start()
        try:
            big_status, _, _ = _request(
                cap_proxy.port,
                "POST",
                "/v1/chat/completions",
                headers=sse_headers,
                body=b"x" * 100,
            )
            chk_status, _, _ = _request(
                cap_proxy.port,
                "POST",
                "/v1/chat/completions",
                headers={**sse_headers, "Transfer-Encoding": "chunked"},
                body=b"5\r\nhello\r\n0\r\n\r\n",
            )
            inv_conn = http.client.HTTPConnection("127.0.0.1", cap_proxy.port, timeout=5.0)
            inv_conn.putrequest("POST", "/v1/chat/completions")
            inv_conn.putheader("Content-Length", "invalid")
            inv_conn.endheaders()
            inv_resp = inv_conn.getresponse()
            inv_status = inv_resp.status
            inv_resp.read()
            inv_conn.close()
            report["checks"]["body_limits_413_400_501"] = {
                "oversized_status": big_status,
                "invalid_length_status": inv_status,
                "chunked_status": chk_status,
                "ok": big_status == 413 and inv_status == 400 and chk_status == 501,
            }

            first_status: list[int] = []

            conc_headers = {**auth_headers, "Content-Type": "application/json"}
            conc_body = b'{"model":"stub-model","stream":true}'

            def _hold_stream() -> None:
                st, _, _ = _request(
                    cap_proxy.port,
                    "POST",
                    "/v1/chat/completions",
                    headers=conc_headers,
                    body=conc_body,
                )
                first_status.append(st)

            holder = threading.Thread(target=_hold_stream)
            holder.start()
            time.sleep(0.1)
            second_status, _, _ = _request(
                cap_proxy.port,
                "POST",
                "/v1/chat/completions",
                headers=conc_headers,
                body=conc_body,
            )
            holder.join(timeout=5.0)
            report["checks"]["sse_concurrency_503"] = {
                "first_status": first_status[0] if first_status else 0,
                "second_status": second_status,
                "ok": first_status == [200] and second_status == 503,
            }
        finally:
            cap_proxy.stop()

        lg_status, _, lg_raw = _request(proxy.port, "GET", "/large")
        report["checks"]["transparent_large_stream"] = {
            "status": lg_status,
            "bytes": len(lg_raw),
            "ok": lg_status == 200 and lg_raw == b"A" * (40 * 1024),
        }

        report["passed"] = all(c["ok"] for c in report["checks"].values())
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=5.0)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
