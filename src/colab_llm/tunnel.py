"""Cloudflare Quick Tunnel launcher, auth verification, and lightweight session watchdog."""

from __future__ import annotations

import http.client
import json
import queue
import re
import socket
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

from colab_llm.server import HttpGetFn, _default_http_get

_TRYCLOUDFLARE_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")


def extract_trycloudflare_url(log_line: str) -> str | None:
    """Extract a Cloudflare Quick Tunnel URL from a cloudflared log line."""
    match = _TRYCLOUDFLARE_RE.search(log_line)
    return match.group(0) if match else None


def build_cloudflared_cmd(cloudflared_bin: Path, local_port: int = 8080) -> list[str]:
    """Build the cloudflared Quick Tunnel command targeting loopback."""
    return [
        str(cloudflared_bin),
        "tunnel",
        "--url",
        f"http://127.0.0.1:{local_port}",
        "--no-autoupdate",
    ]


def start_quick_tunnel(
    cloudflared_bin: Path,
    local_port: int = 8080,
    timeout_s: float = 45.0,
    log_path: Path | None = None,
    max_attempts: int = 3,
    retry_delay_s: float = 2.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[subprocess.Popen, str]:
    """Start cloudflared Quick Tunnel, drain stdout continuously, and wait for its URL."""
    cmd = build_cloudflared_cmd(cloudflared_bin, local_port=local_port)
    attempts = max(1, max_attempts)
    last_error = ""

    for attempt in range(1, attempts + 1):
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        url_queue: queue.Queue[str | None] = queue.Queue()
        tail_lines: deque[str] = deque(maxlen=10)

        def _drain_stdout(
            p: subprocess.Popen = proc,
            q: queue.Queue[str | None] = url_queue,
            tail: deque[str] = tail_lines,
        ) -> None:
            url_sent = False
            log_fh = None
            try:
                if log_path is not None:
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    log_fh = log_path.open("a", encoding="utf-8")
                assert p.stdout is not None
                for line in iter(p.stdout.readline, ""):
                    if log_fh is not None:
                        log_fh.write(line)
                        log_fh.flush()
                    if not url_sent:
                        stripped = line.strip()
                        if stripped:
                            tail.append(stripped)
                        found = extract_trycloudflare_url(line)
                        if found:
                            url_sent = True
                            q.put(found)
            finally:
                if not url_sent:
                    q.put(None)
                if log_fh is not None:
                    log_fh.close()

        threading.Thread(target=_drain_stdout, daemon=True).start()

        try:
            url = url_queue.get(timeout=timeout_s)
        except queue.Empty:
            proc.terminate()
            raise TimeoutError(
                f"Timed out waiting for trycloudflare.com URL after {timeout_s}s"
            ) from None

        if url is not None:
            return proc, url

        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.terminate()
        tail_text = " | ".join(tail_lines)
        last_error = f"cloudflared exited early with code {proc.returncode}"
        if tail_text:
            last_error += f": {tail_text}"
        if attempt < attempts:
            sleep_fn(retry_delay_s)

    raise RuntimeError(last_error)


_TRANSIENT_TUNNEL_STATUSES = frozenset({0, 502, 503, 530})


def _doh_resolve_a(hostname: str, timeout_s: float = 5.0) -> str | None:
    """Resolve an IPv4 A record via Cloudflare DoH to bypass stale local NXDOMAIN caches."""
    doh_url = f"https://1.1.1.1/dns-query?name={urllib.parse.quote(hostname)}&type=A"
    req = urllib.request.Request(doh_url, headers={"Accept": "application/dns-json"}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
    except (OSError, ValueError):
        return None
    for ans in data.get("Answer") or []:
        if ans.get("type") == 1 and isinstance(ans.get("data"), str):
            return ans["data"]
    return None


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, ip: str, hostname: str, port: int = 443, timeout: float = 10.0) -> None:
        super().__init__(hostname, port=port, timeout=timeout)
        self._connect_ip = ip

    def connect(self) -> None:
        raw = socket.create_connection((self._connect_ip, self.port), self.timeout)
        self.sock = self._context.wrap_socket(raw, server_hostname=self.host)


def _default_tunnel_http_get(
    url: str, headers: dict[str, str], timeout_s: float
) -> tuple[int, dict[str, Any]]:
    status, payload = _default_http_get(url, headers, timeout_s)
    if status != 0:
        return status, payload
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname:
        return (0, {})
    ip = _doh_resolve_a(parsed.hostname, timeout_s=min(timeout_s, 5.0))
    if not ip:
        return (0, {})
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    conn = _PinnedHTTPSConnection(ip, parsed.hostname, port=parsed.port or 443, timeout=timeout_s)
    try:
        conn.request("GET", path, headers={"Host": parsed.hostname, **headers})
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        body = json.loads(raw) if raw.strip() and resp.status == 200 else {}
        return (resp.status, body)
    except (OSError, ValueError, http.client.HTTPException):
        return (0, {})
    finally:
        conn.close()


def verify_tunnel_auth(
    tunnel_url: str,
    api_key: str,
    http_get: HttpGetFn = _default_tunnel_http_get,
    timeout_s: float = 45.0,
    poll_interval_s: float = 0.5,
    sleep_fn: Callable[[float], None] = time.sleep,
    process: subprocess.Popen | None = None,
) -> dict[str, Any]:
    """Verify public tunnel rejects unauthenticated requests (401) and accepts Bearer auth (200)."""
    models_url = f"{tunnel_url.rstrip('/')}/v1/models"
    deadline = time.monotonic() + timeout_s
    last_status = 0

    while True:
        if process is not None and process.poll() is not None:
            raise RuntimeError(
                f"cloudflared exited with code {process.returncode} during tunnel verification"
            )
        unauth_status, _ = http_get(models_url, {}, 10.0)
        last_status = unauth_status
        if unauth_status in _TRANSIENT_TUNNEL_STATUSES:
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Tunnel verification timed out after {timeout_s}s: "
                    f"{models_url} last returned HTTP {last_status}"
                )
            sleep_fn(poll_interval_s)
            continue

        if unauth_status != 401:
            raise RuntimeError(
                f"Security check failed: {models_url} returned HTTP {unauth_status} without authentication"
            )

        auth_status, payload = http_get(models_url, {"Authorization": f"Bearer {api_key}"}, 10.0)
        last_status = auth_status
        if auth_status in _TRANSIENT_TUNNEL_STATUSES:
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Tunnel verification timed out after {timeout_s}s: "
                    f"{models_url} last returned HTTP {last_status}"
                )
            sleep_fn(poll_interval_s)
            continue

        if auth_status != 200:
            raise RuntimeError(
                f"Authenticated check failed: {models_url} returned HTTP {auth_status}"
            )
        return payload


def verify_or_restart_quick_tunnel(
    tunnel_proc: subprocess.Popen,
    tunnel_url: str,
    api_key: str,
    restart_tunnel: Callable[[], tuple[subprocess.Popen, str]],
    http_get: HttpGetFn = _default_tunnel_http_get,
    timeout_s: float = 45.0,
    poll_interval_s: float = 0.5,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[subprocess.Popen, str, dict[str, Any]]:
    """Verify a Quick Tunnel; on timeout or dead cloudflared, restart it once and re-verify."""
    try:
        payload = verify_tunnel_auth(
            tunnel_url,
            api_key=api_key,
            http_get=http_get,
            timeout_s=timeout_s,
            poll_interval_s=poll_interval_s,
            sleep_fn=sleep_fn,
            process=tunnel_proc,
        )
        return tunnel_proc, tunnel_url, payload
    except RuntimeError as exc:
        msg = str(exc)
        if "timed out" not in msg and "cloudflared exited" not in msg:
            raise
        if tunnel_proc.poll() is None:
            tunnel_proc.terminate()
        new_proc, new_url = restart_tunnel()
        payload = verify_tunnel_auth(
            new_url,
            api_key=api_key,
            http_get=http_get,
            timeout_s=timeout_s,
            poll_interval_s=poll_interval_s,
            sleep_fn=sleep_fn,
            process=new_proc,
        )
        return new_proc, new_url, payload


class SessionWatchdog:
    """Monitor llama-server and cloudflared independently, restarting only the dead process."""

    def __init__(
        self,
        server_proc: subprocess.Popen,
        tunnel_proc: subprocess.Popen,
        restart_server: Callable[[], subprocess.Popen],
        restart_tunnel: Callable[[], tuple[subprocess.Popen, str]],
        on_server_restart: Callable[[], None] | None = None,
        on_tunnel_restart: Callable[[str | None], None] | None = None,
    ) -> None:
        self.server_proc = server_proc
        self.tunnel_proc = tunnel_proc
        self._restart_server = restart_server
        self._restart_tunnel = restart_tunnel
        self._on_server_restart = on_server_restart
        self._on_tunnel_restart = on_tunnel_restart

    def check_and_recover(self) -> str | None:
        """Check both processes; return the new tunnel URL if cloudflared was restarted."""
        if self.server_proc.poll() is not None:
            self.server_proc = self._restart_server()
            if self._on_server_restart is not None:
                self._on_server_restart()

        if self.tunnel_proc.poll() is not None:
            self.tunnel_proc, new_url = self._restart_tunnel()
            if self._on_tunnel_restart is not None:
                self._on_tunnel_restart(new_url)
            return new_url

        return None
