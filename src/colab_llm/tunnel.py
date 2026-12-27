"""Cloudflare Quick and Named Tunnel launcher, authentication check, and session watchdog."""

from __future__ import annotations

import contextlib
import http.client
import json
import os
import queue
import re
import socket
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from collections import deque
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from colab_llm.logging_mgr import redact_text
from colab_llm.secrets_mgr import TunnelConfig
from colab_llm.server import HttpGetFn, default_http_get

_TRYCLOUDFLARE_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")
_TUNNEL_USER_AGENT = "colab-run-llm/1.0"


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


def build_named_tunnel_cmd(cloudflared_bin: Path) -> list[str]:
    """Build the remotely managed Cloudflare Named Tunnel command. The token is read from TUNNEL_TOKEN."""
    return [str(cloudflared_bin), "tunnel", "--no-autoupdate", "run"]


def build_named_tunnel_env(
    tunnel_token: str,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build the subprocess environment with TUNNEL_TOKEN instead of a command-line flag."""
    env = dict(os.environ if base_env is None else base_env)
    env["TUNNEL_TOKEN"] = tunnel_token
    return env


def start_named_tunnel(
    cloudflared_bin: Path,
    tunnel_token: str,
    tunnel_url: str,
    *,
    startup_grace_s: float = 1.5,
    log_path: Path | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[subprocess.Popen, str]:
    """Start a remotely managed Named Tunnel and return its process and fixed URL."""
    cmd = build_named_tunnel_cmd(cloudflared_bin)
    env = build_named_tunnel_env(tunnel_token)
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    tail_lines: deque[str] = deque(maxlen=10)

    def _drain_named_stdout(
        p: subprocess.Popen = proc,
        tail: deque[str] = tail_lines,
    ) -> None:
        log_fh = None
        try:
            if log_path is not None:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                log_fh = log_path.open("a", encoding="utf-8")
            assert p.stdout is not None
            for line in iter(p.stdout.readline, ""):
                safe_line = redact_text(line, [tunnel_token])
                if log_fh is not None:
                    log_fh.write(safe_line)
                    log_fh.flush()
                stripped = safe_line.strip()
                if stripped:
                    tail.append(stripped)
        finally:
            if log_fh is not None:
                log_fh.close()

    threading.Thread(target=_drain_named_stdout, daemon=True).start()
    if startup_grace_s > 0:
        sleep_fn(startup_grace_s)
    if proc.poll() is not None:
        tail_text = " | ".join(tail_lines)
        msg = f"cloudflared named tunnel exited early with code {proc.returncode}"
        if tail_text:
            msg += f": {tail_text}"
        raise RuntimeError(msg)
    return proc, tunnel_url.rstrip("/")


def start_tunnel(
    cloudflared_bin: Path,
    local_port: int = 8080,
    tunnel_config: TunnelConfig | None = None,
    *,
    timeout_s: float = 45.0,
    log_path: Path | None = None,
    max_attempts: int = 3,
    retry_delay_s: float = 2.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    startup_grace_s: float = 1.5,
) -> tuple[subprocess.Popen, str]:
    """Start either a Quick Tunnel (default) or a remotely-managed Named Tunnel."""
    if tunnel_config is not None and tunnel_config.mode == "named":
        if not tunnel_config.token or not tunnel_config.url:
            raise ValueError("Named tunnel config requires both token and url.")
        return start_named_tunnel(
            cloudflared_bin,
            tunnel_token=tunnel_config.token,
            tunnel_url=tunnel_config.url,
            startup_grace_s=startup_grace_s,
            log_path=log_path,
            sleep_fn=sleep_fn,
        )
    return start_quick_tunnel(
        cloudflared_bin,
        local_port=local_port,
        timeout_s=timeout_s,
        log_path=log_path,
        max_attempts=max_attempts,
        retry_delay_s=retry_delay_s,
        sleep_fn=sleep_fn,
    )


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
                    safe_line = redact_text(line, ())
                    if log_fh is not None:
                        log_fh.write(safe_line)
                        log_fh.flush()
                    if not url_sent:
                        stripped = safe_line.strip()
                        if stripped:
                            tail.append(stripped)
                        found = extract_trycloudflare_url(safe_line)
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
            with contextlib.suppress(OSError):
                proc.stdout.close()
            raise TimeoutError(
                f"Timed out waiting for trycloudflare.com URL after {timeout_s}s"
            ) from None

        if url is not None:
            return proc, url

        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.terminate()
            with contextlib.suppress(OSError):
                proc.stdout.close()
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
    req = urllib.request.Request(
        doh_url,
        headers={"Accept": "application/dns-json", "User-Agent": _TUNNEL_USER_AGENT},
        method="GET",
    )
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
    req_headers = {"User-Agent": _TUNNEL_USER_AGENT, **headers}
    status, payload = default_http_get(url, req_headers, timeout_s)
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
        conn.request("GET", path, headers={"Host": parsed.hostname, **req_headers})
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
    """Verify a Quick Tunnel. On timeout or a dead cloudflared process, restart it once and verify again."""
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


verify_or_restart_tunnel = verify_or_restart_quick_tunnel


class SessionWatchdog:
    """Monitor the inference server and cloudflared independently. Restart only the process that exited."""

    def __init__(
        self,
        server_proc: subprocess.Popen,
        tunnel_proc: subprocess.Popen,
        restart_server: Callable[[], subprocess.Popen],
        restart_tunnel: Callable[[], tuple[subprocess.Popen, str]],
        on_server_restart: Callable[[], None] | None = None,
        on_tunnel_restart: Callable[[str | None], None] | None = None,
        on_tick: Callable[[], None] | None = None,
    ) -> None:
        self.server_proc = server_proc
        self.tunnel_proc = tunnel_proc
        self._restart_server = restart_server
        self._restart_tunnel = restart_tunnel
        self._on_server_restart = on_server_restart
        self._on_tunnel_restart = on_tunnel_restart
        self._on_tick = on_tick

    def check_and_recover(self) -> str | None:
        """Check both processes; return the new tunnel URL if cloudflared was restarted."""
        if self._on_tick is not None:
            self._on_tick()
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
