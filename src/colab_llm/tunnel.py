"""Cloudflare Quick Tunnel launcher, auth verification, and lightweight session watchdog."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import re
import subprocess
import time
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
) -> tuple[subprocess.Popen, str]:
    """Start cloudflared Quick Tunnel and wait until its ephemeral trycloudflare URL is printed."""
    cmd = build_cloudflared_cmd(cloudflared_bin, local_port=local_port)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    deadline = time.monotonic() + timeout_s
    assert proc.stdout is not None
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if not line:
            if proc.poll() is not None:
                raise RuntimeError(f"cloudflared exited early with code {proc.returncode}")
            time.sleep(0.1)
            continue
        url = extract_trycloudflare_url(line)
        if url:
            return proc, url

    proc.terminate()
    raise TimeoutError(f"Timed out waiting for trycloudflare.com URL after {timeout_s}s")


_TRANSIENT_TUNNEL_STATUSES = frozenset({0, 502, 503, 530})


def verify_tunnel_auth(
    tunnel_url: str,
    api_key: str,
    http_get: HttpGetFn = _default_http_get,
    timeout_s: float = 45.0,
    poll_interval_s: float = 2.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Verify public tunnel rejects unauthenticated requests (401) and accepts Bearer auth (200)."""
    models_url = f"{tunnel_url.rstrip('/')}/v1/models"
    deadline = time.monotonic() + timeout_s
    last_status = 0

    while True:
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


class SessionWatchdog:
    """Monitor llama-server and cloudflared independently, restarting only the dead process."""

    def __init__(
        self,
        server_proc: subprocess.Popen,
        tunnel_proc: subprocess.Popen,
        restart_server: Callable[[], subprocess.Popen],
        restart_tunnel: Callable[[], tuple[subprocess.Popen, str]],
    ) -> None:
        self.server_proc = server_proc
        self.tunnel_proc = tunnel_proc
        self._restart_server = restart_server
        self._restart_tunnel = restart_tunnel

    def check_and_recover(self) -> str | None:
        """Check both processes; return the new tunnel URL if cloudflared was restarted."""
        if self.server_proc.poll() is not None:
            self.server_proc = self._restart_server()

        if self.tunnel_proc.poll() is not None:
            self.tunnel_proc, new_url = self._restart_tunnel()
            return new_url

        return None
