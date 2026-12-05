from pathlib import Path
from unittest.mock import MagicMock

import pytest

from colab_llm.tunnel import (
    SessionWatchdog,
    build_cloudflared_cmd,
    extract_trycloudflare_url,
    verify_tunnel_auth,
)


def test_extract_trycloudflare_url_parses_quick_tunnel_banner():
    line = "2026-12-05 INF |  https://alpha-beta-gamma.trycloudflare.com  |"
    assert extract_trycloudflare_url(line) == "https://alpha-beta-gamma.trycloudflare.com"
    assert extract_trycloudflare_url("2026-12-05 INF Registered tunnel connection") is None


def test_build_cloudflared_cmd_uses_quick_tunnel_on_loopback():
    cmd = build_cloudflared_cmd(Path("/usr/local/bin/cloudflared"), local_port=8080)
    assert cmd == [
        str(Path("/usr/local/bin/cloudflared")),
        "tunnel",
        "--url",
        "http://127.0.0.1:8080",
        "--no-autoupdate",
    ]


def test_verify_tunnel_auth_requires_401_unauth_and_200_auth():
    def fake_get(url: str, headers: dict[str, str], timeout_s: float):
        if headers.get("Authorization") == "Bearer valid-key":
            return (200, {"data": [{"id": "qwen4-35b-a3b"}]})
        return (401, {"error": "unauthorized"})

    result = verify_tunnel_auth(
        "https://alpha-beta-gamma.trycloudflare.com",
        api_key="valid-key",
        http_get=fake_get,
    )
    assert result["data"][0]["id"] == "qwen4-35b-a3b"


def test_verify_tunnel_auth_raises_if_unauthenticated_endpoint_is_open():
    with pytest.raises(RuntimeError, match="without authentication"):
        verify_tunnel_auth(
            "https://alpha-beta-gamma.trycloudflare.com",
            api_key="valid-key",
            http_get=lambda url, headers, timeout_s: (200, {}),
        )


def test_watchdog_restarts_only_dead_tunnel_without_restarting_server():
    server_proc = MagicMock()
    server_proc.poll.return_value = None  # Server is alive

    dead_tunnel = MagicMock()
    dead_tunnel.poll.return_value = 1  # Tunnel died

    new_tunnel = MagicMock()
    new_tunnel.poll.return_value = None

    restart_server = MagicMock()
    restart_tunnel = MagicMock(return_value=(new_tunnel, "https://new-url.trycloudflare.com"))

    wd = SessionWatchdog(
        server_proc=server_proc,
        tunnel_proc=dead_tunnel,
        restart_server=restart_server,
        restart_tunnel=restart_tunnel,
    )
    new_url = wd.check_and_recover()
    assert new_url == "https://new-url.trycloudflare.com"
    restart_server.assert_not_called()
    restart_tunnel.assert_called_once()
    assert wd.tunnel_proc is new_tunnel
