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


@pytest.mark.parametrize("bad_status", [200, 403, 404])
def test_verify_tunnel_auth_fails_fast_on_non_transient_unauth_status(bad_status: int):
    sleeps: list[float] = []
    with pytest.raises(RuntimeError, match="without authentication"):
        verify_tunnel_auth(
            "https://alpha-beta-gamma.trycloudflare.com",
            api_key="valid-key",
            http_get=lambda url, headers, timeout_s: (bad_status, {}),
            timeout_s=30.0,
            poll_interval_s=2.0,
            sleep_fn=sleeps.append,
        )
    assert sleeps == []


def test_verify_tunnel_auth_retries_transient_dns_and_edge_errors():
    responses = [
        (0, {}),
        (530, {}),
        (502, {}),
        (503, {}),
        (401, {"error": "unauthorized"}),
        (200, {"data": [{"id": "qwen4-35b-a3b"}]}),
    ]
    sleeps: list[float] = []

    def fake_get(url: str, headers: dict[str, str], timeout_s: float):
        return responses.pop(0)

    result = verify_tunnel_auth(
        "https://alpha-beta-gamma.trycloudflare.com",
        api_key="valid-key",
        http_get=fake_get,
        timeout_s=45.0,
        poll_interval_s=1.5,
        sleep_fn=sleeps.append,
    )
    assert result["data"][0]["id"] == "qwen4-35b-a3b"
    assert sleeps == [1.5, 1.5, 1.5, 1.5]


def test_verify_tunnel_auth_times_out_on_persistent_transient_status():
    sleeps: list[float] = []
    with pytest.raises(RuntimeError, match="timed out.*HTTP 530"):
        verify_tunnel_auth(
            "https://alpha-beta-gamma.trycloudflare.com",
            api_key="valid-key",
            http_get=lambda url, headers, timeout_s: (530, {}),
            timeout_s=0.0,
            poll_interval_s=0.5,
            sleep_fn=sleeps.append,
        )
    assert sleeps == []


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


def test_verify_tunnel_auth_default_poll_interval_is_half_second():
    responses = [(530, {}), (401, {}), (200, {"data": []})]
    sleeps: list[float] = []
    verify_tunnel_auth(
        "https://alpha-beta-gamma.trycloudflare.com",
        api_key="valid-key",
        http_get=lambda url, headers, timeout_s: responses.pop(0),
        sleep_fn=sleeps.append,
    )
    assert sleeps == [0.5]
