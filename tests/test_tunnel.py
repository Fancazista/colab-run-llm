from pathlib import Path
from unittest.mock import MagicMock

import pytest

from colab_llm.tunnel import (
    SessionWatchdog,
    _doh_resolve_a,
    build_cloudflared_cmd,
    extract_trycloudflare_url,
    start_quick_tunnel,
    verify_or_restart_quick_tunnel,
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


def test_start_quick_tunnel_drains_output_to_log_path_after_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import io
    import time

    log_file = tmp_path / "cloudflared.log"
    lines = [
        "2026-12-06 INF Starting tunnel\n",
        "2026-12-06 INF | https://alpha-beta-gamma.trycloudflare.com |\n",
        "2026-12-06 INF Registered tunnel connection connIndex=0\n",
        "2026-12-06 ERR Connection lost, reconnecting\n",
    ]

    class _FakeProc:
        def __init__(self) -> None:
            self.stdout = io.StringIO("".join(lines))
            self.returncode = 0

        def poll(self):
            return None

        def terminate(self) -> None:
            pass

    monkeypatch.setattr("colab_llm.tunnel.subprocess.Popen", lambda *a, **kw: _FakeProc())
    proc, url = start_quick_tunnel(
        Path("/bin/cloudflared"), local_port=18081, timeout_s=5.0, log_path=log_file
    )
    assert url == "https://alpha-beta-gamma.trycloudflare.com"
    assert proc is not None

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        if log_file.exists() and "Connection lost, reconnecting" in log_file.read_text(
            encoding="utf-8"
        ):
            break
        time.sleep(0.02)

    logged = log_file.read_text(encoding="utf-8")
    assert "Starting tunnel" in logged
    assert "alpha-beta-gamma.trycloudflare.com" in logged
    assert "Connection lost, reconnecting" in logged


def test_watchdog_invokes_restart_callbacks():
    dead_server = MagicMock()
    dead_server.poll.return_value = 1
    new_server = MagicMock()
    new_server.poll.return_value = None

    dead_tunnel = MagicMock()
    dead_tunnel.poll.return_value = 1
    new_tunnel = MagicMock()
    new_tunnel.poll.return_value = None

    server_cb = MagicMock()
    tunnel_cb = MagicMock()

    wd = SessionWatchdog(
        server_proc=dead_server,
        tunnel_proc=dead_tunnel,
        restart_server=MagicMock(return_value=new_server),
        restart_tunnel=MagicMock(return_value=(new_tunnel, "https://cb-url.trycloudflare.com")),
        on_server_restart=server_cb,
        on_tunnel_restart=tunnel_cb,
    )
    new_url = wd.check_and_recover()
    assert new_url == "https://cb-url.trycloudflare.com"
    server_cb.assert_called_once()
    tunnel_cb.assert_called_once_with("https://cb-url.trycloudflare.com")


def test_start_quick_tunnel_reports_exit_code_and_output_tail_on_early_exit(
    monkeypatch: pytest.MonkeyPatch,
):
    import io

    class _DyingProc:
        def __init__(self) -> None:
            self.stdout = io.StringIO("ERR failed to request quick Tunnel: 429 Too Many Requests\n")
            self.returncode = None

        def wait(self, timeout: float | None = None) -> int:
            self.returncode = 1
            return 1

        def poll(self):
            return self.returncode

        def terminate(self) -> None:
            pass

    monkeypatch.setattr("colab_llm.tunnel.subprocess.Popen", lambda *a, **kw: _DyingProc())
    with pytest.raises(RuntimeError, match=r"code 1.*429 Too Many Requests"):
        start_quick_tunnel(
            Path("/bin/cloudflared"),
            local_port=18081,
            timeout_s=5.0,
            max_attempts=1,
        )


def test_start_quick_tunnel_retries_early_exit_and_succeeds(
    monkeypatch: pytest.MonkeyPatch,
):
    import io

    attempts = {"count": 0}
    sleeps: list[float] = []

    class _FakeProc:
        def __init__(self, output: str, code: int) -> None:
            self.stdout = io.StringIO(output)
            self.returncode = None
            self._code = code

        def wait(self, timeout: float | None = None) -> int:
            self.returncode = self._code
            return self._code

        def poll(self):
            return self.returncode

        def terminate(self) -> None:
            pass

    def fake_popen(*a, **kw):
        attempts["count"] += 1
        if attempts["count"] == 1:
            return _FakeProc("ERR transient quick tunnel failure\n", 1)
        return _FakeProc("INF | https://retry-ok.trycloudflare.com |\n", 0)

    monkeypatch.setattr("colab_llm.tunnel.subprocess.Popen", fake_popen)
    proc, url = start_quick_tunnel(
        Path("/bin/cloudflared"),
        local_port=18081,
        timeout_s=5.0,
        max_attempts=3,
        retry_delay_s=1.0,
        sleep_fn=sleeps.append,
    )
    assert url == "https://retry-ok.trycloudflare.com"
    assert proc is not None
    assert attempts["count"] == 2
    assert sleeps == [1.0]


def test_verify_tunnel_auth_fails_fast_when_process_exited():
    dead_proc = MagicMock()
    dead_proc.poll.return_value = 1
    dead_proc.returncode = 1
    sleeps: list[float] = []

    with pytest.raises(RuntimeError, match="cloudflared exited with code 1"):
        verify_tunnel_auth(
            "https://alpha-beta-gamma.trycloudflare.com",
            api_key="valid-key",
            http_get=lambda url, headers, timeout_s: (0, {}),
            timeout_s=45.0,
            poll_interval_s=1.0,
            sleep_fn=sleeps.append,
            process=dead_proc,
        )
    assert sleeps == []


def test_verify_or_restart_quick_tunnel_restarts_on_timeout():
    stale_proc = MagicMock()
    stale_proc.poll.return_value = None
    fresh_proc = MagicMock()
    fresh_proc.poll.return_value = None

    restart_calls = {"count": 0}

    def fake_restart():
        restart_calls["count"] += 1
        return fresh_proc, "https://fresh-url.trycloudflare.com"

    def fake_get(url: str, headers: dict[str, str], timeout_s: float):
        if "stale-url" in url:
            return (0, {})
        if headers.get("Authorization") == "Bearer valid-key":
            return (200, {"data": [{"id": "model-1"}]})
        return (401, {})

    proc, url, payload = verify_or_restart_quick_tunnel(
        stale_proc,
        "https://stale-url.trycloudflare.com",
        api_key="valid-key",
        restart_tunnel=fake_restart,
        http_get=fake_get,
        timeout_s=0.0,
        poll_interval_s=0.1,
        sleep_fn=lambda _: None,
    )
    assert proc is fresh_proc
    assert url == "https://fresh-url.trycloudflare.com"
    assert payload == {"data": [{"id": "model-1"}]}
    assert restart_calls["count"] == 1
    stale_proc.terminate.assert_called_once()


def test_verify_or_restart_quick_tunnel_does_not_restart_on_security_failure():
    proc = MagicMock()
    proc.poll.return_value = None
    restart = MagicMock()

    with pytest.raises(RuntimeError, match="without authentication"):
        verify_or_restart_quick_tunnel(
            proc,
            "https://stale-url.trycloudflare.com",
            api_key="valid-key",
            restart_tunnel=restart,
            http_get=lambda url, headers, timeout_s: (200, {}),
            timeout_s=5.0,
            sleep_fn=lambda _: None,
        )
    restart.assert_not_called()


def test_doh_resolve_a_parses_cloudflare_json(monkeypatch: pytest.MonkeyPatch):
    import json

    payload = json.dumps(
        {
            "Status": 0,
            "Answer": [
                {"name": "demo.trycloudflare.com", "type": 5, "data": "cname.example."},
                {"name": "demo.trycloudflare.com", "type": 1, "data": "104.16.1.2"},
            ],
        }
    ).encode("utf-8")

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return payload

    monkeypatch.setattr(
        "colab_llm.tunnel.urllib.request.urlopen", lambda req, timeout=5.0: _FakeResp()
    )
    assert _doh_resolve_a("demo.trycloudflare.com") == "104.16.1.2"
