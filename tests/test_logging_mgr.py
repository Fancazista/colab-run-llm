"""Unit tests for colab_llm.logging_mgr."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import pytest

from colab_llm.logging_mgr import (
    LlamaLogMetrics,
    RunMetadata,
    SessionLogManager,
    build_run_id,
    parse_llama_server_metrics,
    redact_text,
)


def _sample_metadata(run_id: str = "20261206_012500_qwen4-35b-a3b_a100_40gb") -> RunMetadata:
    return RunMetadata(
        run_id=run_id,
        started_at_utc="2026-12-06T01:25:00Z",
        gpu_name="NVIDIA A100-SXM4-40GB",
        gpu_vram_mb=40960,
        gpu_tier="a100_40gb",
        model_id="qwen4-35b-a3b",
        model_slug="qwen4-35b-a3b",
        quant="Q4_K_M",
        mode="single",
        use_drive=True,
        prefer_local_ssd=True,
        llama_release_tag="cached_or_latest",
    )


def test_build_run_id_format_and_sanitization() -> None:
    ts = datetime(2026, 12, 6, 1, 25, 0, tzinfo=timezone.utc)
    assert build_run_id("qwen4-35b-a3b", "a100_40gb", now_utc=ts) == "20261206_012500_qwen4-35b-a3b_a100_40gb"
    assert (
        build_run_id("My Model / v2.1!", "T4 16GB", now_utc=ts)
        == "20261206_012500_my-model-v2.1_t4-16gb"
    )


def test_redact_text_masks_secrets_and_auth_headers() -> None:
    raw = (
        "api=super-secret-api-key hf=hf_AbCdEf123456 gh1=ghp_TokenValue999 "
        "gh2=github_pat_11AA_bbCC22\n"
        "authorization: Bearer some-unlisted-bearer-token\n"
        "Authorization: Basic dXNlcjpwYXNz\n"
        "LLAMA_API_KEY=inline-env-key\n"
    )
    redacted = redact_text(raw, ["super-secret-api-key", None, ""])

    assert "super-secret-api-key" not in redacted
    assert "hf_AbCdEf123456" not in redacted
    assert "ghp_TokenValue999" not in redacted
    assert "github_pat_11AA_bbCC22" not in redacted
    assert "some-unlisted-bearer-token" not in redacted
    assert "dXNlcjpwYXNz" not in redacted
    assert "inline-env-key" not in redacted
    assert "Authorization: Bearer ***REDACTED***" in redacted or "authorization: Bearer ***REDACTED***" in redacted
    assert "Authorization: Basic ***REDACTED***" in redacted
    assert "LLAMA_API_KEY=***REDACTED***" in redacted


def test_parse_llama_server_metrics() -> None:
    sample_log = "\n".join(
        [
            "0.00.001.100 I srv  main: starting server",
            "0.59.044.384 I srv  server_run_i: model loaded",
            "prompt eval time =    120.50 ms /   100 tokens (    1.21 ms per token,   829.88 tokens per second)",
            "       eval time =   1000.00 ms /    50 tokens (   20.00 ms per token,    50.00 tokens per second)",
            "1.05.000.000 I srv  stop processing: n_tokens = 150",
            "prompt eval time =    200.00 ms /   160 tokens (    1.25 ms per token,   800.00 tokens per second)",
            "       eval time =    500.00 ms /    20 tokens (   25.00 ms per token,    40.00 tokens per second)",
            "1.10.000.000 I srv  stop processing: n_tokens = 180",
            "1.12.000.000 I srv  stop: cancel task, id_task = 42",
        ]
    )
    metrics = parse_llama_server_metrics(sample_log)
    assert metrics.model_load_time_s == pytest.approx(59.044, rel=1e-4)
    assert metrics.prompt_eval_tok_s_avg == pytest.approx(814.94, rel=1e-4)
    assert metrics.eval_tok_s_avg == pytest.approx(45.0, rel=1e-4)
    assert metrics.tasks_completed == 2
    assert metrics.tasks_cancelled == 1

    # Fallback formats: load time = X ms and empty log
    ms_metrics = parse_llama_server_metrics("llama_perf_context_print: load time = 12345.67 ms")
    assert ms_metrics.model_load_time_s == pytest.approx(12.346, rel=1e-3)
    assert parse_llama_server_metrics("") == LlamaLogMetrics()


def test_next_server_log_path_rotates_on_restart(tmp_path: Path) -> None:
    mgr = SessionLogManager(
        metadata=_sample_metadata(),
        live_root=tmp_path / "live",
        storage_logs_dir=tmp_path / "drive" / "logs",
        register_atexit=False,
    )
    first = mgr.next_server_log_path()
    assert first == mgr.server_log_path
    first.write_text("first run error\n", encoding="utf-8")

    second = mgr.next_server_log_path()
    assert second == mgr.server_log_path
    assert not second.exists()
    rotated_1 = mgr.live_dir / "llama-server.restart-1.log"
    assert rotated_1.exists()
    assert rotated_1.read_text(encoding="utf-8") == "first run error\n"

    second.write_text("second run log\n", encoding="utf-8")
    third = mgr.next_server_log_path()
    assert third == mgr.server_log_path
    rotated_2 = mgr.live_dir / "llama-server.restart-2.log"
    assert rotated_2.exists()
    assert rotated_2.read_text(encoding="utf-8") == "second run log\n"


def test_sync_redacts_all_files_and_writes_index(tmp_path: Path) -> None:
    secret_key = "sk-live-secret-98765"
    mgr = SessionLogManager(
        metadata=_sample_metadata(),
        live_root=tmp_path / "live",
        storage_logs_dir=tmp_path / "drive" / "logs",
        secrets_to_redact=[secret_key, "hf_MySecretHfToken"],
        register_atexit=False,
    )
    mgr.set_llama_cmd(["/content/bin/llama-server", "--api-key", secret_key, "--port", "18080"])
    mgr.record_timing("server_ready", 24.5)
    mgr.record_event("tunnel_start", phase="startup", details={"auth": f"Bearer {secret_key}"})
    mgr.increment_counter("tunnel_restarts")

    mgr.server_log_path.write_text(
        "0.59.044.384 I srv  server_run_i: model loaded\n"
        f"Authorization: Bearer {secret_key}\n"
        "eval time = 500.00 ms / 25 tokens (20.00 ms per token, 50.00 tokens per second)\n"
        "stop processing: n_tokens = 25\n",
        encoding="utf-8",
    )
    mgr.cloudflared_log_path.write_text("connected hf_MySecretHfToken\n", encoding="utf-8")
    mgr.proxy_log_path.write_text("502 upstream LLAMA_API_KEY=leakme\n", encoding="utf-8")

    assert mgr.sync(phase="startup", status="running") is True
    assert (mgr.mirror_dir / "llama-server.log").exists()
    assert (mgr.mirror_dir / "cloudflared.log").exists()
    assert (mgr.mirror_dir / "proxy.log").exists()
    assert (mgr.mirror_dir / "session_events.jsonl").exists()
    assert (mgr.mirror_dir / "run_summary.json").exists()

    for fname in ("llama-server.log", "cloudflared.log", "proxy.log", "session_events.jsonl", "run_summary.json"):
        content = (mgr.mirror_dir / fname).read_text(encoding="utf-8")
        assert secret_key not in content
        assert "hf_MySecretHfToken" not in content
        assert "leakme" not in content

    summary = json.loads((mgr.mirror_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["schema_version"] == 1
    assert summary["status"] == "running"
    assert summary["timings_s"]["server_ready"] == 24.5
    assert summary["counters"]["tunnel_restarts"] == 1
    assert summary["llama_metrics"]["model_load_time_s"] == pytest.approx(59.044, rel=1e-4)
    assert summary["llama_metrics"]["eval_tok_s_avg"] == pytest.approx(50.0, rel=1e-4)
    assert summary["llama_metrics"]["tasks_completed"] == 1

    # finalize is idempotent: second call must not append a duplicate index line
    assert mgr.finalize(status="stopped") is True
    assert mgr.finalize(status="stopped") is True

    index_lines = mgr.index_path.read_text(encoding="utf-8").splitlines()
    assert len(index_lines) == 2
    startup_row = json.loads(index_lines[0])
    final_row = json.loads(index_lines[1])
    assert startup_row["phase"] == "startup"
    assert final_row["phase"] == "final"
    assert final_row["status"] == "stopped"
    assert final_row["ended_at_utc"] is not None


def test_sync_handles_mirror_io_error_gracefully(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mgr = SessionLogManager(
        metadata=_sample_metadata(),
        live_root=tmp_path / "live",
        storage_logs_dir=tmp_path / "drive" / "logs",
        register_atexit=False,
    )
    mgr.server_log_path.write_text("server ok\n", encoding="utf-8")

    def _boom(*args: object, **kwargs: object) -> None:
        raise OSError("Simulated Drive FUSE I/O error")

    monkeypatch.setattr(Path, "mkdir", _boom)

    assert mgr.sync(phase="periodic") is False
    events = mgr.events_log_path.read_text(encoding="utf-8")
    assert "sync_error" in events
    assert "Simulated Drive FUSE I/O error" in events
