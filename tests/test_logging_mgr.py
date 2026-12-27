"""Unit tests for colab_llm.logging_mgr."""

from __future__ import annotations

import json
import threading
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pytest

from colab_llm import logging_mgr
from colab_llm.logging_mgr import (
    LlamaLogMetrics,
    RequestMetric,
    RunMetadata,
    SessionLogManager,
    aggregate_request_metrics,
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
    assert (
        build_run_id("qwen4-35b-a3b", "a100_40gb", now_utc=ts)
        == "20261206_012500_qwen4-35b-a3b_a100_40gb"
    )
    assert (
        build_run_id("orcarouter/qwen4-35b-a3b", "l4_24gb", now_utc=ts)
        == "20261206_012500_orcarouter-qwen4-35b-a3b_l4_24gb"
    )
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
    assert (
        "Authorization: Bearer ***REDACTED***" in redacted
        or "authorization: Bearer ***REDACTED***" in redacted
    )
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
    assert metrics.prompt_eval_tok_s_avg == pytest.approx(811.232, rel=1e-4)
    assert metrics.eval_tok_s_avg == pytest.approx(46.667, rel=1e-4)
    assert metrics.prompt_eval_tokens_total == 260
    assert metrics.eval_tokens_total == 70
    assert metrics.tasks_completed == 2
    assert metrics.tasks_cancelled == 1

    ms_metrics = parse_llama_server_metrics("llama_perf_context_print: load time = 12345.67 ms")
    assert ms_metrics.model_load_time_s == pytest.approx(12.346, rel=1e-3)
    assert parse_llama_server_metrics("") == LlamaLogMetrics()


def test_parse_llama_server_metrics_guards_short_and_single_token_samples() -> None:
    only_noise = "\n".join(
        [
            "prompt eval time =     0.001 ms /     1 tokens (    0.00 ms per token, 1000000.00 tokens per second)",
            "       eval time =     0.001 ms /     1 tokens (    0.00 ms per token, 1000000.00 tokens per second)",
        ]
    )
    noise_metrics = parse_llama_server_metrics(only_noise)
    assert noise_metrics.prompt_eval_tokens_total == 1
    assert noise_metrics.eval_tokens_total == 1
    assert noise_metrics.prompt_eval_tok_s_avg is None
    assert noise_metrics.eval_tok_s_avg is None

    mixed_log = "\n".join(
        [
            "prompt eval time =     0.001 ms /     1 tokens (    0.00 ms per token, 1000000.00 tokens per second)",
            "       eval time =     0.001 ms /     1 tokens (    0.00 ms per token, 1000000.00 tokens per second)",
            "prompt eval time =   200.00 ms /   100 tokens (    2.00 ms per token,   500.00 tokens per second)",
            "       eval time =  1000.00 ms /    40 tokens (   25.00 ms per token,    40.00 tokens per second)",
        ]
    )
    mixed_metrics = parse_llama_server_metrics(mixed_log)
    assert mixed_metrics.prompt_eval_tokens_total == 101
    assert mixed_metrics.eval_tokens_total == 41
    assert mixed_metrics.prompt_eval_tok_s_avg == pytest.approx(500.0, rel=1e-4)
    assert mixed_metrics.eval_tok_s_avg == pytest.approx(40.0, rel=1e-4)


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

    for fname in (
        "llama-server.log",
        "cloudflared.log",
        "proxy.log",
        "session_events.jsonl",
        "run_summary.json",
    ):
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


def test_sync_handles_mirror_io_error_gracefully(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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


def test_aggregate_request_metrics_weighted_averages() -> None:
    metrics = [
        RequestMetric(
            ts_utc="2026-12-06T01:30:00Z",
            endpoint="/v1/chat/completions",
            model="qwen4-35b-a3b",
            stream=True,
            status_code=200,
            ttft_ms=100.0,
            total_duration_ms=1100.0,
            cached_input_tokens=900,
            prompt_eval_tokens=100,
            input_tokens_total=1000,
            output_tokens=100,
            cache_hit_rate_pct=90.0,
            prompt_eval_ms=200.0,
            eval_ms=1000.0,
            prompt_eval_tok_s=500.0,
            eval_tok_s=100.0,
            finish_reason="stop",
            client_disconnected=False,
        ),
        RequestMetric(
            ts_utc="2026-12-06T01:31:00Z",
            endpoint="/v1/chat/completions",
            model="qwen4-35b-a3b",
            stream=True,
            status_code=200,
            ttft_ms=500.0,
            total_duration_ms=4500.0,
            cached_input_tokens=0,
            prompt_eval_tokens=1000,
            input_tokens_total=1000,
            output_tokens=200,
            cache_hit_rate_pct=0.0,
            prompt_eval_ms=1000.0,
            eval_ms=4000.0,
            prompt_eval_tok_s=1000.0,
            eval_tok_s=50.0,
            finish_reason="stop",
            client_disconnected=False,
        ),
    ]
    agg = aggregate_request_metrics(metrics)

    assert agg["requests_total"] == 2
    assert agg["requests_completed"] == 2
    assert agg["requests_aborted"] == 0
    assert agg["input_tokens_total"] == 2000
    assert agg["cached_input_tokens_total"] == 900
    assert agg["prompt_eval_tokens_total"] == 1100
    assert agg["output_tokens_total"] == 300
    assert agg["cache_hit_rate_pct"] == pytest.approx(45.0, rel=1e-4)
    assert agg["prompt_eval_tok_s"]["weighted_avg"] == pytest.approx(916.667, rel=1e-3)
    assert agg["prompt_eval_tok_s"]["min"] == pytest.approx(500.0, rel=1e-4)
    assert agg["prompt_eval_tok_s"]["max"] == pytest.approx(1000.0, rel=1e-4)
    assert agg["eval_tok_s"]["weighted_avg"] == pytest.approx(60.0, rel=1e-4)
    assert agg["eval_tok_s"]["min"] == pytest.approx(50.0, rel=1e-4)
    assert agg["eval_tok_s"]["max"] == pytest.approx(100.0, rel=1e-4)
    assert agg["ttft_ms"]["avg"] == pytest.approx(300.0, rel=1e-4)
    assert agg["ttft_ms"]["min"] == pytest.approx(100.0, rel=1e-4)
    assert agg["ttft_ms"]["max"] == pytest.approx(500.0, rel=1e-4)


def test_aggregate_request_metrics_empty_and_aborted() -> None:
    empty = aggregate_request_metrics([])
    assert empty["requests_total"] == 0
    assert empty["requests_completed"] == 0
    assert empty["requests_aborted"] == 0
    assert empty["input_tokens_total"] == 0
    assert empty["cache_hit_rate_pct"] is None
    assert empty["prompt_eval_tok_s"] == {"weighted_avg": None, "min": None, "max": None}
    assert empty["eval_tok_s"] == {"weighted_avg": None, "min": None, "max": None}
    assert empty["ttft_ms"] == {"avg": None, "min": None, "max": None}

    aborted = aggregate_request_metrics(
        [
            RequestMetric(
                ts_utc="2026-12-06T01:32:00Z",
                endpoint="/v1/chat/completions",
                model="qwen4-35b-a3b",
                stream=True,
                status_code=200,
                ttft_ms=250.0,
                total_duration_ms=1200.0,
                finish_reason="client_disconnect",
                client_disconnected=True,
            ),
            RequestMetric(
                ts_utc="2026-12-06T01:33:00Z",
                endpoint="/v1/chat/completions",
                model="qwen4-35b-a3b",
                stream=False,
                status_code=502,
                total_duration_ms=50.0,
                finish_reason="upstream_error",
                client_disconnected=False,
            ),
        ]
    )
    assert aborted["requests_total"] == 2
    assert aborted["requests_completed"] == 0
    assert aborted["requests_aborted"] == 1
    assert aborted["requests_failed"] == 1
    assert aborted["error_status_counts"] == {"502": 1}
    assert aborted["cache_hit_rate_pct"] is None
    assert aborted["ttft_ms"] == {"avg": 250.0, "min": 250.0, "max": 250.0}


def test_parse_llama_server_metrics_weighted_and_lcp() -> None:
    sample_log = "\n".join(
        [
            "0.10.000.000 I srv  server_run_i: model loaded",
            "slot get_availabl: id  0 | task -1 | selected slot by LCP similarity, sim_best = 0.980 (> 0.100 thold), f_keep = 0.950",
            "prompt eval time =    100.00 ms /    50 tokens (    2.00 ms per token,   500.00 tokens per second)",
            "       eval time =   2000.00 ms /   100 tokens (   20.00 ms per token,    50.00 tokens per second)",
            "slot get_availabl: id  0 | task -1 | selected slot by LCP similarity, sim_best = 0.990 (> 0.100 thold), f_keep = 0.990",
            "prompt eval time =    900.00 ms /   950 tokens (    0.95 ms per token,  1055.56 tokens per second)",
            "       eval time =   1000.00 ms /    20 tokens (   50.00 ms per token,    20.00 tokens per second)",
        ]
    )
    metrics = parse_llama_server_metrics(sample_log)
    assert metrics.prompt_eval_tok_s_avg == pytest.approx(1000.0, rel=1e-4)
    assert metrics.eval_tok_s_avg == pytest.approx(40.0, rel=1e-4)
    assert metrics.prompt_eval_tokens_total == 1000
    assert metrics.eval_tokens_total == 120
    assert metrics.lcp_cache_hits == 2


def test_session_log_manager_records_and_syncs_request_metrics(tmp_path: Path) -> None:
    secret_key = "sk-telemetry-secret-42"
    mgr = SessionLogManager(
        metadata=_sample_metadata(),
        live_root=tmp_path / "live",
        storage_logs_dir=tmp_path / "drive" / "logs",
        secrets_to_redact=[secret_key],
        register_atexit=False,
    )
    mgr.record_request_metrics(
        RequestMetric(
            ts_utc="2026-12-06T01:35:00Z",
            endpoint="/v1/chat/completions",
            model="qwen4-35b-a3b",
            stream=True,
            status_code=200,
            ttft_ms=320.0,
            total_duration_ms=2320.0,
            cached_input_tokens=800,
            prompt_eval_tokens=200,
            input_tokens_total=1000,
            output_tokens=100,
            cache_hit_rate_pct=80.0,
            prompt_eval_ms=250.0,
            eval_ms=2000.0,
            prompt_eval_tok_s=800.0,
            eval_tok_s=50.0,
            finish_reason="stop",
            client_disconnected=False,
        )
    )

    assert mgr.requests_metrics_path.exists()
    assert mgr.sync(phase="final", status="stopped") is True

    mirrored_metrics = mgr.mirror_dir / "requests_metrics.jsonl"
    assert mirrored_metrics.exists()
    rows = [json.loads(line) for line in mirrored_metrics.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["cached_input_tokens"] == 800
    assert rows[0]["output_tokens"] == 100

    summary = json.loads((mgr.mirror_dir / "run_summary.json").read_text(encoding="utf-8"))
    rm = summary["request_metrics"]
    assert rm["requests_total"] == 1
    assert rm["requests_completed"] == 1
    assert rm["input_tokens_total"] == 1000
    assert rm["cached_input_tokens_total"] == 800
    assert rm["prompt_eval_tokens_total"] == 200
    assert rm["output_tokens_total"] == 100
    assert rm["cache_hit_rate_pct"] == pytest.approx(80.0, rel=1e-4)
    assert rm["prompt_eval_tok_s"]["weighted_avg"] == pytest.approx(800.0, rel=1e-4)
    assert rm["eval_tok_s"]["weighted_avg"] == pytest.approx(50.0, rel=1e-4)
    assert rm["ttft_ms"]["avg"] == pytest.approx(320.0, rel=1e-4)

    index_row = json.loads(mgr.index_path.read_text(encoding="utf-8").splitlines()[-1])
    assert index_row["requests_total"] == 1
    assert index_row["requests_completed"] == 1
    assert index_row["requests_aborted"] == 0
    assert index_row["requests_failed"] == 0
    assert index_row["input_tokens_total"] == 1000
    assert index_row["cached_input_tokens_total"] == 800
    assert index_row["prompt_eval_tokens_total"] == 200
    assert index_row["output_tokens_total"] == 100
    assert index_row["cache_hit_rate_pct"] == pytest.approx(80.0, rel=1e-4)
    assert index_row["prompt_eval_tok_s_weighted"] == pytest.approx(800.0, rel=1e-4)
    assert index_row["eval_tok_s_weighted"] == pytest.approx(50.0, rel=1e-4)
    assert index_row["ttft_ms_avg"] == pytest.approx(320.0, rel=1e-4)


def test_session_log_manager_none_storage_skips_mirror_and_index(tmp_path: Path) -> None:
    mgr = SessionLogManager(
        metadata=_sample_metadata(),
        live_root=tmp_path / "live",
        storage_logs_dir=None,
        register_atexit=False,
    )
    assert mgr.mirror_dir is None
    assert mgr.index_path is None

    mgr.record_timing("server_ready", 12.5)
    mgr.server_log_path.write_text(
        "0.10.000.000 I srv  server_run_i: model loaded\n", encoding="utf-8"
    )

    assert mgr.sync(phase="startup", status="running") is True
    summary_running = json.loads(mgr.summary_path.read_text(encoding="utf-8"))
    assert summary_running["status"] == "running"
    assert summary_running["timings_s"]["server_ready"] == 12.5

    assert mgr.finalize(status="stopped") is True
    summary_final = json.loads(mgr.summary_path.read_text(encoding="utf-8"))
    assert summary_final["status"] == "stopped"
    assert summary_final["ended_at_utc"] is not None

    assert list(tmp_path.rglob("runs_index.jsonl")) == []
    assert list(tmp_path.rglob("runs")) == []


def test_export_redacted_zip_contains_redacted_files(tmp_path: Path) -> None:
    secret_key = "sk-zip-secret-12345"
    hf_token = "hf_ZipSecretToken999"
    bearer_secret = "unlisted-bearer-token-xyz"
    mgr = SessionLogManager(
        metadata=_sample_metadata(),
        live_root=tmp_path / "live",
        storage_logs_dir=None,
        secrets_to_redact=[secret_key, hf_token],
        register_atexit=False,
    )
    mgr.set_llama_cmd(["/content/bin/llama-server", "--api-key", secret_key])
    mgr.record_request_metrics(
        RequestMetric(
            ts_utc="2026-12-06T02:00:00Z",
            endpoint="/v1/chat/completions",
            model="qwen4-35b-a3b",
            stream=True,
            status_code=200,
            ttft_ms=150.0,
            total_duration_ms=1150.0,
            cached_input_tokens=500,
            prompt_eval_tokens=100,
            input_tokens_total=600,
            output_tokens=50,
            cache_hit_rate_pct=83.33,
            prompt_eval_ms=125.0,
            eval_ms=1000.0,
            prompt_eval_tok_s=800.0,
            eval_tok_s=50.0,
            finish_reason="stop",
            client_disconnected=False,
        )
    )
    mgr.server_log_path.write_text(
        f"Authorization: Bearer {bearer_secret}\n"
        f"api_key={secret_key}\n"
        "0.10.000.000 I srv  server_run_i: model loaded\n",
        encoding="utf-8",
    )
    mgr.cloudflared_log_path.write_text(f"token={hf_token}\n", encoding="utf-8")
    (mgr.live_dir / "ignore_me.tmp").write_text("temporary\n", encoding="utf-8")

    zip_path = mgr.export_redacted_zip()
    assert zip_path == mgr.live_dir.parent / f"{mgr.run_id}_logs.zip"
    assert zip_path.exists()

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert "run_summary.json" in names
        assert "requests_metrics.jsonl" in names
        assert "llama-server.log" in names
        assert "cloudflared.log" in names
        assert "ignore_me.tmp" not in names

        for name in names:
            content = zf.read(name).decode("utf-8")
            assert secret_key not in content
            assert hf_token not in content
            assert bearer_secret not in content

        summary = json.loads(zf.read("run_summary.json").decode("utf-8"))
        assert summary["run_id"] == mgr.run_id
        assert summary["request_metrics"]["requests_total"] == 1


def test_aggregate_request_metrics_guards_near_zero_duration_and_single_token() -> None:
    metrics = [
        RequestMetric(
            ts_utc="2026-12-06T02:10:00Z",
            endpoint="/v1/chat/completions",
            model="qwen4-35b-a3b",
            stream=True,
            status_code=200,
            ttft_ms=10.0,
            total_duration_ms=10.001,
            cached_input_tokens=0,
            prompt_eval_tokens=1,
            input_tokens_total=1,
            output_tokens=1,
            prompt_eval_ms=0.001,
            eval_ms=0.001,
            prompt_eval_tok_s=1_000_000.0,
            eval_tok_s=1_000_000.0,
            finish_reason="stop",
            client_disconnected=False,
        ),
        RequestMetric(
            ts_utc="2026-12-06T02:11:00Z",
            endpoint="/v1/chat/completions",
            model="qwen4-35b-a3b",
            stream=True,
            status_code=200,
            ttft_ms=20.0,
            total_duration_ms=40.0,
            cached_input_tokens=0,
            prompt_eval_tokens=10,
            input_tokens_total=10,
            output_tokens=5,
            prompt_eval_ms=49.9,
            eval_ms=49.9,
            prompt_eval_tok_s=200.4,
            eval_tok_s=100.2,
            finish_reason="stop",
            client_disconnected=False,
        ),
    ]
    agg = aggregate_request_metrics(metrics)

    assert agg["prompt_eval_tok_s"] == {"weighted_avg": None, "min": None, "max": None}
    assert agg["eval_tok_s"] == {"weighted_avg": None, "min": None, "max": None}
    assert agg["output_tokens_total"] == 6
    assert agg["prompt_eval_tokens_total"] == 11


def test_parse_llama_server_metrics_mtp_draft_acceptance() -> None:
    log_text = (
        "slot update_slots: id 0 | task 1 | draft acceptance = 0.61926 "
        "( 2077 accepted /  3354 generated), mean len =  2.86\n"
        "slot update_slots: id 0 | task 2 | draft acceptance = 0.50000 "
        "(  100 accepted /   200 generated), mean len =  2.50\n"
    )
    metrics = parse_llama_server_metrics(log_text)
    assert metrics.mtp_accepted_tokens_total == 2177
    assert metrics.mtp_generated_tokens_total == 3554
    assert metrics.mtp_acceptance_rate_avg == round(2177 / 3554, 5)
    assert metrics.mtp_mean_len_avg == round((2.86 + 2.50) / 2.0, 3)

    empty_metrics = parse_llama_server_metrics("slot release: id 0 | task 1")
    assert empty_metrics.mtp_accepted_tokens_total == 0
    assert empty_metrics.mtp_generated_tokens_total == 0
    assert empty_metrics.mtp_acceptance_rate_avg is None
    assert empty_metrics.mtp_mean_len_avg is None


def test_session_log_manager_stores_hardware_and_resource_snapshots(tmp_path: Path) -> None:
    meta = RunMetadata(
        run_id="20261206_220000_test_l4_24gb",
        started_at_utc="2026-12-06T22:00:00Z",
        gpu_name="NVIDIA L4",
        gpu_vram_mb=23034,
        gpu_tier="l4_24gb",
        model_id="test/model",
        model_slug="test/model",
        quant="IQ3_S",
        mode="single",
        use_drive=False,
        prefer_local_ssd=True,
        llama_release_tag="latest",
    )
    mgr = SessionLogManager(
        metadata=meta,
        live_root=tmp_path / "live",
        storage_logs_dir=None,
        register_atexit=False,
    )
    mgr.set_hardware_profile({"cpu": {"model": "Xeon"}, "ram": {"total_gb": 53.0}})
    mgr.record_resource_snapshot("startup", {"ram": {"used_gb": 2.1}, "gpu": {"vram_used_mb": 0}})
    mgr.record_resource_snapshot(
        "before_stop", {"ram": {"used_gb": 10.0}, "gpu": {"vram_used_mb": 21913}}
    )
    summary = mgr.build_summary(status="stopped")
    assert summary["hardware"]["ram"]["total_gb"] == 53.0
    assert summary["resource_snapshots"]["startup"]["ram"]["used_gb"] == 2.1
    assert summary["resource_snapshots"]["before_stop"]["gpu"]["vram_used_mb"] == 21913


def test_summary_includes_engine_defaulting_to_llama_cpp(tmp_path: Path) -> None:
    from dataclasses import replace

    def summary(meta: RunMetadata) -> dict:
        mgr = SessionLogManager(
            metadata=meta,
            live_root=tmp_path / meta.engine,
            storage_logs_dir=None,
            register_atexit=False,
        )
        return mgr.build_summary()

    meta = _sample_metadata()
    assert summary(meta)["engine"] == "llama.cpp"
    assert summary(replace(meta, engine="strata"))["engine"] == "strata"


def test_strata_server_log_is_named_after_strata(tmp_path: Path) -> None:
    from dataclasses import replace

    mgr = SessionLogManager(
        metadata=replace(_sample_metadata(), engine="strata"),
        live_root=tmp_path,
        storage_logs_dir=None,
        register_atexit=False,
    )
    assert mgr.server_log_path.name == "strata-launch.log"
    mgr.server_log_path.write_text("first\n", encoding="utf-8")
    mgr.next_server_log_path()
    assert (mgr.live_dir / "strata-launch.restart-1.log").exists()


def test_sync_copies_engine_logs_redacted_and_records_engine_metrics(tmp_path: Path) -> None:
    state = tmp_path / "state"
    (state / "launch").mkdir(parents=True)
    (state / "launch" / "m-128k.engine.log").write_text("DONE key=super-secret\n", encoding="utf-8")
    (state / "launch" / "m-128k.json").write_text("{}", encoding="utf-8")
    mgr = SessionLogManager(
        metadata=_sample_metadata(),
        live_root=tmp_path / "live",
        storage_logs_dir=tmp_path / "drive",
        secrets_to_redact=("super-secret",),
        register_atexit=False,
    )
    mgr.add_external_logs(state / "launch", "*.log", prefix="strata-")
    mgr.add_external_logs(state / "launch", "*.json", prefix="strata-")
    mgr.add_external_logs(state / "missing", "*.log", prefix="strata-")
    metrics = {"engine": {"model": "m"}, "totals": {"output_tokens": 10}, "history": {"x": [1]}}
    mgr.set_engine_metrics_source(lambda: metrics)

    assert mgr.sync(phase="final")

    copied = mgr.live_dir / "strata-m-128k.engine.log"
    assert copied.read_text(encoding="utf-8") == "DONE key=***REDACTED***\n"
    assert (mgr.mirror_dir / "strata-m-128k.json").exists()
    assert "super-secret" not in (mgr.mirror_dir / "strata-m-128k.engine.log").read_text("utf-8")
    assert json.loads((mgr.live_dir / "engine_metrics.json").read_text("utf-8")) == metrics
    summary = json.loads(mgr.summary_path.read_text("utf-8"))
    assert summary["engine_metrics"] == {"engine": {"model": "m"}, "totals": {"output_tokens": 10}}


def test_failed_engine_metrics_keep_the_last_reading(tmp_path: Path) -> None:
    mgr = SessionLogManager(
        metadata=_sample_metadata(),
        live_root=tmp_path,
        storage_logs_dir=None,
        register_atexit=False,
    )
    readings = iter([{"totals": {"output_tokens": 5}}, None])
    mgr.set_engine_metrics_source(lambda: next(readings))
    mgr.sync()
    mgr.sync()
    summary = json.loads(mgr.summary_path.read_text("utf-8"))
    assert summary["engine_metrics"] == {"totals": {"output_tokens": 5}}


def test_sync_survives_an_unreadable_engine_log_folder(tmp_path: Path, monkeypatch) -> None:
    mgr = SessionLogManager(
        metadata=_sample_metadata(),
        live_root=tmp_path,
        storage_logs_dir=None,
        register_atexit=False,
    )
    (tmp_path / "state").mkdir()
    mgr.add_external_logs(tmp_path / "state", "*.log")

    def boom(self, pattern):
        raise PermissionError("state folder unreadable")

    monkeypatch.setattr(Path, "glob", boom)
    assert mgr.finalize() is True
    assert mgr.summary_path.exists()


def test_redact_text_masks_strata_and_tunnel_env_vars() -> None:
    raw = "LLAMA_API_KEY=llama_sec STRATA_API_KEY=strata_sec TUNNEL_TOKEN=cf_tok_sec"
    redacted = redact_text(raw, ())
    assert "llama_sec" not in redacted
    assert "strata_sec" not in redacted
    assert "cf_tok_sec" not in redacted
    assert "LLAMA_API_KEY=***REDACTED***" in redacted
    assert "STRATA_API_KEY=***REDACTED***" in redacted
    assert "TUNNEL_TOKEN=***REDACTED***" in redacted


def test_session_log_manager_sync_uses_atomic_writes_for_all_logs(
    tmp_path: Path, monkeypatch
) -> None:
    mgr = SessionLogManager(
        metadata=_sample_metadata(),
        live_root=tmp_path / "live",
        storage_logs_dir=tmp_path / "drive",
        register_atexit=False,
    )
    mgr.server_log_path.write_text("STRATA_API_KEY=secret_value\n", encoding="utf-8")
    mgr.record_event("started")

    written_targets: list[Path] = []
    orig_atomic = logging_mgr._atomic_write_text

    def spy_atomic(dest: Path, content: str) -> None:
        written_targets.append(dest)
        orig_atomic(dest, content)

    monkeypatch.setattr(logging_mgr, "_atomic_write_text", spy_atomic)
    assert mgr.sync() is True
    names = {p.name for p in written_targets if p.parent == mgr.mirror_dir}
    assert {"run_summary.json", "llama-server.log", "session_events.jsonl"} <= names
    assert "secret_value" not in (mgr.mirror_dir / "llama-server.log").read_text("utf-8")


def test_session_log_manager_concurrent_counters_and_events(tmp_path: Path) -> None:
    mgr = SessionLogManager(
        metadata=_sample_metadata(),
        live_root=tmp_path,
        storage_logs_dir=None,
        register_atexit=False,
    )

    def worker(worker_id: int) -> None:
        for i in range(25):
            mgr.increment_counter("requests")
            mgr.record_event("tick", details={"w": worker_id, "i": i})

    threads = [threading.Thread(target=worker, args=(idx,)) for idx in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    summary = mgr.build_summary()
    assert summary["counters"]["requests"] == 100
    lines = mgr.events_log_path.read_text("utf-8").splitlines()
    assert len(lines) == 100
    assert all(json.loads(line)["event"] == "tick" for line in lines)


def test_strata_version_and_compact_engine_metrics_in_summary_and_index(tmp_path: Path) -> None:
    from dataclasses import replace

    meta = replace(_sample_metadata(), engine="strata", strata_version="0.2.44")
    mgr = SessionLogManager(
        metadata=meta,
        live_root=tmp_path / "live",
        storage_logs_dir=tmp_path / "drive",
        register_atexit=False,
    )
    metrics = {
        "engine": {"model": "qwen4", "expert_slots": 48, "experts": 64},
        "totals": {"requests": 3, "output_tokens": 250},
        "conversation_cache": {"parked": 1, "restored": 2, "evicted": 0},
        "hardware": {"gpu_util": 92},
        "quality": {"telemetry": "full"},
        "rates": {"output_tok_s": 55.2},
        "requests": [{"prompt": "huge payload"}] * 20,
        "history": {"x": [1, 2, 3]},
        "activity": {"events": [{"a": 1}]},
    }
    mgr.set_engine_metrics_source(lambda: metrics)

    assert mgr.sync(phase="startup", status="running") is True
    summary = json.loads(mgr.summary_path.read_text("utf-8"))
    assert summary["strata_version"] == "0.2.44"
    assert summary["engine"] == "strata"
    em = summary["engine_metrics"]
    assert em["engine"] == {"model": "qwen4", "expert_slots": 48, "experts": 64}
    assert em["totals"] == {"requests": 3, "output_tokens": 250}
    assert em["conversation_cache"] == {"parked": 1, "restored": 2, "evicted": 0}
    assert em["hardware"] == {"gpu_util": 92}
    assert em["quality"] == {"telemetry": "full"}
    assert em["rates"] == {"output_tok_s": 55.2}
    assert "requests" not in em
    assert "history" not in em
    assert "activity" not in em

    index_row = json.loads(mgr.index_path.read_text("utf-8").splitlines()[-1])
    assert index_row["engine"] == "strata"
    assert index_row["strata_version"] == "0.2.44"
    assert index_row["engine_metrics"] == {
        "totals": {"requests": 3, "output_tokens": 250},
        "conversation_cache": {"parked": 1, "restored": 2, "evicted": 0},
    }


def test_strata_version_defaults_none_and_skips_llama_regex_parsing(
    tmp_path: Path, monkeypatch
) -> None:
    from dataclasses import replace

    meta = replace(_sample_metadata(), engine="strata")
    assert meta.strata_version is None
    mgr = SessionLogManager(
        metadata=meta,
        live_root=tmp_path / "live",
        storage_logs_dir=tmp_path / "drive",
        register_atexit=False,
    )
    mgr.server_log_path.write_text(
        "0.10.000.000 I srv  server_run_i: model loaded\n"
        "eval time = 500.00 ms / 25 tokens (20.00 ms per token, 50.00 tokens per second)\n",
        encoding="utf-8",
    )

    def _boom(_text: str) -> LlamaLogMetrics:
        raise AssertionError("parse_llama_server_metrics must not run for strata engine")

    monkeypatch.setattr(logging_mgr, "parse_llama_server_metrics", _boom)
    assert mgr.sync(phase="startup", status="running") is True
    summary = json.loads(mgr.summary_path.read_text("utf-8"))
    assert summary["strata_version"] is None
    assert summary["llama_metrics"]["eval_tok_s_avg"] is None
    assert summary["llama_metrics"]["tasks_completed"] == 0
    index_row = json.loads(mgr.index_path.read_text("utf-8").splitlines()[-1])
    assert index_row["engine"] == "strata"
    assert index_row["strata_version"] is None
    assert index_row["engine_metrics"] is None


def test_sync_skips_double_redaction_and_unchanged_mirror_writes(
    tmp_path: Path, monkeypatch
) -> None:
    state = tmp_path / "state"
    (state / "launch").mkdir(parents=True)
    ext_log = state / "launch" / "m.engine.log"
    ext_log.write_text("READY key=super-secret\n", encoding="utf-8")

    mgr = SessionLogManager(
        metadata=_sample_metadata(),
        live_root=tmp_path / "live",
        storage_logs_dir=tmp_path / "drive",
        secrets_to_redact=("super-secret",),
        register_atexit=False,
    )
    mgr.add_external_logs(state / "launch", "*.log", prefix="strata-")
    mgr.server_log_path.write_text("server ok\n", encoding="utf-8")
    mgr.cloudflared_log_path.write_text("tunnel ok\n", encoding="utf-8")

    redact_calls: list[str] = []
    orig_redact = logging_mgr.redact_text

    def spy_redact(text: str, secrets_list) -> str:
        redact_calls.append(text)
        return orig_redact(text, secrets_list)

    mirror_writes: list[str] = []
    orig_atomic = logging_mgr._atomic_write_text

    def spy_atomic(dest: Path, content: str) -> None:
        if dest.parent == mgr.mirror_dir:
            mirror_writes.append(dest.name)
        orig_atomic(dest, content)

    monkeypatch.setattr(logging_mgr, "redact_text", spy_redact)
    monkeypatch.setattr(logging_mgr, "_atomic_write_text", spy_atomic)

    assert mgr.sync(phase="periodic") is True
    ext_redactions = [t for t in redact_calls if "READY key=" in t]
    assert len(ext_redactions) == 1
    assert {
        "strata-m.engine.log",
        "llama-server.log",
        "cloudflared.log",
        "run_summary.json",
    } <= set(mirror_writes)

    redact_calls.clear()
    mirror_writes.clear()
    assert mgr.sync(phase="periodic") is True
    assert mirror_writes == []
    assert [t for t in redact_calls if "READY key=" in t] == []
    assert [t for t in redact_calls if "server ok" in t] == []
    assert [t for t in redact_calls if "tunnel ok" in t] == []

    redact_calls.clear()
    mirror_writes.clear()
    mgr.cloudflared_log_path.write_text("new line with super-secret!\n", encoding="utf-8")
    assert mgr.sync(phase="periodic") is True
    assert mirror_writes == ["cloudflared.log"]
    mirrored_cf = (mgr.mirror_dir / "cloudflared.log").read_text("utf-8")
    assert "super-secret" not in mirrored_cf
    assert "***REDACTED***" in mirrored_cf

    mirror_writes.clear()
    (mgr.live_dir / "strata-m.engine.log").write_text(
        "tampered super-secret extra line\n", encoding="utf-8"
    )
    assert mgr.sync(phase="periodic") is True
    assert "strata-m.engine.log" in mirror_writes
    assert "super-secret" not in (mgr.mirror_dir / "strata-m.engine.log").read_text("utf-8")


def test_record_event_engine_ready_populates_strata_version(tmp_path: Path) -> None:
    mgr = SessionLogManager(
        metadata=_sample_metadata("20261227_013516_strata_ver"),
        live_root=tmp_path / "live",
        storage_logs_dir=None,
        register_atexit=False,
    )
    mgr.record_event(
        "engine_ready",
        phase="startup",
        details={"engine": "strata", "version": "strata 0.2.44 (build 0.1.96)"},
    )
    assert mgr.build_summary()["strata_version"] == "strata 0.2.44 (build 0.1.96)"
