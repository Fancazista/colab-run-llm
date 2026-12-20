from __future__ import annotations

import importlib.util
import io
import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "bench_colab.py"


def _load_bench_module() -> Any:
    spec = importlib.util.spec_from_file_location("bench_colab", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bench_colab"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_encode_decode_payload_roundtrip() -> None:
    mod = _load_bench_module()
    cfg = mod.BenchConfig(
        profile="unsloth/medgemma-2-e4b-it",
        gpu="T4",
        mode="single",
        engine="llama.cpp",
        max_tokens=128,
    )
    decoded = mod.decode_payload(mod.encode_payload(cfg))
    assert decoded == cfg


def test_validate_preflight_supported_t4_llama() -> None:
    mod = _load_bench_module()
    cfg = mod.BenchConfig(profile="unsloth/medgemma-2-e4b-it", gpu="T4", engine="llama.cpp")
    res = mod.validate_preflight(cfg)
    assert res.supported_tiers == ("t4_16gb",)
    assert res.warnings == ()


def test_validate_preflight_a100_warns_when_only_80gb_supported() -> None:
    mod = _load_bench_module()
    cfg = mod.BenchConfig(
        profile="huihui-ai/glm-5.3-flash-abliterated",
        gpu="A100",
        mode="single",
        engine="llama.cpp",
    )
    res = mod.validate_preflight(cfg)
    assert res.supported_tiers == ("a100_80gb",)
    assert any("a100_80gb" in w for w in res.warnings)


def test_validate_preflight_rejects_strata_incompatible_profile() -> None:
    mod = _load_bench_module()
    cfg = mod.BenchConfig(
        profile="unsloth/medgemma-2-e4b-it",
        gpu="T4",
        engine="strata",
    )
    with pytest.raises(ValueError, match="cannot run on --gpu T4"):
        mod.validate_preflight(cfg)


def test_validate_preflight_rejects_unknown_gpu() -> None:
    mod = _load_bench_module()
    cfg = mod.BenchConfig(profile="unsloth/medgemma-2-e4b-it", gpu="G4")
    with pytest.raises(ValueError, match="Unsupported --gpu"):
        mod.validate_preflight(cfg)


def test_build_colab_run_cmd_never_passes_keep_and_places_auth_first() -> None:
    mod = _load_bench_module()
    cfg = mod.BenchConfig(profile="unsloth/medgemma-2-e4b-it", gpu="T4")
    cmd_oauth = mod.build_colab_run_cmd(
        cfg, auth="oauth2", session_name="bench-abcd1234", timeout_s=900, colab_bin="colab"
    )
    assert cmd_oauth[0:8] == [
        "colab",
        "run",
        "--gpu",
        "T4",
        "-s",
        "bench-abcd1234",
        "--timeout",
        "900",
    ]
    assert "--keep" not in cmd_oauth
    assert "--remote-payload" in cmd_oauth

    cmd_adc = mod.build_colab_run_cmd(
        cfg, auth="adc", session_name="bench-abcd1234", colab_bin="colab"
    )
    assert cmd_adc[0:9] == [
        "colab",
        "--auth=adc",
        "run",
        "--gpu",
        "T4",
        "-s",
        "bench-abcd1234",
        "--timeout",
        "1800",
    ]
    assert "--keep" not in cmd_adc


def test_build_colab_stop_cmd() -> None:
    mod = _load_bench_module()
    assert mod.build_colab_stop_cmd("bench-deadbeef", auth="oauth2", colab_bin="colab") == [
        "colab",
        "stop",
        "-s",
        "bench-deadbeef",
    ]
    assert mod.build_colab_stop_cmd("bench-deadbeef", auth="adc", colab_bin="colab") == [
        "colab",
        "--auth=adc",
        "stop",
        "-s",
        "bench-deadbeef",
    ]


def test_extract_sentinel_json_ignores_tqdm_noise() -> None:
    mod = _load_bench_module()
    noisy = (
        "Fetching 0 files: 0it [00:00, ?it/s]\n"
        f"{mod.JSON_START_SENTINEL}\n"
        '{"run_id": "r1", "ok": true}\n'
        f"{mod.JSON_END_SENTINEL}\n"
        "trailing noise\n"
    )
    extracted = mod.extract_sentinel_json(noisy)
    assert json.loads(extracted) == {"run_id": "r1", "ok": True}


def test_extract_sentinel_json_raises_on_empty() -> None:
    mod = _load_bench_module()
    with pytest.raises(ValueError, match="No benchmark JSON payload"):
        mod.extract_sentinel_json("   \n")


def test_run_colab_streaming_stops_session_on_interrupt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_bench_module()
    stopped_cmds: list[list[str]] = []

    class _FakeProc:
        def __init__(self) -> None:
            self.stdout = iter([])
            self.stderr = iter([])
            self.terminated = False

        def wait(self, timeout: float | None = None) -> int:
            if not self.terminated:
                raise KeyboardInterrupt
            return 0

        def terminate(self) -> None:
            self.terminated = True

        def kill(self) -> None:
            self.terminated = True

    monkeypatch.setattr(mod.subprocess, "Popen", lambda *a, **kw: _FakeProc())
    monkeypatch.setattr(
        mod.subprocess,
        "run",
        lambda cmd, check=False: stopped_cmds.append(list(cmd)),
    )
    rc, out = mod.run_colab_streaming(
        ["colab", "run"],
        session_name="bench-12345678",
        auth="adc",
        colab_bin="colab",
    )
    assert rc == 130
    assert out == ""
    assert stopped_cmds == [["colab", "--auth=adc", "stop", "-s", "bench-12345678"]]


def test_run_colab_streaming_routes_non_sentinel_stdout_to_stderr(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_bench_module()

    class _FakeProc:
        def __init__(self) -> None:
            self.stdout = iter(
                [
                    "tqdm noise\n",
                    f"{mod.JSON_START_SENTINEL}\n",
                    '{"passed": true}\n',
                    f"{mod.JSON_END_SENTINEL}\n",
                ]
            )
            self.stderr = iter(["[bench 1/6 bootstrap] ok\n"])

        def wait(self, timeout: float | None = None) -> int:
            return 0

    monkeypatch.setattr(mod.subprocess, "Popen", lambda *a, **kw: _FakeProc())
    rc, raw_out = mod.run_colab_streaming(
        ["colab", "run"],
        session_name="bench-abc",
        auth="oauth2",
        colab_bin="colab",
    )
    assert rc == 0
    assert json.loads(mod.extract_sentinel_json(raw_out)) == {"passed": True}
    err = capsys.readouterr().err
    assert "tqdm noise" in err
    assert "[bench 1/6 bootstrap] ok" in err


def test_main_dry_run_outputs_valid_json_without_colab_cli(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    mod = _load_bench_module()
    monkeypatch.setattr(mod.shutil, "which", lambda _name: None)
    out_file = tmp_path / "dry.json"
    rc = mod.main(
        [
            "--profile",
            "unsloth/medgemma-2-e4b-it",
            "--gpu",
            "T4",
            "--dry-run",
            "--out",
            str(out_file),
        ]
    )
    assert rc == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["dry_run"] is True
    assert captured["colab_installed"] is False
    assert captured["supported_tiers"] == ["t4_16gb"]
    assert captured["config"]["prompt"] == mod.DEFAULT_PROMPT
    assert out_file.is_file()


def test_main_missing_colab_cli_fails_fast_with_official_url(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_bench_module()
    monkeypatch.setattr(mod.shutil, "which", lambda _name: None)
    rc = mod.main(["--profile", "unsloth/medgemma-2-e4b-it", "--gpu", "T4"])
    assert rc == 1
    err = capsys.readouterr().err
    assert mod.COLAB_CLI_REPO_URL in err
    assert "uv tool install google-colab-cli" in err


def test_main_requires_profile_and_gpu(capsys: pytest.CaptureFixture[str]) -> None:
    mod = _load_bench_module()
    rc = mod.main([])
    assert rc == 2
    assert "--profile and --gpu are required" in capsys.readouterr().err


def test_main_prompt_preset_medical(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_bench_module()
    monkeypatch.setattr(mod.shutil, "which", lambda _name: None)
    rc = mod.main(
        [
            "--profile",
            "unsloth/medgemma-2-e4b-it",
            "--gpu",
            "T4",
            "--prompt-preset",
            "medical",
            "--dry-run",
        ]
    )
    assert rc == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["config"]["prompt_source"] == "preset:medical"
    assert captured["config"]["prompt"] == mod.PROMPT_PRESETS["medical"]


def test_main_prompt_stdin_and_file(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    mod = _load_bench_module()
    monkeypatch.setattr(mod.shutil, "which", lambda _name: None)
    monkeypatch.setattr(mod.sys, "stdin", io.StringIO("Custom stdin prompt"))
    rc = mod.main(
        [
            "--profile",
            "unsloth/medgemma-2-e4b-it",
            "--gpu",
            "T4",
            "--prompt",
            "-",
            "--dry-run",
        ]
    )
    assert rc == 0
    out_stdin = json.loads(capsys.readouterr().out)
    assert out_stdin["config"]["prompt_source"] == "stdin"
    assert out_stdin["config"]["prompt"] == "Custom stdin prompt"

    prompt_file = tmp_path / "case.txt"
    prompt_file.write_text("Custom file prompt", encoding="utf-8")
    rc = mod.main(
        [
            "--profile",
            "unsloth/medgemma-2-e4b-it",
            "--gpu",
            "T4",
            "--prompt-file",
            str(prompt_file),
            "--dry-run",
        ]
    )
    assert rc == 0
    out_file = json.loads(capsys.readouterr().out)
    assert out_file["config"]["prompt_source"] == "file:case.txt"
    assert out_file["config"]["prompt"] == "Custom file prompt"


def test_main_prompt_mutual_exclusion_and_empty_rejected(
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_bench_module()
    rc = mod.main(
        [
            "--profile",
            "unsloth/medgemma-2-e4b-it",
            "--gpu",
            "T4",
            "--prompt-preset",
            "medical",
            "--prompt",
            "hello",
            "--dry-run",
        ]
    )
    assert rc == 2
    assert "at most one of" in capsys.readouterr().err

    rc = mod.main(
        [
            "--profile",
            "unsloth/medgemma-2-e4b-it",
            "--gpu",
            "T4",
            "--prompt",
            "   ",
            "--dry-run",
        ]
    )
    assert rc == 2
    assert "must not be empty" in capsys.readouterr().err


def test_stream_completion_benchmark_captures_stats() -> None:
    mod = _load_bench_module()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            if length:
                self.rfile.read(length)
            body = (
                b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
                b'data: {"choices":[{"delta":{"content":" world"},"finish_reason":"stop"}],'
                b'"timings":{"prompt_n":12,"prompt_ms":100.0,"prompt_per_second":120.0,'
                b'"predicted_n":4,"predicted_ms":80.0,"predicted_per_second":50.0}}\n\n'
                b"data: [DONE]\n\n"
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        result = mod._stream_completion_benchmark(
            host="127.0.0.1",
            port=port,
            api_key="k",
            model_id="stub",
            prompt="hi",
            max_tokens=32,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)

    assert result["status_code"] == 200
    assert result["prompt_tokens"] == 12
    assert result["output_tokens"] == 4
    assert result["prompt_eval_tok_s"] == 120.0
    assert result["eval_tok_s"] == 50.0
    assert result["finish_reason"] == "stop"
    assert result["ttft_ms"] is not None


def test_encode_decode_payload_roundtrip_with_strata_overrides() -> None:
    mod = _load_bench_module()
    cfg = mod.BenchConfig(
        profile="ista-daslab/qwen4-35b-a3b-gsq-rco",
        gpu="T4",
        mode="single",
        engine="strata",
        strata_set=("STRATA_SPEC_GUMBEL=1", "STRATA_NV8211=1"),
        strata_context=32768,
        strata_kv="q4_0",
    )
    decoded = mod.decode_payload(mod.encode_payload(cfg))
    assert decoded == cfg


def test_decode_payload_accepts_list_strata_set() -> None:
    import base64

    mod = _load_bench_module()
    raw = json.dumps(
        {
            "profile": "ista-daslab/qwen4-35b-a3b-gsq-rco",
            "gpu": "T4",
            "engine": "strata",
            "strata_set": ["STRATA_SPEC_GUMBEL=1"],
            "strata_context": 65536,
            "strata_kv": "k8v4",
        }
    ).encode("utf-8")
    encoded = base64.urlsafe_b64encode(raw).decode("ascii")
    decoded = mod.decode_payload(encoded)
    assert decoded.strata_set == ("STRATA_SPEC_GUMBEL=1",)
    assert decoded.strata_context == 65536
    assert decoded.strata_kv == "k8v4"


def test_apply_strata_overrides_replaces_existing_key_and_updates_ctx_kv() -> None:
    mod = _load_bench_module()
    src_dir = REPO_ROOT / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    from colab_llm.hardware import parse_nvidia_smi
    from colab_llm.profiles import resolve_profile

    gpu = parse_nvidia_smi("Tesla T4, 15360, 7.5, 580.82.07")
    profile = resolve_profile(
        model_slug="ista-daslab/qwen4-35b-a3b-gsq-rco",
        gpu=gpu,
        mode="single",
        profiles_dir=REPO_ROOT / "profiles",
        engine="strata",
    )
    cfg = mod.BenchConfig(
        profile="ista-daslab/qwen4-35b-a3b-gsq-rco",
        gpu="T4",
        engine="strata",
        strata_set=("STRATA_SPEC_COST=0", "STRATA_SPEC_GUMBEL=1"),
        strata_context=32768,
        strata_kv="q4_0",
    )
    updated = mod.apply_strata_overrides(profile, cfg)
    assert updated.ctx_size == 32768
    assert updated.strata is not None
    assert updated.strata.kv == "q4_0"
    assert updated.strata.set_args == ("STRATA_SPEC_COST=0", "STRATA_SPEC_GUMBEL=1")


def test_validate_preflight_rejects_strata_overrides_on_llama_cpp() -> None:
    mod = _load_bench_module()
    cfg = mod.BenchConfig(
        profile="unsloth/medgemma-2-e4b-it",
        gpu="T4",
        engine="llama.cpp",
        strata_kv="q4_0",
    )
    with pytest.raises(ValueError, match="require --engine strata"):
        mod.validate_preflight(cfg)


def test_validate_preflight_rejects_bad_strata_set_and_context() -> None:
    mod = _load_bench_module()
    bad_set = mod.BenchConfig(
        profile="ista-daslab/qwen4-35b-a3b-gsq-rco",
        gpu="T4",
        engine="strata",
        strata_set=("NO_EQUALS",),
    )
    with pytest.raises(ValueError, match="KEY=VAL"):
        mod.validate_preflight(bad_set)

    bad_ctx = mod.BenchConfig(
        profile="ista-daslab/qwen4-35b-a3b-gsq-rco",
        gpu="T4",
        engine="strata",
        strata_context=128,
    )
    with pytest.raises(ValueError, match="--strata-context"):
        mod.validate_preflight(bad_ctx)


def test_main_strata_overrides_and_out_dir_timestamp(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    mod = _load_bench_module()
    monkeypatch.setattr(mod.shutil, "which", lambda _name: None)
    out_dir = tmp_path / "benchmarks"
    rc = mod.main(
        [
            "--profile",
            "ista-daslab/qwen4-35b-a3b-gsq-rco",
            "--gpu",
            "T4",
            "--engine",
            "strata",
            "--strata-kv",
            "q4_0",
            "--strata-context",
            "32768",
            "--strata-set",
            "STRATA_SPEC_GUMBEL=1",
            "--strata-set",
            "STRATA_NV8211=1",
            "--out-dir",
            str(out_dir),
            "--dry-run",
        ]
    )
    assert rc == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["config"]["strata_kv"] == "q4_0"
    assert captured["config"]["strata_context"] == 32768
    assert captured["config"]["strata_set"] == [
        "STRATA_SPEC_GUMBEL=1",
        "STRATA_NV8211=1",
    ]
    files = list(out_dir.glob("*.json"))
    assert len(files) == 1
    assert re.fullmatch(r"\d{8}_\d{6}_t4-qwen4-35b-a3b-gsq-rco-strata\.json", files[0].name)


def test_main_rejects_both_out_and_out_dir(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    mod = _load_bench_module()
    rc = mod.main(
        [
            "--profile",
            "ista-daslab/qwen4-35b-a3b-gsq-rco",
            "--gpu",
            "T4",
            "--engine",
            "strata",
            "--out",
            str(tmp_path / "a.json"),
            "--out-dir",
            str(tmp_path / "dir"),
            "--dry-run",
        ]
    )
    assert rc == 2
    assert "at most one of --out or --out-dir" in capsys.readouterr().err


def test_encode_decode_payload_roundtrip_with_env() -> None:
    mod = _load_bench_module()
    cfg = mod.BenchConfig(
        profile="ista-daslab/qwen4-35b-a3b-gsq-rco",
        gpu="T4",
        engine="strata",
        env_vars=(("STRATA_DEBUG", "1"), ("HF_TOKEN", "hf_secret_123")),
    )
    decoded = mod.decode_payload(mod.encode_payload(cfg))
    assert decoded == cfg


def test_resolve_env_entries_reads_os_environ_and_validates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_bench_module()
    monkeypatch.setenv("HF_TOKEN", "hf_from_env")
    resolved = mod.resolve_env_entries(["HF_TOKEN", "FOO=bar=baz"])
    assert resolved == (("HF_TOKEN", "hf_from_env"), ("FOO", "bar=baz"))

    monkeypatch.delenv("MISSING_VAR", raising=False)
    with pytest.raises(ValueError, match="not set in environment"):
        mod.resolve_env_entries(["MISSING_VAR"])

    with pytest.raises(ValueError, match="Invalid --env"):
        mod.resolve_env_entries(["123BAD=val"])


def test_apply_injected_env_sets_environ_and_collects_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_bench_module()
    monkeypatch.delenv("TEST_BENCH_FLAG", raising=False)
    monkeypatch.delenv("TEST_BENCH_TOKEN", raising=False)
    secrets_found = mod.apply_injected_env(
        (("TEST_BENCH_FLAG", "on"), ("TEST_BENCH_TOKEN", "tok_xyz"))
    )
    assert mod.os.environ["TEST_BENCH_FLAG"] == "on"
    assert mod.os.environ["TEST_BENCH_TOKEN"] == "tok_xyz"
    assert secrets_found == ["tok_xyz"]


def test_main_env_masks_secret_in_dry_run_output(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_bench_module()
    monkeypatch.setattr(mod.shutil, "which", lambda _name: None)
    monkeypatch.setenv("HF_TOKEN", "hf_super_secret")
    rc = mod.main(
        [
            "--profile",
            "ista-daslab/qwen4-35b-a3b-gsq-rco",
            "--gpu",
            "T4",
            "--engine",
            "strata",
            "--env",
            "HF_TOKEN",
            "--env",
            "STRATA_SPEC_GUMBEL=1",
            "--dry-run",
        ]
    )
    assert rc == 0
    raw_out = capsys.readouterr().out
    assert "hf_super_secret" not in raw_out
    data = json.loads(raw_out)
    assert data["config"]["env_vars"] == [
        ["HF_TOKEN", "<redacted>"],
        ["STRATA_SPEC_GUMBEL", "1"],
    ]
    payload_idx = data["command"].index("--remote-payload") + 1
    decoded_cmd = mod.decode_payload(data["command"][payload_idx])
    assert decoded_cmd.env_vars == (
        ("HF_TOKEN", "<redacted>"),
        ("STRATA_SPEC_GUMBEL", "1"),
    )
