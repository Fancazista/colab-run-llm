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


def test_needs_strata_tokenizer_gates_on_family_and_build() -> None:
    mod = _load_bench_module()
    src_dir = REPO_ROOT / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    from colab_llm.hardware import parse_nvidia_smi
    from colab_llm.profiles import resolve_profile

    gpu = parse_nvidia_smi("Tesla T4, 15360, 7.5, 580.82.07")
    native_profile = resolve_profile(
        model_slug="sc117/qwen4-35b-a3b-abliterated-strata",
        gpu=gpu,
        mode="single",
        profiles_dir=REPO_ROOT / "profiles",
        engine="strata",
    )
    official_profile = resolve_profile(
        model_slug="ista-daslab/qwen4-35b-a3b-gsq-rco",
        gpu=gpu,
        mode="single",
        profiles_dir=REPO_ROOT / "profiles",
        engine="strata",
    )
    family_only_profile = resolve_profile(
        model_slug="alesha-pro/inkling-2-mini-gsq-rco-uncensored",
        gpu=gpu,
        mode="single",
        profiles_dir=REPO_ROOT / "profiles",
        engine="strata",
    )
    llama_profile = resolve_profile(
        model_slug="unsloth/medgemma-2-e4b-it",
        gpu=gpu,
        mode="single",
        profiles_dir=REPO_ROOT / "profiles",
        engine="llama.cpp",
    )
    assert mod.needs_strata_tokenizer(native_profile) is True
    assert mod.needs_strata_tokenizer(official_profile) is False
    assert mod.needs_strata_tokenizer(family_only_profile) is False
    assert mod.needs_strata_tokenizer(llama_profile) is False


def test_validate_preflight_strata_context_minimum_4096() -> None:
    mod = _load_bench_module()
    too_small = mod.BenchConfig(
        profile="ista-daslab/qwen4-35b-a3b-gsq-rco",
        gpu="T4",
        engine="strata",
        strata_context=4095,
    )
    with pytest.raises(ValueError, match="4096"):
        mod.validate_preflight(too_small)

    exact_min = mod.BenchConfig(
        profile="ista-daslab/qwen4-35b-a3b-gsq-rco",
        gpu="T4",
        engine="strata",
        strata_context=4096,
    )
    res = mod.validate_preflight(exact_min)
    assert res.supported_tiers == ("t4_16gb",)


def test_apply_strata_overrides_parallel_context_is_total_and_help_documents_it() -> None:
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
        mode="parallel",
        profiles_dir=REPO_ROOT / "profiles",
        engine="strata",
    )
    cfg = mod.BenchConfig(
        profile="ista-daslab/qwen4-35b-a3b-gsq-rco",
        gpu="T4",
        mode="parallel",
        engine="strata",
        strata_context=32768,
    )
    updated = mod.apply_strata_overrides(profile, cfg)
    assert updated.parallel == 2
    assert updated.ctx_size == 32768
    assert updated.ctx_per_slot == 16384

    help_text = mod.build_parser().format_help()
    assert ">= 4096" in help_text
    assert "total context" in help_text.lower()
    assert "parallel" in help_text.lower()


def test_check_strata_disk_space_warns_when_tight_and_walks_missing_dir(tmp_path: Path) -> None:
    mod = _load_bench_module()
    probed: list[Path] = []

    def _fake_usage(path: Path) -> Any:
        probed.append(path)
        return type("Usage", (), {"free": 5 * 1024**3})()

    missing_child = tmp_path / "does-not-exist" / "strata-data"
    warn = mod.check_strata_disk_space(10 * 1024**3, missing_child, disk_usage_fn=_fake_usage)
    assert probed == [tmp_path]
    assert warn is not None
    assert "tight disk" in warn.lower()
    assert "5.00 GiB" in warn
    assert "10.00 GiB" in warn

    assert mod.check_strata_disk_space(5 * 1024**3, tmp_path, disk_usage_fn=_fake_usage) is None
    assert mod.check_strata_disk_space(0, tmp_path, disk_usage_fn=_fake_usage) is None


def test_redact_and_mask_strata_set_entries(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_bench_module()
    entries = ("STRATA_SPEC_GUMBEL=1", "STRATA_API_TOKEN=super_secret_tok")
    assert mod.redact_strata_set_entries(entries) == (
        "STRATA_SPEC_GUMBEL=<redacted>",
        "STRATA_API_TOKEN=<redacted>",
    )
    assert mod.mask_strata_set_entries(entries) == (
        "STRATA_SPEC_GUMBEL=1",
        "STRATA_API_TOKEN=<redacted>",
    )

    monkeypatch.setattr(mod.shutil, "which", lambda _name: None)
    rc = mod.main(
        [
            "--profile",
            "ista-daslab/qwen4-35b-a3b-gsq-rco",
            "--gpu",
            "T4",
            "--engine",
            "strata",
            "--strata-set",
            "STRATA_API_TOKEN=super_secret_tok",
            "--strata-set",
            "STRATA_SPEC_GUMBEL=1",
            "--dry-run",
        ]
    )
    assert rc == 0
    raw_out = capsys.readouterr().out
    assert "super_secret_tok" not in raw_out
    data = json.loads(raw_out)
    assert data["config"]["strata_set"] == [
        "STRATA_API_TOKEN=<redacted>",
        "STRATA_SPEC_GUMBEL=1",
    ]
    payload_idx = data["command"].index("--remote-payload") + 1
    decoded_cmd = mod.decode_payload(data["command"][payload_idx])
    assert decoded_cmd.strata_set == (
        "STRATA_API_TOKEN=<redacted>",
        "STRATA_SPEC_GUMBEL=1",
    )


def test_stream_completion_benchmark_preserves_falsy_zero_tokens() -> None:
    mod = _load_bench_module()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            if length:
                self.rfile.read(length)
            body = (
                b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n'
                b'data: {"choices":[{"delta":{"content":"b"}}]}\n\n'
                b'data: {"choices":[{"delta":{"content":"c"},"finish_reason":"stop"}],'
                b'"timings":{"prompt_n":0,"predicted_n":0},'
                b'"usage":{"prompt_tokens":15,"completion_tokens":3}}\n\n'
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

    assert result["prompt_tokens"] == 0
    assert result["output_tokens"] == 0
    assert result["eval_tok_s"] is None


def test_stream_completion_benchmark_fallback_eval_tok_s_guards_min_eval_ms() -> None:
    import time

    mod = _load_bench_module()
    chunks_to_send: list[tuple[float, bytes]] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            if length:
                self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            for delay, chunk in chunks_to_send:
                if delay > 0:
                    time.sleep(delay)
                self.wfile.write(chunk)
                self.wfile.flush()

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # Case 1: fast burst < 50ms -> eval_tok_s must stay None
        chunks_to_send[:] = [
            (0.0, b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n'),
            (
                0.0,
                b'data: {"choices":[{"delta":{"content":"b"},"finish_reason":"stop"}],'
                b'"usage":{"prompt_tokens":5,"completion_tokens":2}}\n\n'
                b"data: [DONE]\n\n",
            ),
        ]
        fast = mod._stream_completion_benchmark(
            host="127.0.0.1",
            port=port,
            api_key="k",
            model_id="stub",
            prompt="hi",
            max_tokens=32,
        )
        assert fast["eval_tok_s"] is None

        # Case 2: 1 token even with >= 50ms elapsed -> eval_tok_s must stay None
        chunks_to_send[:] = [
            (0.0, b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n'),
            (
                0.07,
                b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],'
                b'"usage":{"prompt_tokens":5,"completion_tokens":1}}\n\n'
                b"data: [DONE]\n\n",
            ),
        ]
        single_tok = mod._stream_completion_benchmark(
            host="127.0.0.1",
            port=port,
            api_key="k",
            model_id="stub",
            prompt="hi",
            max_tokens=32,
        )
        assert single_tok["eval_tok_s"] is None

        # Case 3: >= 2 tokens and >= 50ms elapsed -> finite fallback computed
        chunks_to_send[:] = [
            (0.0, b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n'),
            (
                0.07,
                b'data: {"choices":[{"delta":{"content":"b"},"finish_reason":"stop"}],'
                b'"usage":{"prompt_tokens":5,"completion_tokens":2}}\n\n'
                b"data: [DONE]\n\n",
            ),
        ]
        slow = mod._stream_completion_benchmark(
            host="127.0.0.1",
            port=port,
            api_key="k",
            model_id="stub",
            prompt="hi",
            max_tokens=32,
        )
        assert slow["eval_tok_s"] is not None
        assert 5.0 < slow["eval_tok_s"] < 50.0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


@pytest.mark.parametrize(
    ("profile_slug", "expect_tokenizer"),
    [
        ("ista-daslab/qwen4-35b-a3b-gsq-rco", False),
        ("sc117/qwen4-35b-a3b-abliterated-strata", True),
    ],
)
def test_run_remote_benchmark_strata_fixes(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    profile_slug: str,
    expect_tokenizer: bool,
) -> None:
    import types

    mod = _load_bench_module()
    src_dir = REPO_ROOT / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from colab_llm.hardware import parse_nvidia_smi
    from colab_llm.storage import ModelPathResult

    gpu = parse_nvidia_smi("Tesla T4, 15360, 7.5, 580.82.07")
    calls: dict[str, Any] = {
        "detect_gpu": 0,
        "detect_gpu_and_metrics": 0,
        "hw_gpu_info": "unset",
        "snap_gpu_snap": [],
        "ensure_strata_tokenizer": 0,
        "reserve_bytes": None,
        "already_on_local_ssd": None,
        "disk_warning_logged": False,
        "stream_kwargs": None,
    }

    fake_hw = types.ModuleType("colab_llm.hardware")
    fake_hw.detect_gpu = lambda: (_ for _ in ()).throw(AssertionError("should not call detect_gpu"))
    fake_hw.detect_gpu_and_metrics = lambda: (
        calls.__setitem__("detect_gpu_and_metrics", calls["detect_gpu_and_metrics"] + 1)
        or (gpu, {"name": "Tesla T4"}, {"vram_used_mb": 100})
    )
    fake_hw.detect_system_ram_gb = lambda: 12.7

    def _fake_hw_profile(disk_path: str = "/content", *, gpu_info: Any = None) -> dict[str, Any]:
        calls["hw_gpu_info"] = gpu_info
        return {"cpu": {"physical_cores": 2}, "gpu": gpu_info}

    def _fake_snap(
        disk_path: str = "/content",
        server_pid: int | None = None,
        *,
        gpu_snap: Any = None,
    ) -> dict[str, Any]:
        calls["snap_gpu_snap"].append(gpu_snap)
        return {"ram": {"available_gb": 10.0}, "gpu": gpu_snap}

    fake_hw.collect_hardware_profile = _fake_hw_profile
    fake_hw.collect_resource_snapshot = _fake_snap

    fake_storage = types.ModuleType("colab_llm.storage")
    shard = tmp_path / "model.gguf"
    shard.write_bytes(b"x" * 16)
    fake_storage.download_gguf_to_drive = lambda **kw: [shard]
    fake_storage.download_mmproj_to_drive = lambda **kw: None
    fake_storage.download_mtp_to_drive = lambda **kw: None
    fake_storage.download_ple_to_drive = lambda **kw: None
    fake_storage.download_control_vector_to_drive = lambda **kw: None

    def _fake_prepare(**kw: Any) -> ModelPathResult:
        calls["reserve_bytes"] = kw.get("reserve_bytes")
        calls["already_on_local_ssd"] = kw.get("already_on_local_ssd")
        return ModelPathResult(
            model_path=shard,
            shard_paths=(shard,),
            use_no_mmap=False,
            source="local_ssd",
        )

    fake_storage.prepare_model_for_serving = _fake_prepare

    fake_strata = types.ModuleType("colab_llm.strata_engine")
    fake_strata.resolve_strata_binary = lambda ver, cache: (tmp_path / "strata", "0.2.44")
    fake_strata.strata_prepare_bytes = lambda shards, data_dir=None: 20 * 1024**3
    fake_strata.build_strata_model_dir = lambda res, view: view

    def _fake_tok(**kw: Any) -> Path:
        calls["ensure_strata_tokenizer"] += 1
        return tmp_path / "tok"

    fake_strata.ensure_strata_tokenizer = _fake_tok
    fake_strata.write_strata_run_defaults = lambda **kw: tmp_path / "run-defaults.json"
    fake_strata.build_strata_launch_cmd = lambda **kw: ["strata", "launch"]
    fake_strata.build_strata_env = lambda **kw: {"STRATA_API_KEY": "k"}
    fake_strata.start_strata_server = lambda **kw: type("Proc", (), {"pid": 1234})()
    fake_strata.strata_log_sources = lambda: []
    fake_strata.fetch_strata_metrics = lambda port, key: {}

    fake_server = types.ModuleType("colab_llm.server")
    fake_server.ensure_port_available = lambda host, port: None
    fake_server.start_llama_server = lambda **kw: None
    fake_server.stop_server = lambda proc: None
    fake_server.wait_for_server_ready = lambda **kw: None

    fake_secrets = types.ModuleType("colab_llm.secrets_mgr")
    fake_secrets.load_session_secrets = lambda: type(
        "Sec", (), {"api_key": "llm_secret_xyz", "hf_token": None}
    )()

    fake_binaries = types.ModuleType("colab_llm.binaries")
    fake_binaries.resolve_llama_server_binary = lambda **kw: tmp_path / "llama-server"

    class _FakeLogMgr:
        def __init__(self, **kw: Any) -> None:
            self.secrets = kw.get("secrets_to_redact", [])

        def add_external_logs(self, *a: Any, **kw: Any) -> None:
            pass

        def finalize(self, status: str) -> None:
            pass

    from colab_llm import logging_mgr as real_logging_mgr

    fake_logging = types.ModuleType("colab_llm.logging_mgr")
    fake_logging.RunMetadata = real_logging_mgr.RunMetadata
    fake_logging.SessionLogManager = _FakeLogMgr
    fake_logging.build_run_id = lambda slug, tier: "20261226_120000_t4-test"
    fake_logging.parse_llama_server_metrics = real_logging_mgr.parse_llama_server_metrics
    fake_logging.redact_text = real_logging_mgr.redact_text
    fake_logging.MIN_EVAL_MS = real_logging_mgr.MIN_EVAL_MS
    fake_logging.MIN_PROMPT_MS = real_logging_mgr.MIN_PROMPT_MS
    fake_logging.MIN_THROUGHPUT_TOKENS = real_logging_mgr.MIN_THROUGHPUT_TOKENS

    monkeypatch.setattr(mod, "_bootstrap_remote_repo", lambda *a, **kw: None)
    monkeypatch.setattr(
        mod.shutil, "disk_usage", lambda _p: type("Usage", (), {"free": 2 * 1024**3})()
    )
    monkeypatch.setattr(
        mod,
        "_stream_completion_benchmark",
        lambda **kw: (
            calls.__setitem__("stream_kwargs", kw)
            or {"status_code": 200, "eval_tok_s": 10.0, "ttft_ms": 50.0}
        ),
    )

    real_path = mod.Path

    def _redirect_content_path(arg: str | Path) -> Path:
        p = real_path(arg)
        s = str(p).replace("\\", "/")
        if s == "/content/colab-run-llm":
            return REPO_ROOT
        if s.startswith("/content"):
            return tmp_path / s.lstrip("/")
        return p

    monkeypatch.setattr(mod, "Path", _redirect_content_path)
    monkeypatch.setitem(sys.modules, "colab_llm.hardware", fake_hw)
    monkeypatch.setitem(sys.modules, "colab_llm.storage", fake_storage)
    monkeypatch.setitem(sys.modules, "colab_llm.strata_engine", fake_strata)
    monkeypatch.setitem(sys.modules, "colab_llm.server", fake_server)
    monkeypatch.setitem(sys.modules, "colab_llm.secrets_mgr", fake_secrets)
    monkeypatch.setitem(sys.modules, "colab_llm.binaries", fake_binaries)
    monkeypatch.setitem(sys.modules, "colab_llm.logging_mgr", fake_logging)

    cfg = mod.BenchConfig(
        profile=profile_slug,
        gpu="T4",
        engine="strata",
        strata_set=("STRATA_SPEC_GUMBEL=1", "STRATA_CUSTOM_TOKEN=top_secret_val"),
    )
    rc = mod.run_remote_benchmark(cfg)
    assert rc == 0

    captured = capsys.readouterr()
    assert "top_secret_val" not in captured.out
    assert "top_secret_val" not in captured.err
    assert "tight disk" in captured.err.lower()

    report = json.loads(mod.extract_sentinel_json(captured.out))
    assert report["strata_overrides"]["set"] == [
        "STRATA_SPEC_GUMBEL=<redacted>",
        "STRATA_CUSTOM_TOKEN=<redacted>",
    ]
    assert calls["detect_gpu_and_metrics"] == 1
    assert calls["hw_gpu_info"] == {"name": "Tesla T4"}
    assert calls["snap_gpu_snap"][0] == {"vram_used_mb": 100}
    assert calls["ensure_strata_tokenizer"] == (1 if expect_tokenizer else 0)
    assert calls["already_on_local_ssd"] is True
    assert calls["reserve_bytes"] == 20 * 1024**3
    assert calls["stream_kwargs"]["min_eval_ms"] == real_logging_mgr.MIN_EVAL_MS
    assert calls["stream_kwargs"]["min_throughput_tokens"] == real_logging_mgr.MIN_THROUGHPUT_TOKENS
