import socket
from pathlib import Path

import pytest

from colab_llm.profiles import ResolvedProfile
from colab_llm.server import (
    build_llama_server_cmd,
    build_llama_server_env,
    ensure_port_available,
    start_llama_server,
    wait_for_server_ready,
)
from colab_llm.storage import ModelPathResult


def _sample_profile(parallel: int = 2, cache_reuse: int | None = 256) -> ResolvedProfile:
    return ResolvedProfile(
        model_id="qwen4-35b-a3b",
        hf_repo="orcarouter/Qwen4-35B-A3B-abliterated-GGUF",
        quant="Q4_K_M",
        fallback_quant="IQ4_XS",
        ngl=99,
        ctx_size=131072,
        parallel=parallel,
        continuous_batching=parallel > 1,
        cache_reuse=cache_reuse,
        flash_attn="on",
        cache_type_k="q8_0",
        cache_type_v="q8_0",
        jinja=True,
        extra_flags=("-ot", ".ffn_.*_exps.=CPU"),
        sampling={"temp": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0},
        estimated_vram_gb=12.0,
    )


def test_build_llama_server_cmd_never_includes_api_key_and_sets_required_flags():
    prof = _sample_profile(parallel=2, cache_reuse=256)
    mres = ModelPathResult(
        model_path=Path("/drive/m-00001-of-00002.gguf"),
        shard_paths=(Path("/drive/m-00001-of-00002.gguf"),),
        use_no_mmap=True,
        source="drive_direct",
    )
    cmd = build_llama_server_cmd(Path("/bin/llama-server"), prof, mres)
    assert "--api-key" not in cmd
    assert "--host" in cmd and cmd[cmd.index("--host") + 1] == "127.0.0.1"
    assert "--port" in cmd and cmd[cmd.index("--port") + 1] == "18080"
    assert "--alias" in cmd and cmd[cmd.index("--alias") + 1] == "qwen4-35b-a3b"
    assert "--jinja" in cmd
    assert "-cb" in cmd
    assert "--cache-reuse" in cmd and cmd[cmd.index("--cache-reuse") + 1] == "256"
    assert cmd.count("--no-warmup") == 1
    assert "--load-mode" in cmd and cmd[cmd.index("--load-mode") + 1] == "none"
    assert "-ot" in cmd and ".ffn_.*_exps.=CPU" in cmd


def test_build_llama_server_cmd_uses_mmap_for_local_ssd_when_ram_unknown():
    prof = _sample_profile(parallel=1, cache_reuse=None)
    mres = ModelPathResult(
        model_path=Path("/content/models/m.gguf"),
        shard_paths=(Path("/content/models/m.gguf"),),
        use_no_mmap=False,
        source="local_ssd",
    )
    cmd = build_llama_server_cmd(Path("/bin/llama-server"), prof, mres)
    assert cmd.count("--load-mode") == 1
    assert cmd[cmd.index("--load-mode") + 1] == "mmap"
    assert cmd.count("--no-warmup") == 1
    assert "-ot" in cmd


def test_build_cmd_cpu_offload_without_ple_uses_autotune_load_mode_none():
    base = _sample_profile(parallel=1, cache_reuse=None)
    prof = ResolvedProfile(**{**base.__dict__, "extra_flags": ("--n-cpu-moe", "4")})
    mres = ModelPathResult(
        model_path=Path("/content/models/m.gguf"),
        shard_paths=(Path("/content/models/m.gguf"),),
        use_no_mmap=False,
        source="local_ssd",
        ple_path=None,
    )
    cmd = build_llama_server_cmd(Path("/bin/llama-server"), prof, mres, available_ram_gb=48.0)
    assert cmd.count("--load-mode") == 1
    assert cmd[cmd.index("--load-mode") + 1] == "none"


def test_build_cmd_cpu_offload_sums_shard_sizes_for_load_mode_gate(tmp_path: Path):
    shard1 = tmp_path / "m-00001-of-00002.gguf"
    shard2 = tmp_path / "m-00002-of-00002.gguf"
    # Use sparse files so the test is instant while reporting real st_size values.
    with shard1.open("wb") as fh:
        fh.truncate(12 * 1024**3)
    with shard2.open("wb") as fh:
        fh.truncate(12 * 1024**3)
    base = _sample_profile(parallel=1, cache_reuse=None)
    prof = ResolvedProfile(**{**base.__dict__, "extra_flags": ("--n-cpu-moe", "4")})
    mres = ModelPathResult(
        model_path=shard1,
        shard_paths=(shard1, shard2),
        use_no_mmap=False,
        source="local_ssd",
        ple_path=None,
    )
    # 24 GiB total + 6 GiB overhead = 30 GiB required > 28 GiB available -> mmap
    cmd_tight = build_llama_server_cmd(Path("/bin/llama-server"), prof, mres, available_ram_gb=28.0)
    assert cmd_tight[cmd_tight.index("--load-mode") + 1] == "mmap"
    # 32 GiB available >= 30 GiB required -> none
    cmd_roomy = build_llama_server_cmd(Path("/bin/llama-server"), prof, mres, available_ram_gb=32.0)
    assert cmd_roomy[cmd_roomy.index("--load-mode") + 1] == "none"


@pytest.mark.parametrize("spec_flag", ["--spec-type", "--spec-type=ngram-simple", "--spec-default"])
def test_build_cmd_does_not_override_explicit_spec_flags(spec_flag: str):
    base = _sample_profile(parallel=1, cache_reuse=None)
    extra = (spec_flag, "ngram-simple") if spec_flag == "--spec-type" else (spec_flag,)
    prof = ResolvedProfile(**{**base.__dict__, "extra_flags": extra})
    mres = ModelPathResult(
        model_path=Path("/content/models/m.gguf"),
        shard_paths=(Path("/content/models/m.gguf"),),
        use_no_mmap=False,
        source="local_ssd",
    )
    cmd = build_llama_server_cmd(Path("/bin/llama-server"), prof, mres)
    assert "ngram-mod" not in cmd


def test_build_cmd_emits_ngram_mod_when_no_mtp_and_no_explicit_spec():
    base = _sample_profile(parallel=1, cache_reuse=None)
    prof = ResolvedProfile(**{**base.__dict__, "extra_flags": ()})
    mres = ModelPathResult(
        model_path=Path("/content/models/m.gguf"),
        shard_paths=(Path("/content/models/m.gguf"),),
        use_no_mmap=False,
        source="local_ssd",
    )
    cmd = build_llama_server_cmd(Path("/bin/llama-server"), prof, mres)
    assert "--spec-type" in cmd
    assert cmd[cmd.index("--spec-type") + 1] == "ngram-mod"


def test_build_cmd_emits_autotune_cache_reuse_on_high_ram_without_duplicating():
    base = _sample_profile(parallel=1, cache_reuse=None)
    prof = ResolvedProfile(**{**base.__dict__, "extra_flags": ()})
    mres = ModelPathResult(
        model_path=Path("/content/models/m.gguf"),
        shard_paths=(Path("/content/models/m.gguf"),),
        use_no_mmap=False,
        source="local_ssd",
    )
    cmd = build_llama_server_cmd(Path("/bin/llama-server"), prof, mres, available_ram_gb=48.0)
    assert cmd.count("--cache-reuse") == 1
    assert cmd[cmd.index("--cache-reuse") + 1] == "256"

    prof_explicit = ResolvedProfile(**{**base.__dict__, "extra_flags": ("--cache-reuse=512",)})
    cmd_explicit = build_llama_server_cmd(
        Path("/bin/llama-server"), prof_explicit, mres, available_ram_gb=48.0
    )
    assert "--cache-reuse" not in cmd_explicit
    assert "--cache-reuse=512" in cmd_explicit


def test_build_llama_server_cmd_does_not_duplicate_no_warmup():
    base = _sample_profile(parallel=1, cache_reuse=None)
    prof = ResolvedProfile(**{**base.__dict__, "extra_flags": (*base.extra_flags, "--no-warmup")})
    mres = ModelPathResult(
        model_path=Path("/content/models/m.gguf"),
        shard_paths=(Path("/content/models/m.gguf"),),
        use_no_mmap=False,
        source="local_ssd",
    )
    cmd = build_llama_server_cmd(Path("/bin/llama-server"), prof, mres)
    assert cmd.count("--no-warmup") == 1


def test_build_llama_server_cmd_omits_no_mmap_for_ssd_without_tensor_override():
    base = _sample_profile(parallel=1, cache_reuse=None)
    prof = ResolvedProfile(**{**base.__dict__, "extra_flags": ()})
    mres = ModelPathResult(
        model_path=Path("/content/models/m.gguf"),
        shard_paths=(Path("/content/models/m.gguf"),),
        use_no_mmap=False,
        source="local_ssd",
    )
    cmd = build_llama_server_cmd(Path("/bin/llama-server"), prof, mres)
    assert "--load-mode" not in cmd


def test_build_llama_server_cmd_sets_kv_unified_only_for_parallel_gt_1():
    mres = ModelPathResult(
        model_path=Path("/content/models/m.gguf"),
        shard_paths=(Path("/content/models/m.gguf"),),
        use_no_mmap=False,
        source="local_ssd",
    )
    single_cmd = build_llama_server_cmd(
        Path("/bin/llama-server"), _sample_profile(parallel=1), mres
    )
    assert "--kv-unified" not in single_cmd

    parallel_cmd = build_llama_server_cmd(
        Path("/bin/llama-server"), _sample_profile(parallel=2), mres
    )
    assert parallel_cmd.count("--kv-unified") == 1


@pytest.mark.parametrize("kv_flag", ["--kv-unified", "-kvu"])
def test_build_llama_server_cmd_does_not_duplicate_kv_unified(kv_flag: str):
    base = _sample_profile(parallel=2, cache_reuse=256)
    prof = ResolvedProfile(**{**base.__dict__, "extra_flags": (*base.extra_flags, kv_flag)})
    mres = ModelPathResult(
        model_path=Path("/content/models/m.gguf"),
        shard_paths=(Path("/content/models/m.gguf"),),
        use_no_mmap=False,
        source="local_ssd",
    )
    cmd = build_llama_server_cmd(Path("/bin/llama-server"), prof, mres)
    assert cmd.count("--kv-unified") + cmd.count("-kvu") == 1


@pytest.mark.parametrize(
    "load_mode_flags",
    [
        ("--load-mode", "mmap"),
        ("--load-mode=mmap",),
    ],
)
def test_build_llama_server_cmd_does_not_duplicate_explicit_load_mode(
    load_mode_flags: tuple[str, ...],
):
    base = _sample_profile(parallel=1, cache_reuse=None)
    prof = ResolvedProfile(
        **{**base.__dict__, "extra_flags": (*base.extra_flags, *load_mode_flags)}
    )
    mres = ModelPathResult(
        model_path=Path("/drive/m.gguf"),
        shard_paths=(Path("/drive/m.gguf"),),
        use_no_mmap=True,
        source="drive_direct",
    )
    cmd = build_llama_server_cmd(Path("/bin/llama-server"), prof, mres)
    load_mode_entries = [
        arg for arg in cmd if arg == "--load-mode" or arg.startswith("--load-mode=")
    ]
    assert len(load_mode_entries) == 1
    assert "none" not in cmd


def test_build_llama_server_env_sets_llama_api_key():
    env = build_llama_server_env("super_secret_key", base_env={"PATH": "/usr/bin"})
    assert env["LLAMA_API_KEY"] == "super_secret_key"
    assert env["PATH"] == "/usr/bin"


def test_wait_for_server_ready_polls_health_then_authenticated_models():
    calls: list[tuple[str, dict[str, str]]] = []
    responses = [
        (503, {}),
        (200, {"status": "ok"}),
        (200, {"data": [{"id": "qwen4-35b-a3b"}]}),
    ]

    def fake_get(url: str, headers: dict[str, str], timeout_s: float):
        calls.append((url, headers))
        return responses.pop(0)

    models = wait_for_server_ready(
        "http://127.0.0.1:8080",
        api_key="tok123",
        timeout_s=5.0,
        poll_interval_s=0.0,
        http_get=fake_get,
    )
    assert models == {"data": [{"id": "qwen4-35b-a3b"}]}
    assert calls[0][0].endswith("/health")
    assert calls[1][0].endswith("/health")
    assert calls[2][0].endswith("/v1/models")
    assert calls[2][1]["Authorization"] == "Bearer tok123"


def test_wait_for_server_ready_raises_on_timeout():
    with pytest.raises(TimeoutError, match="llama-server did not become ready"):
        wait_for_server_ready(
            "http://127.0.0.1:18080",
            api_key="tok123",
            timeout_s=0.01,
            poll_interval_s=0.005,
            http_get=lambda url, headers, timeout_s: (503, {}),
        )


def test_wait_for_server_ready_fails_fast_when_process_exits(tmp_path: Path):
    class _ExitedProc:
        def poll(self) -> int:
            return 1

    log_file = tmp_path / "llama-server.log"
    log_file.write_text(
        "\n".join([f"line {i}" for i in range(25)] + ["fatal: token tok123 failed to bind"]),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError) as exc_info:
        wait_for_server_ready(
            "http://127.0.0.1:18080",
            api_key="tok123",
            timeout_s=60.0,
            poll_interval_s=5.0,
            http_get=lambda url, headers, timeout_s: (503, {}),
            process=_ExitedProc(),
            log_path=log_file,
        )

    err = str(exc_info.value)
    assert "code 1" in err
    assert "tok123" not in err
    assert "***REDACTED***" in err
    assert "line 0" not in err
    assert "line 24" in err


def test_ensure_port_available_raises_when_port_in_use():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        busy_port = sock.getsockname()[1]
        with pytest.raises(RuntimeError, match=str(busy_port)):
            ensure_port_available("127.0.0.1", busy_port)


def test_ensure_port_available_succeeds_for_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        free_port = sock.getsockname()[1]
    ensure_port_available("127.0.0.1", free_port)


def test_ensure_port_available_sets_reuseaddr_on_posix(monkeypatch):
    calls: list[tuple[int, int, int]] = []

    class _FakeSock:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def setsockopt(self, level: int, optname: int, value: int) -> None:
            calls.append((level, optname, value))

        def bind(self, addr: tuple[str, int]) -> None:
            return None

    monkeypatch.setattr("colab_llm.server.os.name", "posix")
    monkeypatch.setattr("colab_llm.server.socket.socket", lambda *args: _FakeSock())
    ensure_port_available("127.0.0.1", 18080)
    assert (socket.SOL_SOCKET, socket.SO_REUSEADDR, 1) in calls


def test_wait_for_server_ready_default_poll_interval_is_half_second():
    import inspect

    assert inspect.signature(wait_for_server_ready).parameters["poll_interval_s"].default == 0.5


def test_start_llama_server_truncate_log_overwrites_previous_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    log_file = tmp_path / "llama-server.log"
    log_file.write_text("stale error from previous run\n", encoding="utf-8")

    def _fake_popen(cmd, env=None, stdout=None, stderr=None):
        stdout.write(b"fresh run output\n")
        stdout.flush()
        return object()

    monkeypatch.setattr("colab_llm.server.ensure_port_available", lambda host, port: None)
    monkeypatch.setattr("colab_llm.server.subprocess.Popen", _fake_popen)

    prof = _sample_profile(parallel=1, cache_reuse=None)
    mres = ModelPathResult(
        model_path=tmp_path / "m.gguf",
        shard_paths=(tmp_path / "m.gguf",),
        use_no_mmap=False,
        source="local_ssd",
    )
    start_llama_server(
        binary=tmp_path / "llama-server",
        profile=prof,
        model_res=mres,
        api_key="tok123",
        log_path=log_file,
        truncate_log=True,
    )
    content = log_file.read_text(encoding="utf-8")
    assert "stale error" not in content
    assert "fresh run output" in content


def test_wait_for_server_ready_redacts_extra_secrets_and_auth_headers(tmp_path: Path):
    class _ExitedProc:
        def poll(self) -> int:
            return 2

    log_file = tmp_path / "llama-server.log"
    log_file.write_text(
        "Authorization: Bearer unlisted-tok\nhf_MySecretToken123 extra-secret-val\n",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError) as exc_info:
        wait_for_server_ready(
            "http://127.0.0.1:18080",
            api_key="tok123",
            timeout_s=5.0,
            poll_interval_s=0.0,
            http_get=lambda url, headers, timeout_s: (503, {}),
            process=_ExitedProc(),
            log_path=log_file,
            extra_secrets=["extra-secret-val"],
        )

    err = str(exc_info.value)
    assert "unlisted-tok" not in err
    assert "hf_MySecretToken123" not in err
    assert "extra-secret-val" not in err
    assert "***REDACTED***" in err


def test_wait_for_server_ready_emits_redacted_progress(tmp_path: Path):
    log_file = tmp_path / "strata-launch.log"
    log_file.write_text("preparing pack secret-key-123\n", encoding="utf-8")
    calls = {"n": 0}
    progress_events: list[tuple[float, str]] = []

    def _http_get(url: str, headers: dict[str, str], timeout_s: float):
        calls["n"] += 1
        if url.endswith("/health"):
            return (200 if calls["n"] >= 3 else 503, {})
        return (200, {"data": [{"id": "m"}]})

    result = wait_for_server_ready(
        "http://127.0.0.1:18080",
        api_key="secret-key-123",
        timeout_s=5.0,
        poll_interval_s=0.01,
        http_get=_http_get,
        log_path=log_file,
        engine_name="strata",
        on_progress=lambda elapsed_s, line: progress_events.append((elapsed_s, line)),
        progress_interval_s=0.0,
    )
    assert result == {"data": [{"id": "m"}]}
    assert progress_events
    elapsed, line = progress_events[0]
    assert elapsed >= 0.0
    assert "secret-key-123" not in line
    assert "***REDACTED***" in line


def test_wait_for_server_ready_uses_newer_progress_log_fn_and_redacts(tmp_path: Path):
    import os

    wrapper_log = tmp_path / "strata-launch.log"
    wrapper_log.write_text("starting launcher\n", encoding="utf-8")
    os.utime(wrapper_log, (100.0, 100.0))

    setup_log = tmp_path / "qwen.setup.log"
    setup_log.write_text("converting shards with secret-key-123\n", encoding="utf-8")
    os.utime(setup_log, (200.0, 200.0))

    calls = {"n": 0}
    progress_events: list[tuple[float, str]] = []

    def _http_get(url: str, headers: dict[str, str], timeout_s: float):
        calls["n"] += 1
        if url.endswith("/health"):
            return (200 if calls["n"] >= 3 else 503, {})
        return (200, {"data": [{"id": "m"}]})

    wait_for_server_ready(
        "http://127.0.0.1:18080",
        api_key="secret-key-123",
        timeout_s=5.0,
        poll_interval_s=0.01,
        http_get=_http_get,
        log_path=wrapper_log,
        engine_name="strata",
        on_progress=lambda elapsed_s, line: progress_events.append((elapsed_s, line)),
        progress_interval_s=0.0,
        progress_log_fn=lambda: setup_log,
    )
    assert progress_events
    _, line = progress_events[0]
    assert "converting shards" in line
    assert "secret-key-123" not in line
    assert "***REDACTED***" in line


def test_wait_for_server_ready_prefers_wrapper_log_over_older_stale_progress_log(tmp_path: Path):
    import os

    stale_log = tmp_path / "old.setup.log"
    stale_log.write_text("stale run line\n", encoding="utf-8")
    os.utime(stale_log, (50.0, 50.0))

    wrapper_log = tmp_path / "strata-launch.log"
    wrapper_log.write_text("fresh launch line\n", encoding="utf-8")
    os.utime(wrapper_log, (200.0, 200.0))

    calls = {"n": 0}
    progress_events: list[tuple[float, str]] = []

    def _http_get(url: str, headers: dict[str, str], timeout_s: float):
        calls["n"] += 1
        if url.endswith("/health"):
            return (200 if calls["n"] >= 3 else 503, {})
        return (200, {"data": [{"id": "m"}]})

    wait_for_server_ready(
        "http://127.0.0.1:18080",
        api_key="secret-key-123",
        timeout_s=5.0,
        poll_interval_s=0.01,
        http_get=_http_get,
        log_path=wrapper_log,
        engine_name="strata",
        on_progress=lambda elapsed_s, line: progress_events.append((elapsed_s, line)),
        progress_interval_s=0.0,
        progress_log_fn=lambda: stale_log,
    )
    assert progress_events
    assert "fresh launch line" in progress_events[0][1]


def test_build_llama_server_cmd_mmproj_flag_handling():
    prof = _sample_profile(parallel=1, cache_reuse=None)
    mres = ModelPathResult(
        model_path=Path("/content/models/m.gguf"),
        shard_paths=(Path("/content/models/m.gguf"),),
        use_no_mmap=False,
        source="local_ssd",
    )
    cmd_none = build_llama_server_cmd(Path("/bin/llama-server"), prof, mres)
    assert "--mmproj" not in cmd_none

    mmproj = Path("/content/models/mmproj-model-bf16.gguf")
    cmd_explicit = build_llama_server_cmd(Path("/bin/llama-server"), prof, mres, mmproj_path=mmproj)
    assert cmd_explicit.count("--mmproj") == 1
    assert cmd_explicit[cmd_explicit.index("--mmproj") + 1] == str(mmproj)

    mres_with_mmproj = ModelPathResult(
        model_path=Path("/content/models/m.gguf"),
        shard_paths=(Path("/content/models/m.gguf"),),
        use_no_mmap=False,
        source="local_ssd",
        mmproj_path=mmproj,
    )
    cmd_from_res = build_llama_server_cmd(Path("/bin/llama-server"), prof, mres_with_mmproj)
    assert cmd_from_res.count("--mmproj") == 1
    assert cmd_from_res[cmd_from_res.index("--mmproj") + 1] == str(mmproj)

    prof_dup = ResolvedProfile(
        **{**prof.__dict__, "extra_flags": (*prof.extra_flags, "--mmproj", "/custom/mmproj.gguf")}
    )
    cmd_dup = build_llama_server_cmd(Path("/bin/llama-server"), prof_dup, mres, mmproj_path=mmproj)
    assert cmd_dup.count("--mmproj") == 1
    assert cmd_dup[cmd_dup.index("--mmproj") + 1] == "/custom/mmproj.gguf"


def test_build_llama_server_cmd_mtp_flag_handling():
    prof = _sample_profile(parallel=1, cache_reuse=None)
    mres = ModelPathResult(
        model_path=Path("/content/models/m.gguf"),
        shard_paths=(Path("/content/models/m.gguf"),),
        use_no_mmap=False,
        source="local_ssd",
    )
    cmd_none = build_llama_server_cmd(Path("/bin/llama-server"), prof, mres)
    assert "--spec-draft-model" not in cmd_none

    mtp = Path("/content/models/mtp-model-Q8_0.gguf")
    cmd_explicit = build_llama_server_cmd(Path("/bin/llama-server"), prof, mres, mtp_path=mtp)
    assert cmd_explicit.count("--spec-draft-model") == 1
    assert cmd_explicit[cmd_explicit.index("--spec-draft-model") + 1] == str(mtp)

    mres_with_mtp = ModelPathResult(
        model_path=Path("/content/models/m.gguf"),
        shard_paths=(Path("/content/models/m.gguf"),),
        use_no_mmap=False,
        source="local_ssd",
        mtp_path=mtp,
    )
    cmd_from_res = build_llama_server_cmd(Path("/bin/llama-server"), prof, mres_with_mtp)
    assert cmd_from_res.count("--spec-draft-model") == 1
    assert cmd_from_res[cmd_from_res.index("--spec-draft-model") + 1] == str(mtp)


@pytest.mark.parametrize(
    "existing_flags",
    [
        ("--spec-draft-model", "/custom/mtp.gguf"),
        ("--spec-draft-model=/custom/mtp.gguf",),
        ("-md", "/custom/mtp.gguf"),
        ("--model-draft", "/custom/mtp.gguf"),
        ("--model-draft=/custom/mtp.gguf",),
    ],
)
def test_build_llama_server_cmd_does_not_duplicate_mtp_flag(existing_flags: tuple[str, ...]):
    base = _sample_profile(parallel=1, cache_reuse=None)
    prof = ResolvedProfile(**{**base.__dict__, "extra_flags": (*base.extra_flags, *existing_flags)})
    mtp = Path("/content/models/mtp-model-Q8_0.gguf")
    mres = ModelPathResult(
        model_path=Path("/content/models/m.gguf"),
        shard_paths=(Path("/content/models/m.gguf"),),
        use_no_mmap=False,
        source="local_ssd",
        mtp_path=mtp,
    )
    cmd = build_llama_server_cmd(Path("/bin/llama-server"), prof, mres, mtp_path=mtp)
    assert str(mtp) not in cmd


def test_build_cmd_includes_sampling_defaults() -> None:
    profile = ResolvedProfile(
        model_id="test/model",
        hf_repo="test/repo",
        quant="Q4_K_M",
        fallback_quant=None,
        ngl=99,
        ctx_size=32768,
        parallel=1,
        continuous_batching=False,
        cache_reuse=None,
        flash_attn="on",
        cache_type_k="q8_0",
        cache_type_v="q8_0",
        jinja=True,
        extra_flags=(),
        sampling={"temp": 0.7, "top_p": 0.95, "top_k": 20.0, "min_p": 0.05},
        estimated_vram_gb=10.0,
    )
    model_res = ModelPathResult(
        model_path=Path("/models/test.gguf"),
        shard_paths=(Path("/models/test.gguf"),),
        source="local_ssd",
        use_no_mmap=False,
    )

    cmd = build_llama_server_cmd(Path("/bin/llama-server"), profile, model_res)
    assert "--temp" in cmd and cmd[cmd.index("--temp") + 1] == "0.7"
    assert "--top-p" in cmd and cmd[cmd.index("--top-p") + 1] == "0.95"
    assert "--top-k" in cmd and cmd[cmd.index("--top-k") + 1] == "20"
    assert "--min-p" in cmd and cmd[cmd.index("--min-p") + 1] == "0.05"


def test_build_cmd_skips_sampling_flag_when_overridden_in_extra_flags() -> None:
    profile = ResolvedProfile(
        model_id="test/model",
        hf_repo="test/repo",
        quant="Q4_K_M",
        fallback_quant=None,
        ngl=99,
        ctx_size=32768,
        parallel=1,
        continuous_batching=False,
        cache_reuse=None,
        flash_attn="on",
        cache_type_k="q8_0",
        cache_type_v="q8_0",
        jinja=True,
        extra_flags=("--temp", "0.2", "--top-p=0.8"),
        sampling={"temp": 0.7, "top_p": 0.95, "top_k": 20.0, "min_p": 0.05},
        estimated_vram_gb=10.0,
    )
    model_res = ModelPathResult(
        model_path=Path("/models/test.gguf"),
        shard_paths=(Path("/models/test.gguf"),),
        source="local_ssd",
        use_no_mmap=False,
    )

    cmd = build_llama_server_cmd(Path("/bin/llama-server"), profile, model_res)
    assert cmd.count("--temp") == 1
    assert cmd[cmd.index("--temp") + 1] == "0.2"
    assert "--top-p" not in cmd
    assert "--top-p=0.8" in cmd
    assert "--top-k" in cmd
    assert "--min-p" in cmd


def test_build_cmd_emits_ple_and_skips_dio_when_ple_present() -> None:
    profile = ResolvedProfile(
        model_id="ista-daslab/qwen4-35b-a3b-gsq-rco",
        hf_repo="ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
        quant="IQ3_S",
        fallback_quant=None,
        ngl=99,
        ctx_size=131072,
        parallel=1,
        continuous_batching=False,
        cache_reuse=None,
        flash_attn="on",
        cache_type_k="q8_0",
        cache_type_v="q8_0",
        jinja=True,
        extra_flags=("-ot", "per_layer_token_embd=CPU"),
        sampling={"temp": 0.7, "top_p": 0.95, "top_k": 20.0, "min_p": 0.0},
        estimated_vram_gb=18.0,
    )
    ple = Path("/models/ngram-Q8_0.gguf")
    model_res = ModelPathResult(
        model_path=Path("/models/model-00001-of-00002.gguf"),
        shard_paths=(Path("/models/model-00001-of-00002.gguf"),),
        source="local_ssd",
        use_no_mmap=False,
        ple_path=ple,
    )

    cmd = build_llama_server_cmd(Path("/bin/llama-server"), profile, model_res)
    assert "--ple" in cmd and cmd[cmd.index("--ple") + 1] == str(ple)
    assert "--load-mode" in cmd and cmd[cmd.index("--load-mode") + 1] == "mmap"


def test_build_llama_server_cmd_injects_cache_ram_zero_on_low_ram(tmp_path) -> None:
    profile = ResolvedProfile(
        model_id="test/model",
        hf_repo="test/model",
        quant="Q4_K_M",
        fallback_quant=None,
        ngl=99,
        ctx_size=32768,
        parallel=1,
        continuous_batching=False,
        cache_reuse=None,
        flash_attn="on",
        cache_type_k="q8_0",
        cache_type_v="q8_0",
        jinja=True,
        extra_flags=(),
        sampling={},
        estimated_vram_gb=12.0,
    )
    model_res = ModelPathResult(
        model_path=tmp_path / "model.gguf",
        shard_paths=(tmp_path / "model.gguf",),
        source="local_ssd",
        use_no_mmap=False,
    )
    cmd_low = build_llama_server_cmd(
        tmp_path / "llama-server", profile, model_res, system_ram_gb=12.7
    )
    assert "--cache-ram" in cmd_low
    assert cmd_low[cmd_low.index("--cache-ram") + 1] == "0"

    cmd_high = build_llama_server_cmd(
        tmp_path / "llama-server", profile, model_res, system_ram_gb=53.0
    )
    assert "--cache-ram" in cmd_high
    assert int(cmd_high[cmd_high.index("--cache-ram") + 1]) >= 4096


def test_build_llama_server_cmd_autotunes_high_ram_with_ple(tmp_path: Path) -> None:
    prof = _sample_profile(parallel=1, cache_reuse=None)
    prof = ResolvedProfile(**{**prof.__dict__, "extra_flags": ("--n-cpu-moe", "4")})
    ple = tmp_path / "ngram.gguf"
    ple.write_bytes(b"\x00" * 1024)
    mres = ModelPathResult(
        model_path=tmp_path / "m.gguf",
        shard_paths=(tmp_path / "m.gguf",),
        use_no_mmap=False,
        source="local_ssd",
        ple_path=ple,
    )
    cmd = build_llama_server_cmd(
        Path("/bin/llama-server"),
        prof,
        mres,
        system_ram_gb=51.0,
        available_ram_gb=46.0,
        vram_mb=15360,
        physical_cores=4,
    )
    assert cmd[cmd.index("--lazy-mode") + 1] == "off"
    assert cmd[cmd.index("--load-mode") + 1] == "none"
    assert int(cmd[cmd.index("--cache-ram") + 1]) >= 4096
    assert cmd[cmd.index("-t") + 1] == "4"
    assert cmd[cmd.index("-tb") + 1] == "4"


def test_build_llama_server_cmd_respects_explicit_extra_flags_over_autotune(
    tmp_path: Path,
) -> None:
    prof = _sample_profile(parallel=1, cache_reuse=None)
    prof = ResolvedProfile(
        **{
            **prof.__dict__,
            "extra_flags": ("--lazy-mode", "on", "--cache-ram", "1234", "-t", "2"),
        }
    )
    ple = tmp_path / "ngram.gguf"
    ple.write_bytes(b"\x00" * 1024)
    mres = ModelPathResult(
        model_path=tmp_path / "m.gguf",
        shard_paths=(tmp_path / "m.gguf",),
        use_no_mmap=False,
        source="local_ssd",
        ple_path=ple,
    )
    cmd = build_llama_server_cmd(
        Path("/bin/llama-server"),
        prof,
        mres,
        system_ram_gb=51.0,
        available_ram_gb=46.0,
        physical_cores=4,
    )
    assert cmd.count("--lazy-mode") == 1
    assert cmd[cmd.index("--lazy-mode") + 1] == "on"
    assert cmd.count("--cache-ram") == 1
    assert cmd[cmd.index("--cache-ram") + 1] == "1234"
    assert cmd.count("-t") == 1
    assert cmd[cmd.index("-t") + 1] == "2"


def test_build_llama_server_cmd_omits_no_warmup_on_ptx_jit_arch(tmp_path):
    prof = _sample_profile(parallel=1, cache_reuse=None)
    mres = ModelPathResult(
        model_path=tmp_path / "m.gguf",
        shard_paths=(tmp_path / "m.gguf",),
        use_no_mmap=False,
        source="local_ssd",
    )
    cmd = build_llama_server_cmd(
        binary=tmp_path / "llama-server",
        profile=prof,
        model_res=mres,
        cuda_arch="sm_75",
    )
    assert "--no-warmup" not in cmd


def test_build_llama_server_cmd_respects_explicit_no_warmup_in_profile(tmp_path):
    base = _sample_profile(parallel=1, cache_reuse=None)
    prof = ResolvedProfile(**{**base.__dict__, "extra_flags": ("--no-warmup",)})
    mres = ModelPathResult(
        model_path=tmp_path / "m.gguf",
        shard_paths=(tmp_path / "m.gguf",),
        use_no_mmap=False,
        source="local_ssd",
    )
    cmd = build_llama_server_cmd(
        binary=tmp_path / "llama-server",
        profile=prof,
        model_res=mres,
        cuda_arch="sm_75",
    )
    assert "--no-warmup" in cmd


def test_build_llama_server_env_sets_cuda_cache(tmp_path):
    cache_dir = tmp_path / "nv-cache"
    env = build_llama_server_env("sk-test", base_env={}, cuda_cache_dir=cache_dir)
    assert env["CUDA_CACHE_PATH"] == str(cache_dir)
    assert env["CUDA_CACHE_MAXSIZE"] == str(2 * 1024**3)
    assert env["CUDA_CACHE_DISABLE"] == "0"
    assert cache_dir.is_dir()


def test_start_llama_server_forwards_hardware_and_cuda_cache(tmp_path, monkeypatch):
    from colab_llm.server import start_llama_server

    captured = {}

    def fake_popen(cmd, env, stdout, stderr):
        captured["cmd"] = cmd
        captured["env"] = env
        return object()

    monkeypatch.setattr("colab_llm.server.ensure_port_available", lambda h, p: None)
    monkeypatch.setattr("colab_llm.server.subprocess.Popen", fake_popen)

    prof = _sample_profile(parallel=1, cache_reuse=None)
    mres = ModelPathResult(
        model_path=tmp_path / "m.gguf",
        shard_paths=(tmp_path / "m.gguf",),
        use_no_mmap=False,
        source="local_ssd",
    )
    start_llama_server(
        binary=tmp_path / "llama-server",
        profile=prof,
        model_res=mres,
        api_key="sk-test",
        system_ram_gb=51.0,
        available_ram_gb=48.0,
        physical_cores=4,
        cuda_arch="sm_75",
        cuda_cache_dir=tmp_path / "nv-cache",
    )
    assert "--cache-ram" in captured["cmd"]
    assert "-t" in captured["cmd"]
    assert "--no-warmup" not in captured["cmd"]
    assert captured["env"]["CUDA_CACHE_PATH"] == str(tmp_path / "nv-cache")


def test_build_llama_server_cmd_enable_vision_false_omits_mmproj(tmp_path) -> None:
    prof = _sample_profile(parallel=1)
    mres = ModelPathResult(
        model_path=tmp_path / "model.gguf",
        shard_paths=(tmp_path / "model.gguf",),
        source="local_ssd",
        use_no_mmap=False,
        mmproj_path=tmp_path / "mmproj-F16.gguf",
    )
    cmd_on = build_llama_server_cmd(tmp_path / "llama-server", prof, mres, enable_vision=True)
    cmd_off = build_llama_server_cmd(tmp_path / "llama-server", prof, mres, enable_vision=False)
    assert "--mmproj" in cmd_on
    assert "--mmproj" not in cmd_off


def test_build_llama_server_cmd_emits_moe_ngram_mod_tuning(tmp_path) -> None:
    prof = ResolvedProfile(
        model_id="test/moe",
        hf_repo="test/moe",
        quant="IQ2_S",
        fallback_quant=None,
        ngl=99,
        ctx_size=65536,
        parallel=1,
        continuous_batching=False,
        cache_reuse=None,
        flash_attn="on",
        cache_type_k="q8_0",
        cache_type_v="q8_0",
        jinja=True,
        extra_flags=(),
        sampling={},
        estimated_vram_gb=12.0,
        architecture="moe",
    )
    mres = ModelPathResult(
        model_path=tmp_path / "model.gguf",
        shard_paths=(tmp_path / "model.gguf",),
        source="local_ssd",
        use_no_mmap=False,
    )
    cmd = build_llama_server_cmd(tmp_path / "llama-server", prof, mres, system_ram_gb=12.7)
    assert "--spec-type" in cmd and cmd[cmd.index("--spec-type") + 1] == "ngram-mod"
    assert (
        "--spec-ngram-mod-n-match" in cmd and cmd[cmd.index("--spec-ngram-mod-n-match") + 1] == "24"
    )
    assert "--spec-ngram-mod-n-min" in cmd and cmd[cmd.index("--spec-ngram-mod-n-min") + 1] == "32"
    assert "--spec-ngram-mod-n-max" in cmd and cmd[cmd.index("--spec-ngram-mod-n-max") + 1] == "64"
    assert "--cache-reuse" in cmd and cmd[cmd.index("--cache-reuse") + 1] == "256"


def test_build_llama_server_cmd_backend_sampling_opt_in(tmp_path) -> None:
    prof = _sample_profile(parallel=1)
    mres = ModelPathResult(
        model_path=tmp_path / "model.gguf",
        shard_paths=(tmp_path / "model.gguf",),
        source="local_ssd",
        use_no_mmap=False,
    )
    cmd_default = build_llama_server_cmd(tmp_path / "llama-server", prof, mres)
    cmd_off = build_llama_server_cmd(tmp_path / "llama-server", prof, mres, backend_sampling=False)
    assert "--backend-sampling" in cmd_default
    assert "--backend-sampling" not in cmd_off


def test_build_cmd_control_vector_unscaled() -> None:
    cvec = Path("/models/cvec.gguf")
    prof = ResolvedProfile(
        model_id="test/cvec",
        hf_repo="test/cvec",
        quant="IQ3_XXS",
        fallback_quant=None,
        ngl=99,
        ctx_size=32768,
        parallel=1,
        continuous_batching=False,
        cache_reuse=None,
        flash_attn="on",
        cache_type_k="q8_0",
        cache_type_v="q8_0",
        jinja=True,
        extra_flags=(),
        sampling={},
        estimated_vram_gb=12.0,
        control_vector_filename="cvec.gguf",
    )
    mres = ModelPathResult(
        model_path=Path("/models/model.gguf"),
        shard_paths=(Path("/models/model.gguf"),),
        source="local_ssd",
        use_no_mmap=False,
        control_vector_path=cvec,
    )
    cmd = build_llama_server_cmd(Path("/bin/llama-server"), prof, mres)
    assert "--control-vector" in cmd and cmd[cmd.index("--control-vector") + 1] == str(cvec)
    assert "--control-vector-scaled" not in cmd
    assert "--control-vector-layer-range" not in cmd


def test_build_cmd_control_vector_scaled_and_layer_range() -> None:
    cvec = Path("/models/qwen4-35b-a3b-cvec-nht.gguf")
    prof = ResolvedProfile(
        model_id="alesha-pro/qwen4-35b-a3b-gsq-rco-uncensored",
        hf_repo="alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF",
        quant="IQ3_XXS",
        fallback_quant=None,
        ngl=99,
        ctx_size=131072,
        parallel=1,
        continuous_batching=False,
        cache_reuse=None,
        flash_attn="on",
        cache_type_k="q8_0",
        cache_type_v="q8_0",
        jinja=True,
        extra_flags=(),
        sampling={},
        estimated_vram_gb=12.9,
        control_vector_filename="qwen4-35b-a3b-cvec-nht.gguf",
        control_vector_scale=1.0,
        control_vector_layer_range=(1, 39),
    )
    mres = ModelPathResult(
        model_path=Path("/models/model.gguf"),
        shard_paths=(Path("/models/model.gguf"),),
        source="local_ssd",
        use_no_mmap=False,
        control_vector_path=cvec,
    )
    cmd = build_llama_server_cmd(Path("/bin/llama-server"), prof, mres)
    assert "--control-vector" not in cmd
    assert "--control-vector-scaled" in cmd
    assert cmd[cmd.index("--control-vector-scaled") + 1] == f"{cvec}:1.0"
    idx = cmd.index("--control-vector-layer-range")
    assert cmd[idx + 1 : idx + 3] == ["1", "39"]


def test_build_cmd_control_vector_disabled() -> None:
    cvec = Path("/models/cvec.gguf")
    prof = ResolvedProfile(
        model_id="test/cvec",
        hf_repo="test/cvec",
        quant="IQ3_XXS",
        fallback_quant=None,
        ngl=99,
        ctx_size=32768,
        parallel=1,
        continuous_batching=False,
        cache_reuse=None,
        flash_attn="on",
        cache_type_k="q8_0",
        cache_type_v="q8_0",
        jinja=True,
        extra_flags=(),
        sampling={},
        estimated_vram_gb=12.0,
        control_vector_filename="cvec.gguf",
        control_vector_scale=1.0,
        control_vector_layer_range=(1, 39),
    )
    mres = ModelPathResult(
        model_path=Path("/models/model.gguf"),
        shard_paths=(Path("/models/model.gguf"),),
        source="local_ssd",
        use_no_mmap=False,
        control_vector_path=cvec,
    )
    cmd = build_llama_server_cmd(Path("/bin/llama-server"), prof, mres, enable_control_vector=False)
    assert "--control-vector" not in cmd
    assert "--control-vector-scaled" not in cmd
    assert "--control-vector-layer-range" not in cmd


def test_build_cmd_control_vector_extra_flags_override() -> None:
    cvec = Path("/models/cvec.gguf")
    prof = ResolvedProfile(
        model_id="test/cvec",
        hf_repo="test/cvec",
        quant="IQ3_XXS",
        fallback_quant=None,
        ngl=99,
        ctx_size=32768,
        parallel=1,
        continuous_batching=False,
        cache_reuse=None,
        flash_attn="on",
        cache_type_k="q8_0",
        cache_type_v="q8_0",
        jinja=True,
        extra_flags=(
            "--control-vector-scaled",
            "/custom/cvec.gguf:0.5",
            "--control-vector-layer-range",
            "5",
            "20",
        ),
        sampling={},
        estimated_vram_gb=12.0,
        control_vector_filename="cvec.gguf",
        control_vector_scale=1.0,
        control_vector_layer_range=(1, 39),
    )
    mres = ModelPathResult(
        model_path=Path("/models/model.gguf"),
        shard_paths=(Path("/models/model.gguf"),),
        source="local_ssd",
        use_no_mmap=False,
        control_vector_path=cvec,
    )
    cmd = build_llama_server_cmd(Path("/bin/llama-server"), prof, mres)
    assert cmd.count("--control-vector-scaled") == 1
    assert cmd[cmd.index("--control-vector-scaled") + 1] == "/custom/cvec.gguf:0.5"
    assert cmd.count("--control-vector-layer-range") == 1
    idx = cmd.index("--control-vector-layer-range")
    assert cmd[idx + 1 : idx + 3] == ["5", "20"]


def test_build_cmd_control_vector_coexists_with_ple_mmproj_mtp() -> None:
    cvec = Path("/models/cvec.gguf")
    ple = Path("/models/ngram.gguf")
    mmproj = Path("/models/mmproj.gguf")
    mtp = Path("/models/mtp.gguf")
    prof = ResolvedProfile(
        model_id="test/all-aux",
        hf_repo="test/all-aux",
        quant="IQ3_XXS",
        fallback_quant=None,
        ngl=99,
        ctx_size=131072,
        parallel=1,
        continuous_batching=False,
        cache_reuse=None,
        flash_attn="on",
        cache_type_k="q8_0",
        cache_type_v="q8_0",
        jinja=True,
        extra_flags=("--spec-type", "draft-mtp"),
        sampling={},
        estimated_vram_gb=18.0,
        control_vector_filename="cvec.gguf",
        control_vector_scale=1.0,
        control_vector_layer_range=(1, 39),
    )
    mres = ModelPathResult(
        model_path=Path("/models/model.gguf"),
        shard_paths=(Path("/models/model.gguf"),),
        source="local_ssd",
        use_no_mmap=False,
        mmproj_path=mmproj,
        mtp_path=mtp,
        ple_path=ple,
        control_vector_path=cvec,
    )
    cmd = build_llama_server_cmd(Path("/bin/llama-server"), prof, mres)
    assert "--ple" in cmd and cmd[cmd.index("--ple") + 1] == str(ple)
    assert "--mmproj" in cmd and cmd[cmd.index("--mmproj") + 1] == str(mmproj)
    assert "--spec-draft-model" in cmd and cmd[cmd.index("--spec-draft-model") + 1] == str(mtp)
    assert "--spec-type" in cmd and cmd[cmd.index("--spec-type") + 1] == "draft-mtp"
    assert "--control-vector-scaled" in cmd
    assert cmd[cmd.index("--control-vector-scaled") + 1] == f"{cvec}:1.0"
    idx = cmd.index("--control-vector-layer-range")
    assert cmd[idx + 1 : idx + 3] == ["1", "39"]


def test_wait_for_server_ready_uses_engine_name_in_errors():
    class _ExitedProc:
        def poll(self) -> int:
            return 3

    with pytest.raises(RuntimeError, match="strata exited prematurely with code 3"):
        wait_for_server_ready(
            "http://127.0.0.1:18080",
            api_key="tok123",
            timeout_s=5.0,
            poll_interval_s=0.0,
            http_get=lambda url, headers, timeout_s: (503, {}),
            process=_ExitedProc(),
            engine_name="strata",
        )
    with pytest.raises(TimeoutError, match="strata did not become ready"):
        wait_for_server_ready(
            "http://127.0.0.1:18080",
            api_key="tok123",
            timeout_s=0.01,
            poll_interval_s=0.005,
            http_get=lambda url, headers, timeout_s: (503, {}),
            engine_name="strata",
        )


def test_stop_server_waits_and_kills_a_process_that_will_not_exit():
    import subprocess

    from colab_llm.server import stop_server

    class _Proc:
        def __init__(self, exits: bool) -> None:
            self.exits, self.calls = exits, []

        def poll(self):
            return None

        def terminate(self) -> None:
            self.calls.append("terminate")

        def wait(self, timeout=None):
            self.calls.append(f"wait {timeout}")
            if not self.exits and "kill" not in self.calls:
                raise subprocess.TimeoutExpired("srv", timeout)
            return 0

        def kill(self) -> None:
            self.calls.append("kill")

    polite = _Proc(exits=True)
    stop_server(polite, timeout=30)
    assert polite.calls == ["terminate", "wait 30"]
    stubborn = _Proc(exits=False)
    stop_server(stubborn, timeout=30)
    assert stubborn.calls == ["terminate", "wait 30", "kill", "wait 10"]
    stop_server(None)


def test_stop_server_skips_a_process_that_already_exited():
    from colab_llm.server import stop_server

    class _Done:
        def poll(self):
            return 0

        def terminate(self) -> None:
            raise AssertionError("must not signal an exited process")

    stop_server(_Done())


def test_build_llama_server_cmd_respects_short_and_negation_flag_aliases():
    prof = _sample_profile(parallel=2, cache_reuse=256)
    prof = ResolvedProfile(
        **{
            **prof.__dict__,
            "extra_flags": (
                "-no-kvu",
                "-cmoe",
                "-lm",
                "mmap",
                "-lzm",
                "off",
                "-mm",
                "/custom/mmproj.gguf",
                "-cram",
                "0",
            ),
        }
    )
    mres = ModelPathResult(
        model_path=Path("/drive/m.gguf"),
        shard_paths=(Path("/drive/m.gguf"),),
        mmproj_path=Path("/drive/default-mmproj.gguf"),
        use_no_mmap=True,
        source="drive_direct",
    )
    cmd = build_llama_server_cmd(
        binary=Path("/bin/llama-server"),
        profile=prof,
        model_res=mres,
        system_ram_gb=12.7,
        available_ram_gb=10.0,
        vram_mb=15360,
        physical_cores=2,
    )
    assert "--kv-unified" not in cmd
    assert "--load-mode" not in cmd
    assert "--lazy-mode" not in cmd
    assert "--mmproj" not in cmd
    assert "--cache-ram" not in cmd
    assert "-no-kvu" in cmd
    assert "-cram" in cmd
