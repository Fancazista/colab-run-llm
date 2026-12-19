"""llama-server command builder, environment setup, launch, and readiness healthcheck."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from colab_llm.autotune import compute_autotune_decision
from colab_llm.logging_mgr import redact_text
from colab_llm.profiles import ResolvedProfile
from colab_llm.storage import ModelPathResult


class PollableProcess(Protocol):
    def poll(self) -> int | None: ...


HttpGetFn = Callable[[str, dict[str, str], float], tuple[int, dict[str, Any]]]
ProgressFn = Callable[[float, str], None]


def _default_http_get(
    url: str, headers: dict[str, str], timeout_s: float
) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            payload = json.loads(raw) if raw.strip() else {}
            return (resp.status, payload)
    except urllib.error.HTTPError as exc:
        return (exc.code, {})
    except (OSError, ValueError):
        return (0, {})


def ensure_port_available(host: str, port: int) -> None:
    """Raise RuntimeError if TCP host:port is already in use."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        # On POSIX, allow rebinding a TIME_WAIT port left by a just-stopped server.
        # Skip on Windows, where SO_REUSEADDR lets bind() share an active listener.
        if os.name != "nt":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError as exc:
            raise RuntimeError(f"Port {port} on {host} is already in use: {exc}") from exc


def build_llama_server_cmd(
    binary: Path,
    profile: ResolvedProfile,
    model_res: ModelPathResult,
    host: str = "127.0.0.1",
    port: int = 18080,
    mmproj_path: Path | None = None,
    mtp_path: Path | None = None,
    ple_path: Path | None = None,
    control_vector_path: Path | None = None,
    system_ram_gb: float | None = None,
    available_ram_gb: float | None = None,
    vram_mb: int | None = None,
    physical_cores: int | None = None,
    cuda_arch: str | None = None,
    enable_vision: bool = True,
    enable_control_vector: bool = True,
    backend_sampling: bool = True,
) -> list[str]:
    """Build llama-server CLI arguments without exposing secrets on the command line."""
    cmd = [
        str(binary),
        "-m",
        str(model_res.model_path),
        "--host",
        host,
        "--port",
        str(port),
        "--alias",
        profile.model_id,
        "-ngl",
        str(profile.ngl),
        "-c",
        str(profile.ctx_size),
        "-np",
        str(profile.parallel),
        "-fa",
        profile.flash_attn,
        "-ctk",
        profile.cache_type_k,
        "-ctv",
        profile.cache_type_v,
    ]
    if profile.jinja:
        cmd.append("--jinja")
    if profile.continuous_batching:
        cmd.append("-cb")
    if (
        profile.parallel > 1
        and "--kv-unified" not in profile.extra_flags
        and "-kvu" not in profile.extra_flags
    ):
        cmd.append("--kv-unified")
    if profile.cache_reuse is not None:
        cmd.extend(["--cache-reuse", str(profile.cache_reuse)])
    effective_ple = ple_path if ple_path is not None else model_res.ple_path
    ple_size_gb = 0.0
    if effective_ple is not None:
        try:
            ple_size_gb = effective_ple.stat().st_size / (1024.0**3)
        except OSError:
            ple_size_gb = 0.0
    has_cpu_offload = any(
        flag in ("-ot", "--override-tensor", "--n-cpu-moe", "-ncmoe")
        or flag.startswith("--override-tensor=")
        or flag.startswith("--n-cpu-moe=")
        for flag in profile.extra_flags
    )
    effective_mtp = mtp_path if mtp_path is not None else model_res.mtp_path
    has_mtp = any(
        flag in ("--spec-draft-model", "-md", "--model-draft")
        or flag.startswith("--spec-draft-model=")
        or flag.startswith("--model-draft=")
        for flag in profile.extra_flags
    )
    decision = compute_autotune_decision(
        system_ram_gb=system_ram_gb,
        available_ram_gb=available_ram_gb,
        vram_mb=vram_mb,
        physical_cores=physical_cores,
        ple_size_gb=ple_size_gb,
        use_no_mmap=model_res.use_no_mmap,
        has_cpu_offload=has_cpu_offload,
        cuda_arch=cuda_arch,
        has_mtp_draft=bool(effective_mtp is not None or has_mtp),
        architecture=profile.architecture,
    )
    if (
        not decision.use_warmup
        and "--no-warmup" not in profile.extra_flags
        and "--warmup" not in profile.extra_flags
    ):
        cmd.append("--no-warmup")
    has_load_mode = any(
        flag == "--load-mode" or flag.startswith("--load-mode=") for flag in profile.extra_flags
    )
    if not has_load_mode and decision.load_mode is not None:
        cmd.extend(["--load-mode", decision.load_mode])
    has_lazy_mode = any(
        flag == "--lazy-mode" or flag.startswith("--lazy-mode=") for flag in profile.extra_flags
    )
    if not has_lazy_mode and decision.lazy_mode is not None:
        cmd.extend(["--lazy-mode", decision.lazy_mode])
    has_ple = any(
        flag in ("--ple", "--shard") or flag.startswith("--ple=") or flag.startswith("--shard=")
        for flag in profile.extra_flags
    )
    if effective_ple is not None and not has_ple:
        cmd.extend(["--ple", str(effective_ple)])
    effective_mmproj = (
        (mmproj_path if mmproj_path is not None else model_res.mmproj_path)
        if enable_vision
        else None
    )
    has_mmproj = any(
        flag == "--mmproj" or flag.startswith("--mmproj=") for flag in profile.extra_flags
    )
    if effective_mmproj is not None and not has_mmproj:
        cmd.extend(["--mmproj", str(effective_mmproj)])
    if effective_mtp is not None and not has_mtp:
        cmd.extend(["--spec-draft-model", str(effective_mtp)])
    effective_cvec = (
        (control_vector_path if control_vector_path is not None else model_res.control_vector_path)
        if enable_control_vector
        else None
    )
    has_cvec = any(
        flag in ("--control-vector", "--control-vector-scaled")
        or flag.startswith("--control-vector=")
        or flag.startswith("--control-vector-scaled=")
        for flag in profile.extra_flags
    )
    has_cvec_range = any(
        flag == "--control-vector-layer-range" or flag.startswith("--control-vector-layer-range=")
        for flag in profile.extra_flags
    )
    if effective_cvec is not None:
        if not has_cvec:
            if profile.control_vector_scale is not None:
                cmd.extend(
                    ["--control-vector-scaled", f"{effective_cvec}:{profile.control_vector_scale}"]
                )
            else:
                cmd.extend(["--control-vector", str(effective_cvec)])
        if profile.control_vector_layer_range is not None and not has_cvec_range:
            start_layer, end_layer = profile.control_vector_layer_range
            cmd.extend(["--control-vector-layer-range", str(start_layer), str(end_layer)])
    has_spec_flag = any(
        flag in ("--spec-type", "--spec-default") or flag.startswith("--spec-type=")
        for flag in profile.extra_flags
    )
    has_ngram_mod_flag = any(flag.startswith("--spec-ngram-mod-") for flag in profile.extra_flags)
    if decision.spec_type is not None and not has_spec_flag:
        cmd.extend(["--spec-type", decision.spec_type])
        if decision.spec_ngram_mod_args and not has_ngram_mod_flag:
            cmd.extend(decision.spec_ngram_mod_args)
    sampling_flag_map = (
        ("temp", "--temp"),
        ("top_p", "--top-p"),
        ("top_k", "--top-k"),
        ("min_p", "--min-p"),
    )
    for key, cli_flag in sampling_flag_map:
        if key not in profile.sampling:
            continue
        has_flag = any(
            flag == cli_flag or flag.startswith(f"{cli_flag}=") for flag in profile.extra_flags
        )
        if not has_flag:
            val = profile.sampling[key]
            formatted = str(int(val)) if key == "top_k" else str(val)
            cmd.extend([cli_flag, formatted])
    if (
        backend_sampling
        and "--backend-sampling" not in profile.extra_flags
        and "-bs" not in profile.extra_flags
    ):
        cmd.append("--backend-sampling")
    if profile.extra_flags:
        cmd.extend(profile.extra_flags)
    has_cache_ram = any(
        flag == "--cache-ram" or flag.startswith("--cache-ram=") for flag in profile.extra_flags
    )
    if (
        not has_cache_ram
        and (system_ram_gb is not None or available_ram_gb is not None)
        and decision.cache_ram_mb is not None
    ):
        cmd.extend(["--cache-ram", str(decision.cache_ram_mb)])
    has_cache_reuse = any(
        flag == "--cache-reuse" or flag.startswith("--cache-reuse=") for flag in profile.extra_flags
    )
    if profile.cache_reuse is None and not has_cache_reuse and decision.cache_reuse is not None:
        cmd.extend(["--cache-reuse", str(decision.cache_reuse)])
    has_threads = any(
        flag in ("-t", "--threads") or flag.startswith("--threads=") for flag in profile.extra_flags
    )
    if not has_threads and decision.threads is not None:
        cmd.extend(["-t", str(decision.threads)])
    has_threads_batch = any(
        flag in ("-tb", "--threads-batch") or flag.startswith("--threads-batch=")
        for flag in profile.extra_flags
    )
    if not has_threads_batch and decision.threads_batch is not None:
        cmd.extend(["-tb", str(decision.threads_batch)])
    has_batch = any(
        flag in ("-b", "--batch-size") or flag.startswith("--batch-size=")
        for flag in profile.extra_flags
    )
    if not has_batch and decision.batch_size is not None:
        cmd.extend(["-b", str(decision.batch_size)])
    has_ubatch = any(
        flag in ("-ub", "--ubatch-size") or flag.startswith("--ubatch-size=")
        for flag in profile.extra_flags
    )
    if not has_ubatch and decision.ubatch_size is not None:
        cmd.extend(["-ub", str(decision.ubatch_size)])
    has_moe_cache = any(
        flag == "--moe-cache-mib" or flag.startswith("--moe-cache-mib=")
        for flag in profile.extra_flags
    )
    if not has_moe_cache and decision.moe_cache_mib is not None:
        cmd.extend(["--moe-cache-mib", str(decision.moe_cache_mib)])
    return cmd


def build_llama_server_env(
    api_key: str,
    base_env: Mapping[str, str] | None = None,
    lib_dir: Path | None = None,
    cuda_cache_dir: Path | None = None,
    cuda_cache_maxsize_bytes: int = 2 * 1024**3,
) -> dict[str, str]:
    """Build process environment with LLAMA_API_KEY, LD_LIBRARY_PATH, and optional CUDA JIT cache."""
    if not api_key or not api_key.strip():
        raise ValueError("api_key must be a non-empty string")
    env = dict(os.environ if base_env is None else base_env)
    env["LLAMA_API_KEY"] = api_key
    if lib_dir is not None:
        existing = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{lib_dir}:{existing}" if existing else str(lib_dir)
    if cuda_cache_dir is not None:
        cuda_cache_dir.mkdir(parents=True, exist_ok=True)
        env["CUDA_CACHE_PATH"] = str(cuda_cache_dir)
        env["CUDA_CACHE_MAXSIZE"] = str(cuda_cache_maxsize_bytes)
        env["CUDA_CACHE_DISABLE"] = "0"
    return env


def start_llama_server(
    binary: Path,
    profile: ResolvedProfile,
    model_res: ModelPathResult,
    api_key: str,
    log_path: Path | None = None,
    host: str = "127.0.0.1",
    port: int = 18080,
    truncate_log: bool = False,
    system_ram_gb: float | None = None,
    available_ram_gb: float | None = None,
    vram_mb: int | None = None,
    physical_cores: int | None = None,
    cuda_arch: str | None = None,
    cuda_cache_dir: Path | None = None,
    cmd_override: Sequence[str] | None = None,
    enable_vision: bool = True,
    enable_control_vector: bool = True,
    backend_sampling: bool = True,
) -> subprocess.Popen:
    """Launch llama-server as a background subprocess bound to loopback."""
    ensure_port_available(host, port)
    cmd = (
        list(cmd_override)
        if cmd_override is not None
        else build_llama_server_cmd(
            binary,
            profile,
            model_res,
            host=host,
            port=port,
            system_ram_gb=system_ram_gb,
            available_ram_gb=available_ram_gb,
            vram_mb=vram_mb,
            physical_cores=physical_cores,
            cuda_arch=cuda_arch,
            enable_vision=enable_vision,
            enable_control_vector=enable_control_vector,
            backend_sampling=backend_sampling,
        )
    )
    env = build_llama_server_env(api_key, lib_dir=binary.parent, cuda_cache_dir=cuda_cache_dir)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        mode = "wb" if truncate_log else "ab"
        with log_path.open(mode) as log_fh:
            return subprocess.Popen(cmd, env=env, stdout=log_fh, stderr=subprocess.STDOUT)
    return subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def _read_redacted_last_line(
    log_path: Path | None, secrets: Sequence[str | None], max_chars: int = 120
) -> str:
    if log_path is None or not log_path.exists():
        return ""
    try:
        lines = [
            line.strip()
            for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            if line.strip()
        ]
    except OSError:
        return ""
    if not lines:
        return ""
    redacted = redact_text(lines[-1], secrets)
    return redacted[:max_chars]


def wait_for_server_ready(
    base_url: str,
    api_key: str,
    timeout_s: float = 300.0,
    poll_interval_s: float = 0.5,
    http_get: HttpGetFn = _default_http_get,
    process: PollableProcess | None = None,
    log_path: Path | None = None,
    extra_secrets: Sequence[str | None] = (),
    engine_name: str = "llama-server",
    on_progress: ProgressFn | None = None,
    progress_interval_s: float = 20.0,
) -> dict[str, Any]:
    """Poll /health until HTTP 200, then verify authenticated GET /v1/models."""
    root = base_url.rstrip("/")
    started_at = time.monotonic()
    deadline = started_at + timeout_s
    next_progress = started_at + progress_interval_s
    auth_headers = {"Authorization": f"Bearer {api_key}"}

    while time.monotonic() < deadline:
        if process is not None:
            exit_code = process.poll()
            if exit_code is not None:
                tail = ""
                if log_path is not None and log_path.exists():
                    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                    tail = redact_text("\n".join(lines[-20:]), [api_key, *extra_secrets])
                msg = f"{engine_name} exited prematurely with code {exit_code}"
                if tail:
                    msg = f"{msg}\nLast log lines:\n{tail}"
                raise RuntimeError(msg)
        status, _ = http_get(f"{root}/health", {}, 5.0)
        if status == 200:
            m_status, models_payload = http_get(f"{root}/v1/models", auth_headers, 10.0)
            if m_status == 200:
                return models_payload
        now = time.monotonic()
        if on_progress is not None and now >= next_progress:
            last_line = _read_redacted_last_line(log_path, [api_key, *extra_secrets])
            on_progress(now - started_at, last_line)
            next_progress = now + progress_interval_s
        time.sleep(poll_interval_s)

    raise TimeoutError(f"{engine_name} did not become ready at {root} within {timeout_s}s")


def stop_server(proc: Any, timeout: float = 30.0) -> None:
    """Stop a server handle (Popen or StrataServer) and wait until it is gone.

    terminate() only signals: a new server started right after it found the port still taken.
    """
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)
