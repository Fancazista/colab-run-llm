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


def default_http_get(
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
        # On POSIX, allow rebinding a TIME_WAIT port left by a recently stopped server.
        # Skip on Windows, where SO_REUSEADDR lets bind() share an active listener.
        if os.name != "nt":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError as exc:
            raise RuntimeError(f"Port {port} on {host} is already in use: {exc}") from exc


def _has_flag(extra_flags: Sequence[str], *names: str) -> bool:
    return any(
        flag in names or any(flag.startswith(f"{name}=") for name in names if name.startswith("--"))
        for flag in extra_flags
    )


_SAMPLING_FLAG_MAP: tuple[tuple[str, str], ...] = (
    ("temp", "--temp"),
    ("top_p", "--top-p"),
    ("top_k", "--top-k"),
    ("min_p", "--min-p"),
)


def _base_server_flags(
    binary: Path,
    profile: ResolvedProfile,
    model_res: ModelPathResult,
    host: str,
    port: int,
) -> list[str]:
    flags = [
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
        flags.append("--jinja")
    if profile.continuous_batching:
        flags.append("-cb")
    if profile.parallel > 1 and not _has_flag(
        profile.extra_flags, "--kv-unified", "-kvu", "--no-kv-unified", "-no-kvu"
    ):
        flags.append("--kv-unified")
    if profile.cache_reuse is not None:
        flags.extend(["--cache-reuse", str(profile.cache_reuse)])
    return flags


def _aux_asset_flags(
    profile: ResolvedProfile,
    effective_ple: Path | None,
    effective_mmproj: Path | None,
    effective_mtp: Path | None,
    effective_cvec: Path | None,
    has_mtp: bool,
) -> list[str]:
    flags: list[str] = []
    if effective_ple is not None and not _has_flag(profile.extra_flags, "--ple", "--shard"):
        flags.extend(["--ple", str(effective_ple)])
    if effective_mmproj is not None and not _has_flag(profile.extra_flags, "--mmproj", "-mm"):
        flags.extend(["--mmproj", str(effective_mmproj)])
    if effective_mtp is not None and not has_mtp:
        flags.extend(["--spec-draft-model", str(effective_mtp)])
    if effective_cvec is not None:
        if not _has_flag(profile.extra_flags, "--control-vector", "--control-vector-scaled"):
            if profile.control_vector_scale is not None:
                flags.extend(
                    ["--control-vector-scaled", f"{effective_cvec}:{profile.control_vector_scale}"]
                )
            else:
                flags.extend(["--control-vector", str(effective_cvec)])
        if profile.control_vector_layer_range is not None and not _has_flag(
            profile.extra_flags, "--control-vector-layer-range"
        ):
            start_layer, end_layer = profile.control_vector_layer_range
            flags.extend(["--control-vector-layer-range", str(start_layer), str(end_layer)])
    return flags


def _pre_extra_tuning_flags(
    profile: ResolvedProfile,
    decision: Any,
    *,
    effective_ple: Path | None,
    effective_mmproj: Path | None,
    effective_mtp: Path | None,
    effective_cvec: Path | None,
    has_mtp: bool,
    backend_sampling: bool,
) -> list[str]:
    flags: list[str] = []
    if not decision.use_warmup and not _has_flag(profile.extra_flags, "--no-warmup", "--warmup"):
        flags.append("--no-warmup")
    if not _has_flag(profile.extra_flags, "--load-mode", "-lm") and decision.load_mode is not None:
        flags.extend(["--load-mode", decision.load_mode])
    if not _has_flag(profile.extra_flags, "--lazy-mode", "-lzm") and decision.lazy_mode is not None:
        flags.extend(["--lazy-mode", decision.lazy_mode])
    flags.extend(
        _aux_asset_flags(
            profile, effective_ple, effective_mmproj, effective_mtp, effective_cvec, has_mtp
        )
    )
    has_spec_flag = _has_flag(profile.extra_flags, "--spec-type", "--spec-default")
    has_ngram_mod_flag = any(flag.startswith("--spec-ngram-mod-") for flag in profile.extra_flags)
    if decision.spec_type is not None and not has_spec_flag:
        flags.extend(["--spec-type", decision.spec_type])
        if decision.spec_ngram_mod_args and not has_ngram_mod_flag:
            flags.extend(decision.spec_ngram_mod_args)
    for key, cli_flag in _SAMPLING_FLAG_MAP:
        if key in profile.sampling and not _has_flag(profile.extra_flags, cli_flag):
            val = profile.sampling[key]
            flags.extend([cli_flag, str(int(val)) if key == "top_k" else str(val)])
    if backend_sampling and not _has_flag(profile.extra_flags, "--backend-sampling", "-bs"):
        flags.append("--backend-sampling")
    return flags


def _post_extra_tuning_flags(
    profile: ResolvedProfile,
    decision: Any,
    *,
    system_ram_gb: float | None,
    available_ram_gb: float | None,
) -> list[str]:
    flags: list[str] = []
    if (
        not _has_flag(profile.extra_flags, "--cache-ram", "-cram")
        and (system_ram_gb is not None or available_ram_gb is not None)
        and decision.cache_ram_mb is not None
    ):
        flags.extend(["--cache-ram", str(decision.cache_ram_mb)])
    if (
        profile.cache_reuse is None
        and not _has_flag(profile.extra_flags, "--cache-reuse")
        and decision.cache_reuse is not None
    ):
        flags.extend(["--cache-reuse", str(decision.cache_reuse)])
    for names, value in (
        (("-t", "--threads"), decision.threads),
        (("-tb", "--threads-batch"), decision.threads_batch),
        (("-b", "--batch-size"), decision.batch_size),
        (("-ub", "--ubatch-size"), decision.ubatch_size),
        (("--moe-cache-mib",), decision.moe_cache_mib),
    ):
        if value is not None and not _has_flag(profile.extra_flags, *names):
            flags.extend([names[0], str(value)])
    return flags


def _paths_size_gb(paths: Sequence[Path]) -> float | None:
    total = 0
    seen = False
    for path in paths:
        try:
            total += path.stat().st_size
            seen = True
        except OSError:
            continue
    return (total / (1024.0**3)) if seen else None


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
    effective_ple = ple_path if ple_path is not None else model_res.ple_path
    ple_size_gb = 0.0
    if effective_ple is not None:
        try:
            ple_size_gb = effective_ple.stat().st_size / (1024.0**3)
        except OSError:
            ple_size_gb = 0.0
    effective_mmproj = (
        (mmproj_path if mmproj_path is not None else model_res.mmproj_path)
        if enable_vision
        else None
    )
    effective_mtp = mtp_path if mtp_path is not None else model_res.mtp_path
    effective_cvec = (
        (control_vector_path if control_vector_path is not None else model_res.control_vector_path)
        if enable_control_vector
        else None
    )
    has_cpu_offload = _has_flag(
        profile.extra_flags,
        "-ot",
        "--override-tensor",
        "--n-cpu-moe",
        "-ncmoe",
        "--cpu-moe",
        "-cmoe",
    )
    has_mtp = _has_flag(profile.extra_flags, "--spec-draft-model", "-md", "--model-draft")
    model_size_gb = _paths_size_gb(model_res.shard_paths or (model_res.model_path,))
    decision = compute_autotune_decision(
        system_ram_gb=system_ram_gb,
        available_ram_gb=available_ram_gb,
        vram_mb=vram_mb,
        physical_cores=physical_cores,
        ple_size_gb=ple_size_gb,
        model_size_gb=model_size_gb,
        use_no_mmap=model_res.use_no_mmap,
        has_cpu_offload=has_cpu_offload,
        cuda_arch=cuda_arch,
        has_mtp_draft=bool(effective_mtp is not None or has_mtp),
        architecture=profile.architecture,
    )
    cmd = _base_server_flags(binary, profile, model_res, host, port)
    cmd.extend(
        _pre_extra_tuning_flags(
            profile,
            decision,
            effective_ple=effective_ple,
            effective_mmproj=effective_mmproj,
            effective_mtp=effective_mtp,
            effective_cvec=effective_cvec,
            has_mtp=has_mtp,
            backend_sampling=backend_sampling,
        )
    )
    if profile.extra_flags:
        cmd.extend(profile.extra_flags)
    cmd.extend(
        _post_extra_tuning_flags(
            profile,
            decision,
            system_ram_gb=system_ram_gb,
            available_ram_gb=available_ram_gb,
        )
    )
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


def _pick_progress_log_path(
    log_path: Path | None,
    progress_log_fn: Callable[[], Path | None] | None,
) -> Path | None:
    if progress_log_fn is None:
        return log_path
    candidate = progress_log_fn()
    if candidate is None:
        return log_path
    if log_path is None:
        return candidate
    try:
        cand_mtime_ns = candidate.stat().st_mtime_ns
    except OSError:
        return log_path
    try:
        base_mtime_ns = log_path.stat().st_mtime_ns
    except OSError:
        return candidate
    return candidate if cand_mtime_ns >= base_mtime_ns else log_path


def wait_for_server_ready(
    base_url: str,
    api_key: str,
    timeout_s: float = 300.0,
    poll_interval_s: float = 0.5,
    http_get: HttpGetFn = default_http_get,
    process: PollableProcess | None = None,
    log_path: Path | None = None,
    extra_secrets: Sequence[str | None] = (),
    engine_name: str = "llama-server",
    on_progress: ProgressFn | None = None,
    progress_interval_s: float = 20.0,
    progress_log_fn: Callable[[], Path | None] | None = None,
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
            secrets = [api_key, *extra_secrets]
            chosen = _pick_progress_log_path(log_path, progress_log_fn)
            last_line = _read_redacted_last_line(chosen, secrets)
            if not last_line and chosen != log_path:
                last_line = _read_redacted_last_line(log_path, secrets)
            on_progress(now - started_at, last_line)
            next_progress = now + progress_interval_s
        time.sleep(poll_interval_s)

    raise TimeoutError(f"{engine_name} did not become ready at {root} within {timeout_s}s")


def stop_server(proc: Any, timeout: float = 30.0) -> None:
    """Stop a Popen or StrataServer handle and wait until it exits.

    terminate() only sends a signal, so a replacement server started immediately may find the port still bound.
    """
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)
