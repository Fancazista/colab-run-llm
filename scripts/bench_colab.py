#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "jsonschema",
#   "pyyaml",
# ]
# ///
"""Optional ToS-safe benchmark CLI for colab-run-llm using official google-colab-cli.

Local mode validates a profile/GPU/mode/engine configuration, checks that `colab`
is installed (unless `--dry-run`), and runs a single one-shot `colab run` job
with live stderr streaming, a named session (`-s bench-<id>`), and automatic
teardown on completion, error, or Ctrl+C.

Remote mode (`--remote-payload`) runs inside the Colab VM, shallow-clones the
repo, executes the selected engine locally on 127.0.0.1:18080, streams the
Voxel Pagoda prompt (or a custom prompt), prints one sentinel-framed redacted
JSON report to stdout, and stops the engine.
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from contextlib import AbstractContextManager, suppress
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

COLAB_CLI_REPO_URL = "https://github.com/googlecolab/google-colab-cli"
COLAB_TOS_URL = "https://research.google.com/colaboratory/faq.html"
DEFAULT_REPO_URL = "https://github.com/Fancazista/colab-run-llm.git"
DEFAULT_REPO_REF = "main"
DEFAULT_MAX_TOKENS = 2048
DEFAULT_MIN_EVAL_MS = 50.0
DEFAULT_MIN_THROUGHPUT_TOKENS = 2
MIN_STRATA_CONTEXT = 4096
DEFAULT_TIMEOUT_S = 1800
DEFAULT_PORT = 18080
DEFAULT_PROXY_PORT = 18081
HEARTBEAT_INTERVAL_S = 15.0
STREAM_PROGRESS_EVERY = 256
JSON_START_SENTINEL = "__BENCH_JSON_START__"
JSON_END_SENTINEL = "__BENCH_JSON_END__"
DEFAULT_PROMPT = (
    "Design and create a very creative, elaborate, and detailed voxel art scene "
    "of a pagoda in a beautiful garden with trees, including some cherry blossoms. "
    "Make the scene impressive and varied and use colorful voxels. Use whatever "
    "libraries to get this done but make sure I can paste it all into a single "
    "HTML file and open it in Chrome."
)
PROMPT_PRESETS: dict[str, str] = {
    "voxel-pagoda": DEFAULT_PROMPT,
    "medical": (
        "Analyze the following fictional educational case and write a structured clinical "
        "reasoning note (differential diagnosis ranked by likelihood, supporting and "
        "opposing findings, recommended diagnostic workup, red flags, and follow-up plan). "
        "Case: A 58-year-old patient with a 20-pack-year smoking history presents with "
        "3 weeks of progressive dyspnea on exertion, dry cough, low-grade evening fevers, "
        "and mild bilateral ankle swelling. Vitals: T 37.8 C, HR 96, BP 138/84, SpO2 93% "
        "on room air."
    ),
    "coding": (
        "Design and implement a thread-safe LRU cache with optional per-entry TTL in Python "
        "3.10+ using only the standard library. Provide clear type annotations, O(1) get and "
        "put operations, lazy and explicit expiration helpers, and a comprehensive pytest "
        "test suite covering eviction, TTL expiry, and concurrent access."
    ),
}

ALLOWED_GPUS: tuple[str, ...] = ("T4", "L4", "A100", "H100")
ALLOWED_STRATA_KV: tuple[str, ...] = ("int8", "k8v4", "q4_0", "fp16")
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SECRET_ENV_SUBSTRINGS = ("TOKEN", "KEY", "SECRET", "PASSWORD", "AUTH")
GPU_TIER_CANDIDATES: dict[str, tuple[tuple[str, int, str, str], ...]] = {
    "T4": (("Tesla T4", 15360, "7.5", "sm_75"),),
    "L4": (("NVIDIA L4", 22528, "8.9", "sm_89"),),
    "A100": (
        ("NVIDIA A100-SXM4-40GB", 40960, "8.0", "sm_80"),
        ("NVIDIA A100-SXM4-80GB", 81920, "8.0", "sm_80"),
    ),
    "H100": (("NVIDIA H100 80GB HBM3", 81559, "9.0", "sm_90"),),
}


@dataclass(frozen=True)
class BenchConfig:
    """Validated benchmark configuration sent to the remote Colab VM."""

    profile: str
    gpu: str
    mode: Literal["single", "parallel"] = "single"
    engine: Literal["llama.cpp", "strata"] = "llama.cpp"
    strata_version: str = "latest"
    enable_vision: bool = True
    enable_control_vector: bool = True
    enable_backend_sampling: bool = True
    with_proxy: bool = False
    max_tokens: int = DEFAULT_MAX_TOKENS
    prompt: str = DEFAULT_PROMPT
    prompt_source: str = "preset:voxel-pagoda"
    repo_url: str = DEFAULT_REPO_URL
    repo_ref: str = DEFAULT_REPO_REF
    llama_release_tag: str = "cached_or_latest"
    port: int = DEFAULT_PORT
    proxy_port: int = DEFAULT_PROXY_PORT
    strata_set: tuple[str, ...] = ()
    strata_context: int | None = None
    strata_kv: str | None = None
    env_vars: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class PreflightResult:
    """Result of local profile/GPU/engine validation before invoking colab run."""

    config: BenchConfig
    supported_tiers: tuple[str, ...]
    warnings: tuple[str, ...]


def make_session_name() -> str:
    return f"bench-{secrets.token_hex(4)}"


def encode_payload(config: BenchConfig) -> str:
    """Encode BenchConfig as URL-safe base64 JSON for colab run argv."""
    raw = json.dumps(asdict(config), separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii")


def decode_payload(encoded: str) -> BenchConfig:
    data = json.loads(base64.urlsafe_b64decode(encoded.encode("ascii")).decode("utf-8"))
    mode = data.get("mode", "single")
    engine = data.get("engine", "llama.cpp")
    if mode not in ("single", "parallel"):
        raise ValueError(f"Invalid payload mode {mode!r}")
    if engine not in ("llama.cpp", "strata"):
        raise ValueError(f"Invalid payload engine {engine!r}")
    if "strata_set" in data and isinstance(data["strata_set"], list):
        data["strata_set"] = tuple(data["strata_set"])
    if "env_vars" in data and isinstance(data["env_vars"], list):
        data["env_vars"] = tuple((str(k), str(v)) for k, v in data["env_vars"])
    return BenchConfig(**data)


def _is_secret_env_key(key: str) -> bool:
    upper = key.upper()
    return any(tok in upper for tok in _SECRET_ENV_SUBSTRINGS)


def resolve_env_entries(entries: list[str] | tuple[str, ...]) -> tuple[tuple[str, str], ...]:
    """Parse repeatable --env entries (KEY=VAL or KEY pulled from os.environ)."""
    resolved: list[tuple[str, str]] = []
    for entry in entries:
        if "=" in entry:
            key, val = entry.split("=", 1)
        else:
            key = entry
            if key not in os.environ:
                raise ValueError(
                    f"Environment variable {key!r} is not set in environment.\n"
                    f"  Export it first or pass --env {key}=<value>."
                )
            val = os.environ[key]
        if not _ENV_KEY_RE.match(key):
            raise ValueError(
                f"Invalid --env entry {entry!r}. Expected KEY=VAL or KEY "
                "with a valid environment variable name.\n"
                "  Example: --env HF_TOKEN  or  --env STRATA_SPEC_GUMBEL=1"
            )
        resolved.append((key, val))
    return tuple(resolved)


def apply_injected_env(env_vars: tuple[tuple[str, str], ...]) -> list[str]:
    """Apply injected env vars into os.environ and return values that should be redacted."""
    secrets_found: list[str] = []
    for key, val in env_vars:
        os.environ[key] = val
        if val and _is_secret_env_key(key):
            secrets_found.append(val)
    return secrets_found


def mask_env_vars(env_vars: tuple[tuple[str, str], ...]) -> tuple[tuple[str, str], ...]:
    """Mask values of secret-looking keys for safe display in dry-run output."""
    return tuple((k, "<redacted>" if _is_secret_env_key(k) else v) for k, v in env_vars)


def redact_strata_set_entries(entries: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """Redact all values in --strata-set KEY=VAL entries for benchmark JSON reports."""
    return tuple(f"{e.split('=', 1)[0]}=<redacted>" if "=" in e else e for e in entries)


def mask_strata_set_entries(entries: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """Mask values of secret-looking --strata-set keys for safe dry-run display."""
    masked: list[str] = []
    for entry in entries:
        if "=" in entry:
            key = entry.split("=", 1)[0]
            masked.append(f"{key}=<redacted>" if _is_secret_env_key(key) else entry)
        else:
            masked.append(entry)
    return tuple(masked)


def _extract_strata_set_secrets(entries: tuple[str, ...] | list[str]) -> list[str]:
    secrets_found: list[str] = []
    for entry in entries:
        if "=" in entry:
            key, val = entry.split("=", 1)
            if val and _is_secret_env_key(key):
                secrets_found.append(val)
    return secrets_found


def needs_strata_tokenizer(profile: Any) -> bool:
    """True only for native .strata packs that lack both Strata family and build."""
    return (
        profile.strata is not None
        and profile.strata.family is None
        and profile.strata.build is None
    )


def check_strata_disk_space(
    needed_bytes: int,
    target_dir: Path,
    *,
    disk_usage_fn: Callable[[Path], Any] | None = None,
) -> str | None:
    """Return a warning message if free disk space is below Strata's prepare estimate."""
    probe = target_dir
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage_fn = disk_usage_fn if disk_usage_fn is not None else shutil.disk_usage
    free_bytes = int(usage_fn(probe).free)
    if needed_bytes > 0 and free_bytes < needed_bytes:
        need_gb = needed_bytes / (1024.0**3)
        free_gb = free_bytes / (1024.0**3)
        return (
            f"tight disk for Strata pack conversion at {target_dir}: "
            f"free={free_gb:.2f} GiB < estimated needed={need_gb:.2f} GiB"
        )
    return None


def apply_strata_overrides(profile: Any, config: BenchConfig) -> Any:
    """Return a copy of profile with BenchConfig Strata overrides applied."""
    if config.engine != "strata" or profile.strata is None:
        return profile
    merged_set = list(profile.strata.set_args)
    for item in config.strata_set:
        key = item.split("=", 1)[0]
        prefix = f"{key}="
        for idx, existing in enumerate(merged_set):
            if existing.startswith(prefix):
                merged_set[idx] = item
                break
        else:
            merged_set.append(item)
    new_strata = replace(
        profile.strata,
        kv=config.strata_kv if config.strata_kv is not None else profile.strata.kv,
        set_args=tuple(merged_set),
    )
    new_ctx = config.strata_context if config.strata_context is not None else profile.ctx_size
    return replace(profile, ctx_size=new_ctx, strata=new_strata)


def build_timestamped_out_path(
    out_dir: Path,
    config: BenchConfig,
    *,
    run_id: str | None = None,
) -> Path:
    """Build `<out_dir>/<YYYYMMDD_HHMMSS>_<gpu>-<model>-<engine>.json`."""
    if run_id and len(run_id) >= 15 and run_id[8] == "_":
        ts = run_id[:15]
    else:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    model_slug = config.profile.split("/")[-1]
    engine_slug = config.engine.replace(".", "")
    return out_dir / f"{ts}_{config.gpu.lower()}-{model_slug}-{engine_slug}.json"


def extract_sentinel_json(raw_stdout: str) -> str:
    """Extract the JSON text framed by JSON_START_SENTINEL / JSON_END_SENTINEL."""
    start = raw_stdout.find(JSON_START_SENTINEL)
    end = raw_stdout.find(JSON_END_SENTINEL)
    if start != -1 and end != -1 and end > start:
        body = raw_stdout[start + len(JSON_START_SENTINEL) : end].strip()
        json.loads(body)
        return body
    stripped = raw_stdout.strip()
    if stripped:
        json.loads(stripped)
        return stripped
    raise ValueError("No benchmark JSON payload found in remote stdout.")


def validate_preflight(
    config: BenchConfig,
    profiles_dir: Path | None = None,
) -> PreflightResult:
    """Validate GPU allowlist, profile schema, tier support, and engine compatibility locally."""
    if config.gpu not in GPU_TIER_CANDIDATES:
        allowed = ", ".join(ALLOWED_GPUS)
        raise ValueError(
            f"Unsupported --gpu {config.gpu!r}. Allowed values: {allowed}. "
            "(Strict allowlist prevents google-colab-cli from silently falling back to A100.)"
        )
    if config.mode not in ("single", "parallel"):
        raise ValueError(f"Unsupported --mode {config.mode!r}. Expected 'single' or 'parallel'.")
    if config.engine not in ("llama.cpp", "strata"):
        raise ValueError(
            f"Unsupported --engine {config.engine!r}. Expected 'llama.cpp' or 'strata'."
        )
    if config.max_tokens < 1:
        raise ValueError("--max-tokens must be >= 1.")
    has_strata_overrides = bool(
        config.strata_set or config.strata_context is not None or config.strata_kv is not None
    )
    if has_strata_overrides and config.engine != "strata":
        raise ValueError(
            "Strata override flags (--strata-set, --strata-context, --strata-kv) "
            "require --engine strata.\n"
            "  Example: uv run scripts/bench_colab.py --profile ista-daslab/qwen4-35b-a3b-gsq-rco "
            "--gpu T4 --engine strata --strata-kv q4_0 --dry-run"
        )
    for item in config.strata_set:
        if "=" not in item or not item.split("=", 1)[0].strip():
            raise ValueError(
                f"Invalid --strata-set {item!r}. Expected KEY=VAL.\n"
                "  Example: --strata-set STRATA_SPEC_GUMBEL=1"
            )
    if config.strata_context is not None and config.strata_context < MIN_STRATA_CONTEXT:
        raise ValueError(
            f"Invalid --strata-context {config.strata_context}. Must be >= {MIN_STRATA_CONTEXT}.\n"
            "  Example: --strata-context 32768"
        )
    if config.strata_kv is not None and config.strata_kv not in ALLOWED_STRATA_KV:
        allowed_kv = ", ".join(ALLOWED_STRATA_KV)
        raise ValueError(f"Invalid --strata-kv {config.strata_kv!r}. Allowed values: {allowed_kv}.")

    repo_root = Path(__file__).resolve().parents[1]
    src_dir = repo_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from colab_llm.hardware import parse_nvidia_smi
    from colab_llm.profiles import resolve_profile

    eff_profiles_dir = profiles_dir if profiles_dir is not None else repo_root / "profiles"
    candidates = GPU_TIER_CANDIDATES[config.gpu]
    supported: list[str] = []
    errors: list[str] = []

    for name, vram_mb, compute_cap, _sm in candidates:
        gpu_info = parse_nvidia_smi(f"{name}, {vram_mb}, {compute_cap}, 550.54.15")
        try:
            resolve_profile(
                model_slug=config.profile,
                gpu=gpu_info,
                mode=config.mode,
                profiles_dir=eff_profiles_dir,
                engine=config.engine,
            )
            supported.append(gpu_info.tier)
        except (FileNotFoundError, ValueError) as exc:
            errors.append(f"{gpu_info.tier}: {exc}")

    if not supported:
        detail = "; ".join(errors)
        raise ValueError(
            f"Profile {config.profile!r} ({config.engine}, {config.mode}) "
            f"cannot run on --gpu {config.gpu}: {detail}"
        )

    warnings: list[str] = []
    if config.gpu == "A100" and len(supported) == 1:
        warnings.append(
            f"colab run --gpu A100 may allocate either 40GB or 80GB; "
            f"only {supported[0]} is supported for {config.profile!r} ({config.engine}, {config.mode})."
        )
    if config.engine == "strata" and config.enable_control_vector:
        warnings.append("Strata does not use llama.cpp control vectors; flag will be ignored.")

    return PreflightResult(
        config=config,
        supported_tiers=tuple(supported),
        warnings=tuple(warnings),
    )


def build_colab_run_cmd(
    config: BenchConfig,
    *,
    auth: str = "oauth2",
    session_name: str | None = None,
    timeout_s: int = DEFAULT_TIMEOUT_S,
    script_path: Path | None = None,
    colab_bin: str = "colab",
) -> list[str]:
    """Build the one-shot `colab run` command (never passes --keep)."""
    if auth not in ("oauth2", "adc"):
        raise ValueError(f"Unsupported --auth {auth!r}. Expected 'oauth2' or 'adc'.")
    if timeout_s < 0:
        raise ValueError("--timeout must be >= 0.")
    target_script = script_path if script_path is not None else Path(__file__).resolve()
    cmd = [colab_bin]
    if auth == "adc":
        cmd.append("--auth=adc")
    cmd.extend(["run", "--gpu", config.gpu])
    if session_name:
        cmd.extend(["-s", session_name])
    cmd.extend(
        [
            "--timeout",
            str(timeout_s),
            str(target_script),
            "--remote-payload",
            encode_payload(config),
        ]
    )
    return cmd


def build_colab_stop_cmd(
    session_name: str,
    *,
    auth: str = "oauth2",
    colab_bin: str = "colab",
) -> list[str]:
    cmd = [colab_bin]
    if auth == "adc":
        cmd.append("--auth=adc")
    cmd.extend(["stop", "-s", session_name])
    return cmd


def _format_missing_colab_error() -> str:
    return (
        "Error: `colab` CLI (google-colab-cli) is not installed on PATH.\n"
        f"Install from the official repository: {COLAB_CLI_REPO_URL}\n"
        "  uv tool install google-colab-cli\n"
        "  # or: pip install google-colab-cli\n"
        "Preview without renting a GPU using --dry-run."
    )


def _progress(stage: str, msg: str) -> None:
    print(f"[bench {stage}] {msg}", file=sys.stderr, flush=True)


def _dir_size_gb(path: Path) -> float:
    total = 0
    if path.exists():
        for root, _dirs, files in os.walk(path):
            for name in files:
                try:
                    total += (Path(root) / name).stat().st_size
                except OSError:
                    continue
    return total / (1024.0**3)


def _last_log_line(path: Path, redact_fn: Callable[[str], str] | None = None) -> str:
    if not path.is_file():
        return ""
    try:
        lines = [
            ln.strip()
            for ln in path.read_text(encoding="utf-8", errors="replace").splitlines()
            if ln.strip()
        ]
    except OSError:
        return ""
    if not lines:
        return ""
    line = lines[-1]
    if redact_fn is not None:
        line = redact_fn(line)
    return line[:160]


class _Heartbeat(AbstractContextManager["_Heartbeat"]):
    def __init__(
        self,
        stage: str,
        status_fn: Callable[[], str],
        interval_s: float = HEARTBEAT_INTERVAL_S,
    ) -> None:
        self._stage = stage
        self._status_fn = status_fn
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._start = 0.0
        self._thread: threading.Thread | None = None

    def __enter__(self) -> _Heartbeat:
        self._start = time.monotonic()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while not self._stop.wait(self._interval_s):
            elapsed = time.monotonic() - self._start
            detail = self._status_fn()
            suffix = f" | {detail}" if detail else ""
            _progress(self._stage, f"still running ({elapsed:.0f}s elapsed){suffix}")


def _stream_completion_benchmark(
    *,
    host: str,
    port: int,
    api_key: str,
    model_id: str,
    prompt: str,
    max_tokens: int,
    timeout_s: float = 600.0,
    progress_every: int = STREAM_PROGRESS_EVERY,
    min_eval_ms: float = DEFAULT_MIN_EVAL_MS,
    min_throughput_tokens: int = DEFAULT_MIN_THROUGHPUT_TOKENS,
) -> dict[str, Any]:
    payload = json.dumps(
        {
            "model": model_id,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
    ).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Content-Length": str(len(payload)),
        "Authorization": f"Bearer {api_key}",
        "Connection": "close",
    }

    t0 = time.monotonic()
    ttft_ms: float | None = None
    finish_reason: str | None = None
    timings: dict[str, Any] = {}
    usage: dict[str, Any] = {}
    chunk_count = 0
    buf = b""

    conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
    try:
        conn.request("POST", "/v1/chat/completions", body=payload, headers=headers)
        resp = conn.getresponse()
        status_code = resp.status
        if status_code != 200:
            err_body = resp.read(4096).decode("utf-8", errors="replace")
            raise RuntimeError(f"Inference request failed with HTTP {status_code}: {err_body}")

        while True:
            raw = resp.read1(4096)
            if not raw:
                break
            buf += raw
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                text = line.decode("utf-8", errors="replace").strip()
                if not text.startswith("data:"):
                    continue
                data_str = text[5:].strip()
                if not data_str or data_str == "[DONE]":
                    continue
                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if isinstance(event.get("timings"), dict):
                    timings = event["timings"]
                if isinstance(event.get("usage"), dict):
                    usage = event["usage"]
                choices = event.get("choices") or []
                if choices and isinstance(choices[0], dict):
                    ch0 = choices[0]
                    if ch0.get("finish_reason") is not None:
                        finish_reason = str(ch0["finish_reason"])
                    delta = ch0.get("delta") or {}
                    has_token = any(
                        delta.get(k)
                        for k in ("content", "reasoning_content", "tool_calls", "function_call")
                    )
                    if has_token:
                        chunk_count += 1
                        if ttft_ms is None:
                            ttft_ms = (time.monotonic() - t0) * 1000.0
                            _progress("6/6 stream", f"first token at {ttft_ms:.0f} ms")
                        elif progress_every > 0 and chunk_count % progress_every == 0:
                            elapsed_s = time.monotonic() - t0
                            decode_s = max(0.001, elapsed_s - (ttft_ms / 1000.0))
                            rate = chunk_count / decode_s
                            _progress(
                                "6/6 stream",
                                f"{chunk_count} chunks ({elapsed_s:.1f}s, ~{rate:.1f} chunks/s)",
                            )
    finally:
        conn.close()

    total_ms = (time.monotonic() - t0) * 1000.0
    if timings.get("predicted_n") is not None:
        output_tokens = timings["predicted_n"]
    elif usage.get("completion_tokens") is not None:
        output_tokens = usage["completion_tokens"]
    else:
        output_tokens = chunk_count
    if timings.get("prompt_n") is not None:
        prompt_tokens = timings["prompt_n"]
    else:
        prompt_tokens = usage.get("prompt_tokens")
    prompt_ms = timings.get("prompt_ms")
    eval_ms = timings.get("predicted_ms")
    prompt_tok_s = timings.get("prompt_per_second")
    eval_tok_s = timings.get("predicted_per_second")
    if (
        eval_tok_s is None
        and isinstance(output_tokens, (int, float))
        and output_tokens >= min_throughput_tokens
        and ttft_ms is not None
        and (total_ms - ttft_ms) >= min_eval_ms
    ):
        eval_tok_s = round(output_tokens / ((total_ms - ttft_ms) / 1000.0), 2)

    return {
        "status_code": 200,
        "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
        "total_duration_ms": round(total_ms, 2),
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "prompt_eval_ms": round(prompt_ms, 2) if isinstance(prompt_ms, (int, float)) else None,
        "eval_ms": round(eval_ms, 2) if isinstance(eval_ms, (int, float)) else None,
        "prompt_eval_tok_s": (
            round(prompt_tok_s, 2) if isinstance(prompt_tok_s, (int, float)) else None
        ),
        "eval_tok_s": round(eval_tok_s, 2) if isinstance(eval_tok_s, (int, float)) else None,
        "finish_reason": finish_reason,
    }


def _bootstrap_remote_repo(repo_url: str, repo_ref: str, repo_dir: Path) -> None:
    if repo_dir.exists():
        subprocess.run(
            ["git", "-C", str(repo_dir), "fetch", "--depth", "1", "origin", repo_ref],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
        )
        subprocess.run(
            ["git", "-C", str(repo_dir), "checkout", "--force", "FETCH_HEAD"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
        )
    else:
        subprocess.run(
            ["git", "clone", "--depth", "1", "--branch", repo_ref, repo_url, str(repo_dir)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
        )

    for module_name, pip_name in (
        ("yaml", "PyYAML>=6.0"),
        ("jsonschema", "jsonschema>=4.20"),
        ("huggingface_hub", "huggingface_hub>=0.25"),
    ):
        try:
            __import__(module_name)
        except ImportError:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", pip_name],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.STDOUT,
            )


def run_remote_benchmark(config: BenchConfig) -> int:
    """Execute one benchmark inside a Google Colab VM and print sentinel-framed JSON."""
    injected_secrets = apply_injected_env(config.env_vars)
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    t_all = time.monotonic()
    work_root = Path("/content/bench-colab")
    repo_dir = Path("/content/colab-run-llm")
    _progress("1/6 bootstrap", f"cloning {config.repo_url} @ {config.repo_ref}")
    _bootstrap_remote_repo(config.repo_url, config.repo_ref, repo_dir)

    src_dir = repo_dir / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from datetime import datetime, timezone

    from colab_llm.binaries import resolve_llama_server_binary
    from colab_llm.hardware import (
        collect_hardware_profile,
        collect_resource_snapshot,
        detect_gpu_and_metrics,
        detect_system_ram_gb,
    )
    from colab_llm.logging_mgr import (
        MIN_EVAL_MS,
        MIN_THROUGHPUT_TOKENS,
        RunMetadata,
        SessionLogManager,
        build_run_id,
        parse_llama_server_metrics,
        redact_text,
    )
    from colab_llm.profiles import resolve_profile
    from colab_llm.proxy import KeepaliveProxyServer
    from colab_llm.secrets_mgr import load_session_secrets
    from colab_llm.server import (
        ensure_port_available,
        start_llama_server,
        stop_server,
        wait_for_server_ready,
    )
    from colab_llm.storage import (
        download_control_vector_to_drive,
        download_gguf_to_drive,
        download_mmproj_to_drive,
        download_mtp_to_drive,
        download_ple_to_drive,
        prepare_model_for_serving,
    )
    from colab_llm.strata_engine import (
        build_strata_env,
        build_strata_launch_cmd,
        build_strata_model_dir,
        ensure_strata_tokenizer,
        fetch_strata_metrics,
        resolve_strata_binary,
        start_strata_server,
        strata_log_sources,
        strata_prepare_bytes,
        write_strata_run_defaults,
    )

    secrets_obj = load_session_secrets()
    secrets_list = [
        secrets_obj.api_key,
        secrets_obj.hf_token,
        *injected_secrets,
        *_extract_strata_set_secrets(config.strata_set),
    ]
    gpu, hw_gpu_info, snap_gpu_info = detect_gpu_and_metrics()
    profile = resolve_profile(
        model_slug=config.profile,
        gpu=gpu,
        mode=config.mode,
        profiles_dir=repo_dir / "profiles",
        engine=config.engine,
    )
    if config.engine == "strata":
        profile = apply_strata_overrides(profile, config)
    hw_profile = collect_hardware_profile(disk_path="/content", gpu_info=hw_gpu_info)
    snap_startup = collect_resource_snapshot(disk_path="/content", gpu_snap=snap_gpu_info)
    system_ram_gb = detect_system_ram_gb()
    available_ram_gb = (snap_startup.get("ram") or {}).get("available_gb")
    physical_cores = (hw_profile.get("cpu") or {}).get("physical_cores")
    _progress(
        "2/6 hardware",
        f"{gpu.name} ({gpu.tier}, {gpu.vram_mb} MiB, driver {gpu.driver_version}) | "
        f"RAM {system_ram_gb:.2f} GiB | {profile.quant} ctx={profile.ctx_size}",
    )

    run_id = build_run_id(config.profile, gpu.tier)
    log_dir = work_root / "logs"
    log_mgr = SessionLogManager(
        metadata=RunMetadata(
            run_id=run_id,
            started_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            gpu_name=gpu.name,
            gpu_vram_mb=gpu.vram_mb,
            gpu_tier=gpu.tier,
            model_id=profile.model_id,
            model_slug=config.profile,
            quant=profile.quant,
            mode=config.mode,
            use_drive=False,
            prefer_local_ssd=True,
            llama_release_tag=config.llama_release_tag,
            engine=config.engine,
        ),
        live_root=log_dir,
        storage_logs_dir=None,
        secrets_to_redact=secrets_list,
        register_atexit=False,
    )

    models_dir = work_root / "models"
    bin_cache_dir = work_root / "bin-cache"
    local_bin_dir = work_root / "bin"
    timings_s: dict[str, float] = {}

    _progress("3/6 binary", f"resolving {config.engine} binary")
    t0 = time.monotonic()
    with _Heartbeat("3/6 binary", lambda: f"engine={config.engine}"):
        if config.engine == "strata":
            engine_bin, _ver = resolve_strata_binary(config.strata_version, bin_cache_dir)
        else:
            engine_bin = resolve_llama_server_binary(
                gpu=gpu,
                release_tag=config.llama_release_tag,
                drive_bin_dir=bin_cache_dir,
                local_bin_dir=local_bin_dir,
            )
    timings_s["bin_resolve_s"] = round(time.monotonic() - t0, 2)
    _progress("3/6 binary", f"ready in {timings_s['bin_resolve_s']}s")

    _progress("4/6 download", f"downloading {profile.hf_repo} ({profile.quant})")
    t0 = time.monotonic()
    with _Heartbeat("4/6 download", lambda: f"downloaded={_dir_size_gb(models_dir):.2f} GiB"):
        gguf_files = download_gguf_to_drive(
            hf_repo=profile.hf_repo,
            quant=profile.quant,
            fallback_quant=profile.fallback_quant,
            drive_models_dir=models_dir,
            hf_token=secrets_obj.hf_token,
            filename_contains=profile.filename_contains,
            ple_filename=(
                profile.ple_filename if profile.effective_ple_repo == profile.hf_repo else None
            ),
        )
        mmproj_file = None
        if config.engine == "llama.cpp" and config.enable_vision and profile.mmproj_filename:
            mmproj_file = download_mmproj_to_drive(
                hf_repo=profile.effective_mmproj_repo,
                mmproj_filename=profile.mmproj_filename,
                drive_models_dir=models_dir,
                hf_token=secrets_obj.hf_token,
            )
        mtp_file = None
        if profile.mtp_filename:
            mtp_file = download_mtp_to_drive(
                hf_repo=profile.effective_mtp_repo,
                mtp_filename=profile.mtp_filename,
                drive_models_dir=models_dir,
                hf_token=secrets_obj.hf_token,
            )
        ple_file = None
        if profile.ple_filename:
            ple_file = download_ple_to_drive(
                hf_repo=profile.effective_ple_repo,
                ple_filename=profile.ple_filename,
                drive_models_dir=models_dir,
                hf_token=secrets_obj.hf_token,
            )
        cvec_file = None
        if (
            config.engine == "llama.cpp"
            and config.enable_control_vector
            and profile.control_vector_filename
        ):
            cvec_file = download_control_vector_to_drive(
                hf_repo=profile.control_vector_repo or profile.hf_repo,
                control_vector_filename=profile.control_vector_filename,
                drive_models_dir=models_dir,
                hf_token=secrets_obj.hf_token,
            )
    data_dir = Path("/content/strata-data")
    strata_reserve = strata_prepare_bytes(gguf_files, data_dir) if config.engine == "strata" else 0
    if config.engine == "strata":
        disk_warning = check_strata_disk_space(strata_reserve, data_dir)
        if disk_warning:
            _progress("4/6 download", f"WARNING: {disk_warning}")
    model_res = prepare_model_for_serving(
        drive_gguf_paths=gguf_files,
        local_ssd_dir=models_dir,
        already_on_local_ssd=True,
        mmproj_path=mmproj_file,
        mtp_path=mtp_file,
        ple_path=ple_file,
        control_vector_path=cvec_file,
        reserve_bytes=strata_reserve,
    )
    timings_s["model_download_s"] = round(time.monotonic() - t0, 2)
    _progress(
        "4/6 download",
        f"ready in {timings_s['model_download_s']}s ({_dir_size_gb(models_dir):.2f} GiB on disk)",
    )

    ensure_port_available("127.0.0.1", config.port)
    server_log = (
        log_dir
        / run_id
        / ("strata-launch.log" if config.engine == "strata" else "llama-server.log")
    )
    server_proc: Any = None
    proxy: KeepaliveProxyServer | None = None
    snap_ready: dict[str, Any] = {}
    snap_after: dict[str, Any] = {}
    bench_result: dict[str, Any] = {}
    engine_metrics: dict[str, Any] = {}

    try:
        _progress("5/6 engine_ready", f"starting {config.engine} on 127.0.0.1:{config.port}")
        t0 = time.monotonic()
        if config.engine == "strata":
            model_dir = build_strata_model_dir(
                model_res, Path("/content/strata-model") / profile.model_id
            )
            if needs_strata_tokenizer(profile):
                ensure_strata_tokenizer(
                    hf_repo=profile.hf_repo,
                    data_dir=data_dir,
                    model_id=profile.model_id,
                    family_slug=profile.strata.family or "qwen4-35b-a3b",
                    hf_token=secrets_obj.hf_token,
                )
            write_strata_run_defaults(
                sampling=profile.sampling,
                aliases=[profile.model_id],
            )
            strata_cmd = build_strata_launch_cmd(
                binary=engine_bin,
                profile=profile,
                model_dir=model_dir,
                data_dir=data_dir,
                port=config.port,
                enable_vision=config.enable_vision,
                system_ram_gb=system_ram_gb,
            )
            strata_env = build_strata_env(api_key=secrets_obj.api_key, gpu=gpu)
            server_proc = start_strata_server(
                binary=engine_bin,
                cmd=strata_cmd,
                env=strata_env,
                port=config.port,
                log_path=server_log,
            )
            for folder, pattern in strata_log_sources():
                log_mgr.add_external_logs(folder, pattern, prefix="strata-")
            ready_timeout_s = 1800.0
        else:
            server_proc = start_llama_server(
                binary=engine_bin,
                profile=profile,
                model_res=model_res,
                api_key=secrets_obj.api_key,
                host="127.0.0.1",
                port=config.port,
                log_path=server_log,
                system_ram_gb=system_ram_gb,
                available_ram_gb=available_ram_gb,
                vram_mb=gpu.vram_mb,
                physical_cores=physical_cores,
                cuda_arch=gpu.cuda_arch,
                enable_vision=config.enable_vision,
                enable_control_vector=config.enable_control_vector,
                backend_sampling=config.enable_backend_sampling,
            )
            ready_timeout_s = 300.0

        def _ready_status() -> str:
            return _last_log_line(server_log, lambda s: redact_text(s, secrets_list))

        with _Heartbeat("5/6 engine_ready", _ready_status):
            try:
                wait_for_server_ready(
                    base_url=f"http://127.0.0.1:{config.port}",
                    api_key=secrets_obj.api_key,
                    timeout_s=ready_timeout_s,
                    process=server_proc,
                    log_path=server_log,
                    extra_secrets=secrets_list,
                    engine_name=config.engine,
                )
            except Exception:
                if config.engine == "strata":
                    setup_logs = sorted(
                        (Path.home() / ".local" / "state" / "strata" / "launch").glob(
                            "*.setup.log"
                        ),
                        key=lambda p: p.stat().st_mtime,
                        reverse=True,
                    )
                    if setup_logs:
                        tail_lines = (
                            setup_logs[0]
                            .read_text(encoding="utf-8", errors="replace")
                            .splitlines()[-60:]
                        )
                        redacted = "\n".join(redact_text(line, secrets_list) for line in tail_lines)
                        print(
                            f"[bench 5/6 engine_ready] tail of {setup_logs[0].name}:\n{redacted}",
                            file=sys.stderr,
                            flush=True,
                        )
                raise
        timings_s["server_ready_s"] = round(time.monotonic() - t0, 2)
        _progress("5/6 engine_ready", f"ready in {timings_s['server_ready_s']}s")

        target_port = config.port
        if config.with_proxy:
            proxy = KeepaliveProxyServer(
                upstream_host="127.0.0.1",
                upstream_port=config.port,
                listen_host="127.0.0.1",
                listen_port=config.proxy_port,
                api_key=secrets_obj.api_key,
                on_request_metrics=None,
                inject_include_usage=False,
            )
            proxy.start()
            target_port = proxy.port

        server_pid = getattr(server_proc, "pid", None)
        snap_ready = collect_resource_snapshot(disk_path="/content", server_pid=server_pid)

        _progress("6/6 stream", f"streaming benchmark prompt (max_tokens={config.max_tokens})")
        bench_result = _stream_completion_benchmark(
            host="127.0.0.1",
            port=target_port,
            api_key=secrets_obj.api_key,
            model_id=profile.model_id,
            prompt=config.prompt,
            max_tokens=config.max_tokens,
            min_eval_ms=MIN_EVAL_MS,
            min_throughput_tokens=MIN_THROUGHPUT_TOKENS,
        )
        snap_after = collect_resource_snapshot(disk_path="/content", server_pid=server_pid)

        if config.engine == "strata":
            engine_metrics = fetch_strata_metrics(config.port, secrets_obj.api_key) or {}
        elif server_log.exists():
            raw_log = server_log.read_text(encoding="utf-8", errors="replace")
            engine_metrics = asdict(parse_llama_server_metrics(raw_log))
    finally:
        if proxy is not None:
            proxy.stop()
        if server_proc is not None:
            stop_server(server_proc)
        log_mgr.finalize(status="stopped")

    timings_s["total_s"] = round(time.monotonic() - t_all, 2)
    _progress(
        "done",
        f"eval={bench_result.get('eval_tok_s')} tok/s | "
        f"ttft={bench_result.get('ttft_ms')} ms | total={timings_s['total_s']}s",
    )
    report = {
        "run_id": run_id,
        "profile": config.profile,
        "engine": config.engine,
        "mode": config.mode,
        "quant": profile.quant,
        "ctx_size": profile.ctx_size,
        "parallel": profile.parallel,
        "with_proxy": config.with_proxy,
        "strata_overrides": {
            "set": list(redact_strata_set_entries(config.strata_set)),
            "context": config.strata_context,
            "kv": config.strata_kv,
        },
        "env_keys": [k for k, _v in config.env_vars],
        "prompt_source": config.prompt_source,
        "prompt_chars": len(config.prompt),
        "gpu": asdict(gpu),
        "hardware": hw_profile,
        "timings_s": timings_s,
        "benchmark": bench_result,
        "resource_snapshots": {
            "startup": snap_startup,
            "after_server_ready": snap_ready,
            "after_bench": snap_after,
        },
        "engine_metrics": engine_metrics,
    }
    print(JSON_START_SENTINEL, flush=True)
    print(redact_text(json.dumps(report, indent=2), secrets_list), flush=True)
    print(JSON_END_SENTINEL, flush=True)
    return 0


def run_colab_streaming(
    cmd: list[str],
    *,
    session_name: str,
    auth: str,
    colab_bin: str,
) -> tuple[int, str]:
    """Run `colab run` streaming stderr live and framing stdout JSON cleanly.

    On Ctrl+C / SIGTERM, terminates the child process and calls `colab stop -s <session>`
    so the billable VM is released.
    """
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    stdout_lines: list[str] = []
    in_sentinel = False

    def _pump_stderr() -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            sys.stderr.write(line)
            sys.stderr.flush()

    def _pump_stdout() -> None:
        nonlocal in_sentinel
        assert proc.stdout is not None
        for line in proc.stdout:
            stripped = line.strip()
            if stripped == JSON_START_SENTINEL:
                in_sentinel = True
                stdout_lines.append(line)
                continue
            if stripped == JSON_END_SENTINEL:
                stdout_lines.append(line)
                in_sentinel = False
                continue
            if in_sentinel:
                stdout_lines.append(line)
            else:
                sys.stderr.write(line)
                sys.stderr.flush()

    t_err = threading.Thread(target=_pump_stderr, daemon=True)
    t_out = threading.Thread(target=_pump_stdout, daemon=True)
    t_err.start()
    t_out.start()

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    interrupted = False

    def _handle_sigterm(_signum: int, _frame: Any) -> None:
        nonlocal interrupted
        interrupted = True
        raise KeyboardInterrupt

    with suppress(ValueError):
        signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        rc = proc.wait()
    except KeyboardInterrupt:
        interrupted = True
        _progress("stop", f"cancelling run and stopping session {session_name}...")
        proc.terminate()
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            proc.kill()
        stop_cmd = build_colab_stop_cmd(session_name, auth=auth, colab_bin=colab_bin)
        subprocess.run(stop_cmd, check=False)
        rc = 130
    finally:
        with suppress(ValueError):
            signal.signal(signal.SIGTERM, prev_sigterm)
        t_err.join(timeout=2.0)
        t_out.join(timeout=2.0)

    if interrupted:
        return 130, ""
    return rc, "".join(stdout_lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate a colab-run-llm profile locally and run one ToS-safe "
            "benchmark on Google Colab via official google-colab-cli."
        ),
        epilog=(
            "Examples:\n"
            "  uv run scripts/bench_colab.py --profile ista-daslab/qwen4-35b-a3b-gsq-rco "
            "--gpu T4 --engine strata --dry-run\n"
            "  uv run scripts/bench_colab.py --profile ista-daslab/qwen4-35b-a3b-gsq-rco "
            "--gpu T4 --engine strata --env HF_TOKEN --strata-kv q4_0 "
            "--strata-set STRATA_SPEC_GUMBEL=1 --out-dir notes/benchmarks\n"
            "  uv run scripts/bench_colab.py --profile unsloth/medgemma-2-e4b-it "
            "--gpu T4 --engine llama.cpp --prompt-preset medical --out-dir notes/benchmarks\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--profile", help="Model profile slug (<owner>/<model>).")
    parser.add_argument("--gpu", choices=ALLOWED_GPUS, help="Target Colab GPU tier.")
    parser.add_argument("--mode", choices=("single", "parallel"), default="single")
    parser.add_argument("--engine", choices=("llama.cpp", "strata"), default="llama.cpp")
    parser.add_argument("--strata-version", default="latest")
    parser.add_argument(
        "--strata-set",
        action="append",
        default=[],
        metavar="KEY=VAL",
        help="Override or append a Strata --set KEY=VAL setting (repeatable, Strata only).",
    )
    parser.add_argument(
        "--strata-context",
        type=int,
        default=None,
        metavar="TOKENS",
        help=(
            f"Override Strata total context length across slots for A/B testing "
            f"(Strata only, >= {MIN_STRATA_CONTEXT}; in parallel mode Strata receives "
            "TOKENS // parallel per slot, matching profile schema)."
        ),
    )
    parser.add_argument(
        "--strata-kv",
        choices=ALLOWED_STRATA_KV,
        default=None,
        help="Override Strata KV cache format for A/B testing (Strata only).",
    )
    parser.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="KEY[=VAL]",
        help=(
            "Inject an env var into the remote VM (repeatable). "
            "Pass KEY alone to read from local os.environ (e.g. --env HF_TOKEN). "
            "Secret-looking keys are redacted in dry-run, logs, and JSON output."
        ),
    )
    parser.add_argument("--vision", choices=("on", "off"), default="on")
    parser.add_argument("--control-vector", choices=("on", "off"), default="on")
    parser.add_argument("--backend-sampling", choices=("on", "off"), default="on")
    parser.add_argument(
        "--with-proxy",
        action="store_true",
        help="Route benchmark request through local KeepaliveProxyServer instead of direct loopback.",
    )
    parser.add_argument(
        "--auth",
        choices=("oauth2", "adc"),
        default="oauth2",
        help="google-colab-cli auth mode (default: oauth2).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT_S,
        help="Seconds to allow without remote kernel output before aborting (default: 1800).",
    )
    parser.add_argument(
        "--prompt-preset",
        choices=tuple(PROMPT_PRESETS),
        default=None,
        help="Built-in benchmark prompt preset (default: voxel-pagoda).",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Custom benchmark prompt text (use '-' to read from stdin).",
    )
    parser.add_argument(
        "--prompt-file",
        type=Path,
        default=None,
        help="Read benchmark prompt text from a local file.",
    )
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--repo-url", default=DEFAULT_REPO_URL)
    parser.add_argument("--repo-ref", default=DEFAULT_REPO_REF)
    parser.add_argument("--llama-release-tag", default="cached_or_latest")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate locally and print the exact colab run command without renting a GPU.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Write the resulting JSON report to this path (also prints to stdout).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Write the JSON report to <out-dir>/<YYYYMMDD_HHMMSS>_<gpu>-<model>-<engine>.json.",
    )
    parser.add_argument("--remote-payload", default=None, help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.remote_payload is not None:
        return run_remote_benchmark(decode_payload(args.remote_payload))

    if not args.profile or not args.gpu:
        parser.print_usage(sys.stderr)
        print(
            "Error: --profile and --gpu are required.\n"
            "  Example: uv run scripts/bench_colab.py "
            "--profile unsloth/medgemma-2-e4b-it --gpu T4 --dry-run",
            file=sys.stderr,
        )
        return 2

    if args.out is not None and args.out_dir is not None:
        print(
            "Error: specify at most one of --out or --out-dir.\n"
            "  Example: --out-dir notes/benchmarks",
            file=sys.stderr,
        )
        return 2

    chosen = sum(x is not None for x in (args.prompt_preset, args.prompt, args.prompt_file))
    if chosen > 1:
        print(
            "Error: specify at most one of --prompt-preset, --prompt, or --prompt-file.",
            file=sys.stderr,
        )
        return 2

    if args.prompt_preset is not None:
        prompt = PROMPT_PRESETS[args.prompt_preset]
        prompt_source = f"preset:{args.prompt_preset}"
    elif args.prompt == "-":
        prompt = sys.stdin.read()
        prompt_source = "stdin"
    elif args.prompt is not None:
        prompt = args.prompt
        prompt_source = "inline"
    elif args.prompt_file is not None:
        prompt = args.prompt_file.read_text(encoding="utf-8")
        prompt_source = f"file:{args.prompt_file.name}"
    else:
        prompt = DEFAULT_PROMPT
        prompt_source = "preset:voxel-pagoda"

    if not prompt.strip():
        print("Error: benchmark prompt must not be empty.", file=sys.stderr)
        return 2

    try:
        env_vars = resolve_env_entries(args.env)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    config = BenchConfig(
        profile=args.profile,
        gpu=args.gpu,
        mode=args.mode,
        engine=args.engine,
        strata_version=args.strata_version,
        enable_vision=args.vision == "on",
        enable_control_vector=args.control_vector == "on",
        enable_backend_sampling=args.backend_sampling == "on",
        with_proxy=args.with_proxy,
        max_tokens=args.max_tokens,
        prompt=prompt,
        prompt_source=prompt_source,
        repo_url=args.repo_url,
        repo_ref=args.repo_ref,
        llama_release_tag=args.llama_release_tag,
        strata_set=tuple(args.strata_set),
        strata_context=args.strata_context,
        strata_kv=args.strata_kv,
        env_vars=env_vars,
    )

    try:
        preflight = validate_preflight(config)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    for warning in preflight.warnings:
        print(f"WARNING: {warning}", file=sys.stderr)

    colab_bin = shutil.which("colab")
    session_name = make_session_name()
    cmd = build_colab_run_cmd(
        config,
        auth=args.auth,
        session_name=session_name,
        timeout_s=args.timeout,
        colab_bin=colab_bin or "colab",
    )

    if args.dry_run:
        display_config = replace(
            config,
            env_vars=mask_env_vars(config.env_vars),
            strata_set=mask_strata_set_entries(config.strata_set),
        )
        display_cmd = build_colab_run_cmd(
            display_config,
            auth=args.auth,
            session_name=session_name,
            timeout_s=args.timeout,
            colab_bin=colab_bin or "colab",
        )
        summary = {
            "dry_run": True,
            "colab_installed": colab_bin is not None,
            "session_name": session_name,
            "supported_tiers": list(preflight.supported_tiers),
            "warnings": list(preflight.warnings),
            "command": display_cmd,
            "config": asdict(display_config),
        }
        output = json.dumps(summary, indent=2)
        out_path = (
            args.out
            if args.out is not None
            else (
                build_timestamped_out_path(args.out_dir, config)
                if args.out_dir is not None
                else None
            )
        )
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(output + "\n", encoding="utf-8")
        print(output)
        return 0

    if colab_bin is None:
        print(_format_missing_colab_error(), file=sys.stderr)
        return 1

    auth_flag = " --auth=adc" if args.auth == "adc" else ""
    _progress("start", f"session={session_name} gpu={config.gpu} engine={config.engine}")
    _progress("start", f"inspect: colab{auth_flag} status -s {session_name}")
    _progress("start", f"stop early: Ctrl+C  (or: colab{auth_flag} stop -s {session_name})")

    rc, raw_stdout = run_colab_streaming(
        cmd,
        session_name=session_name,
        auth=args.auth,
        colab_bin=colab_bin,
    )
    if rc != 0:
        return rc

    try:
        clean_json = extract_sentinel_json(raw_stdout)
    except ValueError as exc:
        print(f"Error: failed to parse benchmark JSON: {exc}", file=sys.stderr)
        return 1

    out_path = args.out
    if out_path is None and args.out_dir is not None:
        run_id_val: str | None = None
        with suppress(ValueError, TypeError):
            parsed = json.loads(clean_json)
            if isinstance(parsed, dict) and isinstance(parsed.get("run_id"), str):
                run_id_val = parsed["run_id"]
        out_path = build_timestamped_out_path(args.out_dir, config, run_id=run_id_val)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(clean_json + "\n", encoding="utf-8")
    print(clean_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
