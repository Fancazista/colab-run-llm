"""Session logging, secret redaction, llama-server log parsing, and local or Drive log sync."""

from __future__ import annotations

import atexit
import contextlib
import hashlib
import json
import os
import re
import threading
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from colab_llm.secrets_mgr import redact

RunStatus = Literal["starting", "running", "stopped", "error"]

_AUTH_HEADER_RE = re.compile(r"Authorization:\s*(Bearer|Basic)\s+\S+", re.IGNORECASE)
_ENV_SECRET_RE = re.compile(r"(LLAMA_API_KEY|STRATA_API_KEY|TUNNEL_TOKEN)=\S+")
_TOKEN_PATTERN_RE = re.compile(r"(?:github_pat_[A-Za-z0-9_]+|ghp_[A-Za-z0-9]+|hf_[A-Za-z0-9]+)")
_SLUG_SAFE_RE = re.compile(r"[^a-z0-9._-]+")

_MODEL_LOADED_DOT_TS_RE = re.compile(
    r"^\s*(\d+)\.(\d{2})\.(\d{3})\.(\d{3})\b.*\bmodel loaded\b", re.MULTILINE
)
_MODEL_LOADED_HMS_RE = re.compile(
    r"^\s*(\d{1,2}):(\d{2}):(\d{2})(?:\.(\d+))?\b.*\bmodel loaded\b", re.MULTILINE
)
_LOAD_TIME_MS_RE = re.compile(r"load time\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*ms", re.IGNORECASE)
_PROMPT_EVAL_RE = re.compile(
    r"prompt eval time\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*ms\s*/\s*(\d+)\s*tokens\s*\(\s*[^,]+,\s*([0-9]+(?:\.[0-9]+)?)\s*tokens per second\)",
    re.IGNORECASE,
)
_EVAL_RE = re.compile(
    r"(?<!prompt )eval time\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*ms\s*/\s*(\d+)\s*tokens\s*\(\s*[^,]+,\s*([0-9]+(?:\.[0-9]+)?)\s*tokens per second\)",
    re.IGNORECASE,
)
_DRAFT_ACCEPTANCE_RE = re.compile(
    r"draft acceptance\s*=\s*[\d.]+\s*\(\s*(\d+)\s+accepted\s*/\s*(\d+)\s+generated\)(?:,\s*mean len\s*=\s*([\d.]+))?",
    re.IGNORECASE,
)
_LCP_CACHE_HIT_RE = re.compile(r"selected slot by LCP similarity", re.IGNORECASE)
_TASK_COMPLETED_RE = re.compile(r"stop processing:\s*n_tokens\s*=")
_TASK_CANCELLED_RE = re.compile(r"stop:\s*cancel task,\s*id_task\s*=")

_DEFAULT_COUNTERS: dict[str, int] = {
    "server_restarts": 0,
    "tunnel_restarts": 0,
    "proxy_restarts": 0,
    "upstream_errors": 0,
    "sse_keepalives": 0,
    "client_disconnects": 0,
}


@dataclass(frozen=True)
class LlamaLogMetrics:
    """Aggregated performance and task metrics extracted from llama-server logs."""

    model_load_time_s: float | None = None
    prompt_eval_tok_s_avg: float | None = None
    eval_tok_s_avg: float | None = None
    prompt_eval_tokens_total: int = 0
    eval_tokens_total: int = 0
    lcp_cache_hits: int = 0
    tasks_completed: int = 0
    tasks_cancelled: int = 0
    mtp_accepted_tokens_total: int = 0
    mtp_generated_tokens_total: int = 0
    mtp_acceptance_rate_avg: float | None = None
    mtp_mean_len_avg: float | None = None


@dataclass(frozen=True)
class RequestMetric:
    """Per-request token, cache, throughput, and latency telemetry record."""

    ts_utc: str
    endpoint: str
    model: str | None
    stream: bool
    status_code: int
    ttft_ms: float | None = None
    total_duration_ms: float | None = None
    cached_input_tokens: int | None = None
    prompt_eval_tokens: int | None = None
    input_tokens_total: int | None = None
    output_tokens: int | None = None
    cache_hit_rate_pct: float | None = None
    prompt_eval_ms: float | None = None
    eval_ms: float | None = None
    prompt_eval_tok_s: float | None = None
    eval_tok_s: float | None = None
    finish_reason: str | None = None
    client_disconnected: bool = False
    error_preview: str | None = None
    schema_version: int = 1


@dataclass(frozen=True)
class RunMetadata:
    """Static metadata describing a Colab LLM serving session."""

    run_id: str
    started_at_utc: str
    gpu_name: str
    gpu_vram_mb: int
    gpu_tier: str
    model_id: str
    model_slug: str
    quant: str
    mode: str
    use_drive: bool
    prefer_local_ssd: bool
    llama_release_tag: str
    engine: str = "llama.cpp"
    strata_version: str | None = None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sanitize_slug(value: str) -> str:
    cleaned = _SLUG_SAFE_RE.sub("-", value.strip().lower()).strip("-._")
    return cleaned or "unknown"


def build_run_id(model_slug: str, gpu_tier: str, now_utc: datetime | None = None) -> str:
    """Build a sortable, filesystem-safe run identifier."""
    ts = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    return f"{ts.strftime('%Y%m%d_%H%M%S')}_{_sanitize_slug(model_slug)}_{_sanitize_slug(gpu_tier)}"


def redact_text(text: str, secrets_list: Sequence[str | None]) -> str:
    """Redact explicit secrets, Authorization headers, environment secret assignments, and known token prefixes."""
    result = redact(text, secrets_list)
    result = _AUTH_HEADER_RE.sub(r"Authorization: \1 ***REDACTED***", result)
    result = _ENV_SECRET_RE.sub(r"\1=***REDACTED***", result)
    result = _TOKEN_PATTERN_RE.sub("***REDACTED***", result)
    return result


def parse_llama_server_metrics(log_text: str) -> LlamaLogMetrics:
    """Parse load time, throughput averages, and task counts from llama-server logs."""
    if not log_text:
        return LlamaLogMetrics()

    model_load_time_s: float | None = None
    dot_match = _MODEL_LOADED_DOT_TS_RE.search(log_text)
    if dot_match:
        minutes, seconds, millis, micros = (int(g) for g in dot_match.groups())
        model_load_time_s = round(
            minutes * 60 + seconds + millis / 1_000.0 + micros / 1_000_000.0, 3
        )
    else:
        hms_match = _MODEL_LOADED_HMS_RE.search(log_text)
        if hms_match:
            hours, minutes, seconds = (
                int(hms_match.group(1)),
                int(hms_match.group(2)),
                int(hms_match.group(3)),
            )
            frac = float(f"0.{hms_match.group(4)}") if hms_match.group(4) else 0.0
            model_load_time_s = round(hours * 3600 + minutes * 60 + seconds + frac, 3)
        else:
            ms_match = _LOAD_TIME_MS_RE.search(log_text)
            if ms_match:
                model_load_time_s = round(float(ms_match.group(1)) / 1_000.0, 3)

    prompt_tokens_total = 0
    weighted_prompt_tokens = 0
    prompt_ms_total = 0.0
    for match in _PROMPT_EVAL_RE.finditer(log_text):
        ms = float(match.group(1))
        tokens = int(match.group(2))
        if tokens > 0:
            prompt_tokens_total += tokens
        if ms >= MIN_PROMPT_MS and tokens >= MIN_THROUGHPUT_TOKENS:
            prompt_ms_total += ms
            weighted_prompt_tokens += tokens

    eval_tokens_total = 0
    weighted_eval_tokens = 0
    eval_ms_total = 0.0
    for match in _EVAL_RE.finditer(log_text):
        ms = float(match.group(1))
        tokens = int(match.group(2))
        if tokens > 0:
            eval_tokens_total += tokens
        if ms >= MIN_EVAL_MS and tokens >= MIN_THROUGHPUT_TOKENS:
            eval_ms_total += ms
            weighted_eval_tokens += tokens

    prompt_avg = (
        round(weighted_prompt_tokens / (prompt_ms_total / 1_000.0), 3)
        if prompt_ms_total > 0
        else None
    )
    eval_avg = (
        round(weighted_eval_tokens / (eval_ms_total / 1_000.0), 3) if eval_ms_total > 0 else None
    )

    mtp_accepted_total = 0
    mtp_generated_total = 0
    mtp_mean_lens: list[float] = []
    for match in _DRAFT_ACCEPTANCE_RE.finditer(log_text):
        mtp_accepted_total += int(match.group(1))
        mtp_generated_total += int(match.group(2))
        if match.group(3) is not None:
            mtp_mean_lens.append(float(match.group(3)))

    mtp_acceptance_rate_avg = (
        round(mtp_accepted_total / mtp_generated_total, 5) if mtp_generated_total > 0 else None
    )
    mtp_mean_len_avg = round(sum(mtp_mean_lens) / len(mtp_mean_lens), 3) if mtp_mean_lens else None

    return LlamaLogMetrics(
        model_load_time_s=model_load_time_s,
        prompt_eval_tok_s_avg=prompt_avg,
        eval_tok_s_avg=eval_avg,
        prompt_eval_tokens_total=prompt_tokens_total,
        eval_tokens_total=eval_tokens_total,
        lcp_cache_hits=len(_LCP_CACHE_HIT_RE.findall(log_text)),
        tasks_completed=len(_TASK_COMPLETED_RE.findall(log_text)),
        tasks_cancelled=len(_TASK_CANCELLED_RE.findall(log_text)),
        mtp_accepted_tokens_total=mtp_accepted_total,
        mtp_generated_tokens_total=mtp_generated_total,
        mtp_acceptance_rate_avg=mtp_acceptance_rate_avg,
        mtp_mean_len_avg=mtp_mean_len_avg,
    )


def _metric_to_dict(metric: RequestMetric | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(metric, RequestMetric):
        return asdict(metric)
    return dict(metric)


MIN_EVAL_MS = 50.0
MIN_PROMPT_MS = 50.0
MIN_THROUGHPUT_TOKENS = 2


def aggregate_request_metrics(
    metrics: Sequence[RequestMetric | Mapping[str, Any]],
    *,
    min_eval_ms: float = MIN_EVAL_MS,
    min_prompt_ms: float = MIN_PROMPT_MS,
) -> dict[str, Any]:
    """Aggregate per-request telemetry into token-weighted session statistics."""
    requests_total = len(metrics)
    requests_completed = 0
    requests_aborted = 0
    requests_failed = 0
    error_status_counts: dict[str, int] = {}

    input_tokens_total = 0
    cached_input_tokens_total = 0
    prompt_eval_tokens_total = 0
    output_tokens_total = 0

    weighted_prompt_tokens = 0
    weighted_prompt_ms = 0.0
    weighted_eval_tokens = 0
    weighted_eval_ms = 0.0

    prompt_tok_s_vals: list[float] = []
    eval_tok_s_vals: list[float] = []
    ttft_vals: list[float] = []

    for item in metrics:
        rec = _metric_to_dict(item)
        status_code = int(rec.get("status_code") or 0)
        client_disconnected = bool(rec.get("client_disconnected", False))
        finish_reason = rec.get("finish_reason")
        is_aborted = client_disconnected or finish_reason == "client_disconnect"
        is_failed = (not is_aborted) and (
            status_code >= 400 or status_code == 0 or finish_reason in ("upstream_error", "error")
        )
        if is_aborted:
            requests_aborted += 1
        elif is_failed:
            requests_failed += 1
            if status_code >= 400 or status_code == 0:
                key = str(status_code)
                error_status_counts[key] = error_status_counts.get(key, 0) + 1
        else:
            requests_completed += 1

        in_tok = rec.get("input_tokens_total")
        if isinstance(in_tok, int) and in_tok > 0:
            input_tokens_total += in_tok

        cached_tok = rec.get("cached_input_tokens")
        if isinstance(cached_tok, int) and cached_tok > 0:
            cached_input_tokens_total += cached_tok

        p_tok = rec.get("prompt_eval_tokens")
        if isinstance(p_tok, int) and p_tok > 0:
            prompt_eval_tokens_total += p_tok

        out_tok = rec.get("output_tokens")
        if isinstance(out_tok, int) and out_tok > 0:
            output_tokens_total += out_tok

        p_ms = rec.get("prompt_eval_ms")
        prompt_timing_valid = (
            isinstance(p_tok, int)
            and p_tok >= MIN_THROUGHPUT_TOKENS
            and isinstance(p_ms, (int, float))
            and p_ms >= min_prompt_ms
        )
        if prompt_timing_valid:
            weighted_prompt_tokens += p_tok
            weighted_prompt_ms += float(p_ms)

        e_ms = rec.get("eval_ms")
        eval_timing_valid = (
            isinstance(out_tok, int)
            and out_tok >= MIN_THROUGHPUT_TOKENS
            and isinstance(e_ms, (int, float))
            and e_ms >= min_eval_ms
        )
        if eval_timing_valid:
            weighted_eval_tokens += out_tok
            weighted_eval_ms += float(e_ms)

        p_tok_s = rec.get("prompt_eval_tok_s")
        if prompt_timing_valid and isinstance(p_tok_s, (int, float)) and p_tok_s > 0:
            prompt_tok_s_vals.append(float(p_tok_s))

        e_tok_s = rec.get("eval_tok_s")
        if eval_timing_valid and isinstance(e_tok_s, (int, float)) and e_tok_s > 0:
            eval_tok_s_vals.append(float(e_tok_s))

        ttft = rec.get("ttft_ms")
        if isinstance(ttft, (int, float)) and ttft >= 0:
            ttft_vals.append(float(ttft))

    cache_hit_rate_pct = (
        round((cached_input_tokens_total / input_tokens_total) * 100.0, 2)
        if input_tokens_total > 0
        else None
    )
    prompt_weighted = (
        round(weighted_prompt_tokens / (weighted_prompt_ms / 1_000.0), 3)
        if weighted_prompt_ms > 0
        else None
    )
    eval_weighted = (
        round(weighted_eval_tokens / (weighted_eval_ms / 1_000.0), 3)
        if weighted_eval_ms > 0
        else None
    )

    return {
        "requests_total": requests_total,
        "requests_completed": requests_completed,
        "requests_aborted": requests_aborted,
        "requests_failed": requests_failed,
        "error_status_counts": dict(sorted(error_status_counts.items())),
        "input_tokens_total": input_tokens_total,
        "cached_input_tokens_total": cached_input_tokens_total,
        "prompt_eval_tokens_total": prompt_eval_tokens_total,
        "output_tokens_total": output_tokens_total,
        "cache_hit_rate_pct": cache_hit_rate_pct,
        "prompt_eval_tok_s": {
            "weighted_avg": prompt_weighted,
            "min": round(min(prompt_tok_s_vals), 3) if prompt_tok_s_vals else None,
            "max": round(max(prompt_tok_s_vals), 3) if prompt_tok_s_vals else None,
        },
        "eval_tok_s": {
            "weighted_avg": eval_weighted,
            "min": round(min(eval_tok_s_vals), 3) if eval_tok_s_vals else None,
            "max": round(max(eval_tok_s_vals), 3) if eval_tok_s_vals else None,
        },
        "ttft_ms": {
            "avg": round(sum(ttft_vals) / len(ttft_vals), 3) if ttft_vals else None,
            "min": round(min(ttft_vals), 3) if ttft_vals else None,
            "max": round(max(ttft_vals), 3) if ttft_vals else None,
        },
    }


def _atomic_write_text(dest: Path, content: str) -> None:
    tmp_path = dest.with_name(f"{dest.name}.tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, dest)


_EXTERNAL_LOG_MAX_BYTES = 20 * 1024 * 1024
_ENGINE_METRICS_SUMMARY_KEYS = (
    "engine",
    "totals",
    "conversation_cache",
    "hardware",
    "quality",
    "rates",
    "version",
    "schema_version",
)
_ENGINE_METRICS_INDEX_KEYS = ("totals", "conversation_cache")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _compact_engine_metrics_for_index(engine_metrics: Any) -> dict[str, Any] | None:
    if not isinstance(engine_metrics, Mapping):
        return None
    compact: dict[str, Any] = {}
    for key in _ENGINE_METRICS_INDEX_KEYS:
        val = engine_metrics.get(key)
        if isinstance(val, Mapping):
            compact[key] = dict(val)
    return compact or None


class SessionLogManager:
    """Manage live SSD logs, secret redaction, run summaries, and persistent log sync for one session."""

    def __init__(
        self,
        metadata: RunMetadata,
        live_root: Path = Path("/content/logs"),
        storage_logs_dir: Path | None = None,
        secrets_to_redact: Sequence[str | None] = (),
        register_atexit: bool = True,
    ) -> None:
        self._metadata = metadata
        self._strata_version: str | None = metadata.strata_version
        self._live_dir = Path(live_root) / metadata.run_id
        self._storage_logs_dir: Path | None = (
            Path(storage_logs_dir) if storage_logs_dir is not None else None
        )
        self._mirror_dir: Path | None = (
            self._storage_logs_dir / "runs" / metadata.run_id
            if self._storage_logs_dir is not None
            else None
        )
        self._secrets: tuple[str | None, ...] = tuple(secrets_to_redact)
        self._status: RunStatus = "starting"
        self._ended_at_utc: str | None = None
        self._llama_cmd: list[str] = []
        self._timings_s: dict[str, float] = {}
        self._counters: dict[str, int] = dict(_DEFAULT_COUNTERS)
        self._request_metrics: list[dict[str, Any]] = []
        self._hardware_profile: dict[str, Any] | None = None
        self._resource_snapshots: dict[str, dict[str, Any]] = {}
        self._metrics_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._finalized = False
        self._external_logs: list[tuple[Path, str, str]] = []
        self._engine_metrics_source: Callable[[], Mapping[str, Any] | None] | None = None
        self._engine_metrics: dict[str, Any] | None = None
        self._external_src_state: dict[Path, tuple[int, int]] = {}
        self._redacted_live_state: dict[str, tuple[int, int, str]] = {}
        self._mirrored_digests: dict[str, str] = {}
        self._mirrored_raw_digests: dict[str, str] = {}

        self._live_dir.mkdir(parents=True, exist_ok=True)
        if register_atexit:
            atexit.register(self.finalize, "stopped")

    @property
    def run_id(self) -> str:
        return self._metadata.run_id

    @property
    def live_dir(self) -> Path:
        return self._live_dir

    @property
    def mirror_dir(self) -> Path | None:
        return self._mirror_dir

    @property
    def server_log_path(self) -> Path:
        return self._live_dir / f"{self._server_log_stem}.log"

    @property
    def _server_log_stem(self) -> str:
        return "strata-launch" if self._metadata.engine == "strata" else "llama-server"

    @property
    def cloudflared_log_path(self) -> Path:
        return self._live_dir / "cloudflared.log"

    @property
    def proxy_log_path(self) -> Path:
        return self._live_dir / "proxy.log"

    @property
    def events_log_path(self) -> Path:
        return self._live_dir / "session_events.jsonl"

    @property
    def requests_metrics_path(self) -> Path:
        return self._live_dir / "requests_metrics.jsonl"

    @property
    def summary_path(self) -> Path:
        return self._live_dir / "run_summary.json"

    @property
    def index_path(self) -> Path | None:
        return (
            self._storage_logs_dir / "runs_index.jsonl"
            if self._storage_logs_dir is not None
            else None
        )

    def next_server_log_path(self) -> Path:
        """Rotate an existing server log to <stem>.restart-N.log and return the new log path."""
        target = self.server_log_path
        stem = self._server_log_stem
        if target.exists():
            idx = 1
            while (self._live_dir / f"{stem}.restart-{idx}.log").exists():
                idx += 1
            os.replace(target, self._live_dir / f"{stem}.restart-{idx}.log")
        return target

    def add_external_logs(self, directory: Path, pattern: str, prefix: str = "") -> None:
        """Copy files matching directory/pattern into the run logs as prefix + name on every sync."""
        source = (Path(directory), pattern, prefix)
        if source not in self._external_logs:
            self._external_logs.append(source)

    def set_engine_metrics_source(self, source: Callable[[], Mapping[str, Any] | None]) -> None:
        """Read engine metrics on every sync. A None return keeps the previous reading."""
        self._engine_metrics_source = source

    def _refresh_engine_data(self) -> None:
        try:
            self._copy_engine_data()
        except OSError as exc:
            with contextlib.suppress(OSError):
                self.record_event("engine_logs_error", details={"error": str(exc)})

    def _write_redacted_live(self, name: str, content: str) -> str:
        dest = self._live_dir / name
        digest = _sha256_bytes(content.encode("utf-8"))
        prev = self._redacted_live_state.get(name)
        if prev is not None and prev[2] == digest and dest.exists():
            try:
                st = dest.stat()
            except OSError:
                st = None
            if st is not None and (st.st_size, st.st_mtime_ns) == prev[:2]:
                return digest
        _atomic_write_text(dest, content)
        try:
            st = dest.stat()
            self._redacted_live_state[name] = (st.st_size, st.st_mtime_ns, digest)
        except OSError:
            self._redacted_live_state.pop(name, None)
        return digest

    def _copy_engine_data(self) -> None:
        for directory, pattern, prefix in self._external_logs:
            if not directory.is_dir():
                continue
            for src in sorted(directory.glob(pattern)):
                dest_name = f"{prefix}{src.name}"
                try:
                    st = src.stat()
                    src_sig = (st.st_size, st.st_mtime_ns)
                    if (
                        self._external_src_state.get(src) == src_sig
                        and (self._live_dir / dest_name).exists()
                    ):
                        continue
                    raw = src.read_bytes()[-_EXTERNAL_LOG_MAX_BYTES:]
                    text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n")
                    text = redact_text(text, self._secrets)
                    self._write_redacted_live(dest_name, text)
                    self._external_src_state[src] = src_sig
                except OSError:
                    continue
        if self._engine_metrics_source is None:
            return
        try:
            reading = self._engine_metrics_source()
        except Exception:
            reading = None
        if reading:
            new_metrics = dict(reading)
            if (
                new_metrics != self._engine_metrics
                or not (self._live_dir / "engine_metrics.json").exists()
            ):
                self._engine_metrics = new_metrics
                self._write_redacted_live(
                    "engine_metrics.json",
                    redact_text(json.dumps(self._engine_metrics, indent=2) + "\n", self._secrets),
                )

    def set_llama_cmd(self, cmd: Sequence[str]) -> None:
        """Store the redacted llama-server CLI command."""
        self._llama_cmd = [redact_text(str(arg), self._secrets) for arg in cmd]

    def record_timing(
        self,
        phase: str,
        duration_s: float,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        """Record a phase duration and append a timing event to session_events.jsonl."""
        rounded = round(float(duration_s), 3)
        with self._state_lock:
            self._timings_s[phase] = rounded
        self._append_event(
            {
                "ts_utc": _utc_now_iso(),
                "event": "timing",
                "phase": phase,
                "duration_s": rounded,
                "details": dict(details) if details else {},
            }
        )

    def record_event(
        self,
        event: str,
        phase: str = "runtime",
        details: Mapping[str, Any] | None = None,
    ) -> None:
        """Append a structured event line to session_events.jsonl."""
        event_details = dict(details) if details else {}
        if (
            event == "engine_ready"
            and event_details.get("engine") == "strata"
            and isinstance(event_details.get("version"), str)
            and event_details["version"]
        ):
            with self._state_lock:
                self._strata_version = event_details["version"]
        self._append_event(
            {
                "ts_utc": _utc_now_iso(),
                "event": event,
                "phase": phase,
                "details": event_details,
            }
        )

    def increment_counter(self, name: str, delta: int = 1) -> None:
        """Increment a named runtime counter."""
        with self._state_lock:
            self._counters[name] = self._counters.get(name, 0) + delta

    def record_request_metrics(self, metric: RequestMetric | Mapping[str, Any]) -> None:
        """Append a redacted per-request telemetry record to requests_metrics.jsonl under a lock."""
        rec = _metric_to_dict(metric)
        line = redact_text(json.dumps(rec, separators=(",", ":")) + "\n", self._secrets)
        with self._metrics_lock:
            self._request_metrics.append(rec)
            with self.requests_metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(line)

    def set_hardware_profile(self, profile: Mapping[str, Any]) -> None:
        """Store static hardware profile for run_summary.json."""
        self._hardware_profile = dict(profile)

    def record_resource_snapshot(self, phase: str, snapshot: Mapping[str, Any]) -> None:
        """Record a named resource utilization snapshot for run_summary.json."""
        with self._state_lock:
            self._resource_snapshots[phase] = dict(snapshot)

    def build_summary(self, status: RunStatus | None = None) -> dict[str, Any]:
        """Build the structured run_summary.json dictionary."""
        if status is not None:
            self._status = status
        metrics = self._collect_llama_metrics()
        with self._metrics_lock:
            req_snapshot = list(self._request_metrics)
        with self._state_lock:
            timings_snapshot = dict(self._timings_s)
            counters_snapshot = dict(self._counters)
            resource_snapshot = dict(self._resource_snapshots)
            strata_version = self._strata_version
        request_summary = aggregate_request_metrics(req_snapshot)
        return {
            "schema_version": 1,
            "run_id": self._metadata.run_id,
            "started_at_utc": self._metadata.started_at_utc,
            "ended_at_utc": self._ended_at_utc,
            "status": self._status,
            "gpu": {
                "name": self._metadata.gpu_name,
                "vram_mb": self._metadata.gpu_vram_mb,
                "tier": self._metadata.gpu_tier,
            },
            "model_id": self._metadata.model_id,
            "model_slug": self._metadata.model_slug,
            "quant": self._metadata.quant,
            "mode": self._metadata.mode,
            "engine": self._metadata.engine,
            "strata_version": strata_version,
            "use_drive": self._metadata.use_drive,
            "prefer_local_ssd": self._metadata.prefer_local_ssd,
            "llama_release_tag": self._metadata.llama_release_tag,
            "llama_cmd": list(self._llama_cmd),
            "timings_s": timings_snapshot,
            "counters": counters_snapshot,
            "llama_metrics": {
                "model_load_time_s": metrics.model_load_time_s,
                "prompt_eval_tok_s_avg": metrics.prompt_eval_tok_s_avg,
                "eval_tok_s_avg": metrics.eval_tok_s_avg,
                "prompt_eval_tokens_total": metrics.prompt_eval_tokens_total,
                "eval_tokens_total": metrics.eval_tokens_total,
                "lcp_cache_hits": metrics.lcp_cache_hits,
                "tasks_completed": metrics.tasks_completed,
                "tasks_cancelled": metrics.tasks_cancelled,
                "mtp_accepted_tokens_total": metrics.mtp_accepted_tokens_total,
                "mtp_generated_tokens_total": metrics.mtp_generated_tokens_total,
                "mtp_acceptance_rate_avg": metrics.mtp_acceptance_rate_avg,
                "mtp_mean_len_avg": metrics.mtp_mean_len_avg,
            },
            "hardware": self._hardware_profile,
            "resource_snapshots": resource_snapshot,
            "request_metrics": request_summary,
            "engine_metrics": (
                {
                    k: self._engine_metrics[k]
                    for k in _ENGINE_METRICS_SUMMARY_KEYS
                    if k in self._engine_metrics
                }
                if self._engine_metrics is not None
                else None
            ),
        }

    def sync(
        self,
        phase: Literal["startup", "periodic", "final"] = "periodic",
        status: RunStatus | None = None,
    ) -> bool:
        """Write run_summary.json, copy redacted logs to mirror_dir, and update runs_index.jsonl."""
        self._refresh_engine_data()
        summary = self.build_summary(status=status)
        summary_json = redact_text(
            json.dumps(summary, indent=2, sort_keys=False) + "\n", self._secrets
        )
        self._write_redacted_live(self.summary_path.name, summary_json)

        if self._mirror_dir is None or self._storage_logs_dir is None:
            return True

        try:
            self._mirror_dir.mkdir(parents=True, exist_ok=True)
            for src in sorted(self._live_dir.iterdir()):
                if not src.is_file() or src.name.endswith(".tmp"):
                    continue
                name = src.name
                dest = self._mirror_dir / name
                st = src.stat()
                recorded = self._redacted_live_state.get(name)
                if recorded is not None and (st.st_size, st.st_mtime_ns) == recorded[:2]:
                    redacted_digest = recorded[2]
                    if self._mirrored_digests.get(name) == redacted_digest and dest.exists():
                        continue
                    redacted = src.read_text(encoding="utf-8", errors="replace")
                    _atomic_write_text(dest, redacted)
                    self._mirrored_digests[name] = redacted_digest
                    self._mirrored_raw_digests.pop(name, None)
                    continue

                raw = src.read_text(encoding="utf-8", errors="replace")
                raw_digest = _sha256_bytes(raw.encode("utf-8"))
                if self._mirrored_raw_digests.get(name) == raw_digest and dest.exists():
                    continue
                redacted = redact_text(raw, self._secrets)
                redacted_digest = _sha256_bytes(redacted.encode("utf-8"))
                if self._mirrored_digests.get(name) != redacted_digest or not dest.exists():
                    _atomic_write_text(dest, redacted)
                    self._mirrored_digests[name] = redacted_digest
                self._mirrored_raw_digests[name] = raw_digest
                self._redacted_live_state.pop(name, None)

            if phase in ("startup", "final") and self.index_path is not None:
                index_row = self._build_index_row(phase=phase, summary=summary)
                line = redact_text(
                    json.dumps(index_row, separators=(",", ":")) + "\n", self._secrets
                )
                self._storage_logs_dir.mkdir(parents=True, exist_ok=True)
                with self.index_path.open("a", encoding="utf-8") as fh:
                    fh.write(line)
            return True
        except OSError as exc:
            self.record_event("sync_error", phase=phase, details={"error": str(exc)})
            return False

    def export_redacted_zip(
        self,
        dest_zip_path: Path | None = None,
        status: RunStatus | None = None,
    ) -> Path:
        """Update run_summary.json in live_dir and write a redacted .zip archive of all live files."""
        self._refresh_engine_data()
        summary = self.build_summary(status=status)
        summary_json = redact_text(
            json.dumps(summary, indent=2, sort_keys=False) + "\n", self._secrets
        )
        self._write_redacted_live(self.summary_path.name, summary_json)

        zip_path = (
            Path(dest_zip_path)
            if dest_zip_path is not None
            else self._live_dir.parent / f"{self.run_id}_logs.zip"
        )
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for src in sorted(self._live_dir.iterdir()):
                if not src.is_file() or src.name.endswith(".tmp"):
                    continue
                st = src.stat()
                recorded = self._redacted_live_state.get(src.name)
                if recorded is not None and (st.st_size, st.st_mtime_ns) == recorded[:2]:
                    content = src.read_text(encoding="utf-8", errors="replace")
                else:
                    raw = src.read_text(encoding="utf-8", errors="replace")
                    content = redact_text(raw, self._secrets)
                zf.writestr(src.name, content.encode("utf-8"))
        return zip_path

    def finalize(self, status: RunStatus = "stopped") -> bool:
        """Mark the run ended and run the final redacted sync once."""
        if self._finalized:
            return True
        self._finalized = True
        self._ended_at_utc = _utc_now_iso()
        return self.sync(phase="final", status=status)

    def _append_event(self, payload: Mapping[str, Any]) -> None:
        line = redact_text(json.dumps(payload, separators=(",", ":")) + "\n", self._secrets)
        with self._state_lock, self.events_log_path.open("a", encoding="utf-8") as fh:
            fh.write(line)

    def _collect_llama_metrics(self) -> LlamaLogMetrics:
        if self._metadata.engine == "strata" or not self.server_log_path.exists():
            return LlamaLogMetrics()
        log_text = self.server_log_path.read_text(encoding="utf-8", errors="replace")
        return parse_llama_server_metrics(log_text)

    def _build_index_row(self, phase: str, summary: Mapping[str, Any]) -> dict[str, Any]:
        timings = summary["timings_s"]
        counters = summary["counters"]
        metrics = summary["llama_metrics"]
        req = summary["request_metrics"]
        return {
            "schema_version": summary["schema_version"],
            "phase": phase,
            "run_id": summary["run_id"],
            "started_at_utc": summary["started_at_utc"],
            "ended_at_utc": summary["ended_at_utc"],
            "status": summary["status"],
            "gpu_tier": summary["gpu"]["tier"],
            "model_id": summary["model_id"],
            "quant": summary["quant"],
            "mode": summary["mode"],
            "engine": summary["engine"],
            "strata_version": summary["strata_version"],
            "use_drive": summary["use_drive"],
            "server_ready_s": timings.get("server_ready"),
            "tunnel_restarts": counters.get("tunnel_restarts", 0),
            "upstream_errors": counters.get("upstream_errors", 0),
            "eval_tok_s_avg": metrics.get("eval_tok_s_avg"),
            "tasks_completed": metrics.get("tasks_completed", 0),
            "requests_total": req.get("requests_total", 0),
            "requests_completed": req.get("requests_completed", 0),
            "requests_aborted": req.get("requests_aborted", 0),
            "requests_failed": req.get("requests_failed", 0),
            "input_tokens_total": req.get("input_tokens_total", 0),
            "cached_input_tokens_total": req.get("cached_input_tokens_total", 0),
            "prompt_eval_tokens_total": req.get("prompt_eval_tokens_total", 0),
            "output_tokens_total": req.get("output_tokens_total", 0),
            "cache_hit_rate_pct": req.get("cache_hit_rate_pct"),
            "prompt_eval_tok_s_weighted": req.get("prompt_eval_tok_s", {}).get("weighted_avg"),
            "eval_tok_s_weighted": req.get("eval_tok_s", {}).get("weighted_avg"),
            "ttft_ms_avg": req.get("ttft_ms", {}).get("avg"),
            "engine_metrics": _compact_engine_metrics_for_index(summary.get("engine_metrics")),
        }
