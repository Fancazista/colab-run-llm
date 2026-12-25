---
name: formal-verify-log-sync
description: "Formally verify concurrent counter increments, event-line serialization, and atomic mirror writes in SessionLogManager (src/colab_llm/logging_mgr.py) using TLA+ / TLC. Use whenever editing _state_lock, increment_counter, _append_event, or sync in src/colab_llm/logging_mgr.py."
---

# Formal verification: Session log sync and locking

Checks every interleaving of two concurrent writer threads (`increment_counter`, `_append_event`) and one mirror-sync step (`sync` via `_atomic_write_text`) in `src/colab_llm/logging_mgr.py` using **TLA+ with TLC**.

Read every TLC result with the pstack `/statechart` skill so invariant violations appear as shortest paths in plain words and passing checks draw the state-transition chart.

## Coverage record

- **Spec:** `.agents/skills/formal-verify-log-sync/specs/LogSync.tla`
- **Config:** `.agents/skills/formal-verify-log-sync/specs/LogSync.cfg`
- **Runner:** `.agents/skills/formal-verify-log-sync/scripts/check_log_sync_spec.py`
- **Covered file:** `src/colab_llm/logging_mgr.py` (`_state_lock`, `increment_counter`, `record_timing`, `record_resource_snapshot`, `_append_event`, `build_summary`, `sync`)
- **Tool:** TLC (`tla2tools.jar`, default `~/.local/share/tlaplus/tla2tools.jar` or `$TLA2TOOLS_JAR`) on Java
- **sync_commit:** `d1346f9f60ff14a64007bd2d196d53b304a69278`

Move `sync_commit` forward **only** after confirming `LogSync.tla` still matches `src/colab_llm/logging_mgr.py` at the new commit and re-running the check.

## When to run

```bash
uv run --no-project python .agents/skills/formal-verify-log-sync/scripts/check_log_sync_spec.py --check-sync
uv run --no-project python .agents/skills/formal-verify-log-sync/scripts/check_log_sync_spec.py
uv run --no-project python .agents/skills/formal-verify-log-sync/scripts/check_log_sync_spec.py --mutate
```

## Properties and harms

| Property | Plain-sentence guarantee | Harm if broken |
| :--- | :--- | :--- |
| `NoLostCounterIncrement` | Concurrent `increment_counter()` calls never lose an increment. | `run_summary.json` undercounts restarts, keepalives, or errors. |
| `NoInterleavedEventLine` | Concurrent `_append_event()` calls never overlap on `session_events.jsonl`. | Corrupted JSONL lines break telemetry parsing. |
| `NoPartialMirrorFile` | Mirrored logs written by `sync()` are replaced atomically via `_atomic_write_text()`. | Crashes or Drive disconnects leave truncated mirrored logs. |

## Scope and limitations

- Models 2 writer threads and 1 mirror-write transition (`UseStateLock = TRUE`, `UseAtomicMirror = TRUE`).
- Does not model Google Drive FUSE rename latency, disk-full `OSError` behavior, or `requests_metrics.jsonl` (`_metrics_lock`).
