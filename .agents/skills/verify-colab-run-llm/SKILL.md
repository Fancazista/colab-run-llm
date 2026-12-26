---
name: verify-colab-run-llm
description: "Verify colab-run-llm locally: YAML profile validation and README/notebook sync, client config updaters (pi, Hermes, dsh, Claude Code), KeepaliveProxyServer HTTP/SSE and web chat UI behavior, notebook integrity, and hf-gguf-colab-audit CLIs. Use when proving changes to colab-run-llm before shipping."
---

# Verify colab-run-llm

This skill drives `colab-run-llm` locally using `uv`, `python`, and the repo's real CLIs and HTTP proxy.

> **Stand-in boundary:** Real Google Colab execution (`llama-server`, `strata`, `cloudflared` Quick/Named Tunnel, GPU `nvidia-smi`, Google Drive OAuth, and Hugging Face weight downloads) is **not** available locally. This skill verifies the Python package, profile schema/sync, client config updaters, notebook JSON/AST/outputs, skill CLIs, and `KeepaliveProxyServer` against a disposable local stub upstream.

## Launch

`colab-run-llm` has two local surfaces:

1. **CLIs and library:** no long-lived server to keep alive. Invoke each tool through `uv run --no-project` from the repo root.
2. **HTTP/SSE proxy (`KeepaliveProxyServer`):** driven in isolation via the shipped helper [verify_proxy.py](./scripts/verify_proxy.py), which binds both a disposable stub upstream and `KeepaliveProxyServer` to ephemeral `127.0.0.1` ports (`0`), runs checks, writes evidence, and shuts both servers down before exiting.

Pre-flight check (fast, read-only):

```bash
uv --version && python --version
```

Baseline test suite (matches `.github/workflows/test.yml`):

```bash
uv run --no-project --with pytest --with pyyaml --with jsonschema pytest -v
```

## Doctor

Read-only check confirming the checkout is healthy and ready to drive:

```bash
uv run --no-project --with pyyaml --with jsonschema scripts/sync_profiles.py --check
uv run --no-project --with ruff ruff check .
uv run --no-project --with ruff ruff format --check .
```

Pass criteria: all three commands exit `0`. If `sync_profiles.py --check` fails, stop and note the out-of-sync files (`docs/models.md`, `README.md`, or `notebooks/colab_serve.ipynb`).

For the proxy surface, `verify_proxy.py` performs its own doctor check before driving requests: verifies the stub upstream responds `200` on `/health`, confirms `KeepaliveProxyServer.is_alive()` is `True`, and records both ephemeral ports and the generated disposable API key (redacted as `REDACTED` in saved JSON).

## Drive

Run the feature recipes in [features/README.md](./features/README.md). Each feature file gives literal commands and observable pass criteria:

- [features/profile-sync.md](./features/profile-sync.md) — `scripts/sync_profiles.py --check` and profile schema/guardrail tests.
- [features/client-config.md](./features/client-config.md) — `scripts/update_clients.py` against a disposable `$HOME` / `--dsh-home`.
- [features/keepalive-proxy.md](./features/keepalive-proxy.md): `KeepaliveProxyServer` auth (`401`/`200`), SSE `: keepalive` emission, `MAX_INPUT_TOKENS` `413` guard, SSE upstream error events, `/v1/colab-config` runtime config discovery, optional `web_ui.py` chat page, and redacted event logging via `scripts/verify_proxy.py`.
- [features/notebook-integrity.md](./features/notebook-integrity.md) — `notebooks/colab_serve.ipynb` JSON parse, code-cell AST parse, empty outputs, and signature alignment.
- [features/skill-audit-clis.md](./features/skill-audit-clis.md) — `hf-gguf-colab-audit` CLI `--help` smoke checks and unit tests.
- [features/bench-colab.md](./features/bench-colab.md) — `scripts/bench_colab.py` local pre-flight, `--dry-run`, named session, sentinel JSON, interrupt stop, and mocked SSE stats.

## Evidence

Save verification evidence outside the repo working tree or in a disposable run directory that survives cleanup:

```bash
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
EVIDENCE_DIR="${TEMP:-/tmp}/colab-run-llm-verify-${RUN_ID}"
mkdir -p "$EVIDENCE_DIR"
```

Proof standards:

- Capture the command, stdout/stderr, and exit code for CLI checks.
- For `scripts/update_clients.py`, always inspect the actual written files in a disposable `HOME` directory (never mutate the user's real `~/.pi`, `~/.hermes`, or `~/.dsh`).
- For `KeepaliveProxyServer`, verify real HTTP responses (`401`, `200`, `413`), actual SSE `: keepalive\n\n` bytes on the wire, and redacted proxy event logs (`api_key` must not appear verbatim in logs).
- Record any unverified Colab-only steps explicitly in your report (GPU inference, `cloudflared`, Drive OAuth, Hugging Face downloads).

## Cleanup

- `scripts/verify_proxy.py` tears down both `KeepaliveProxyServer` and the stub upstream in a `finally:` block using `.stop()` / `.shutdown()` + `.server_close()`. Never kill processes by name.
- Remove disposable `HOME` / fixture directories created during client-config checks, **without** deleting `$EVIDENCE_DIR`.
- Verify `git status` is clean after the run (no untracked evidence files left in the repo).

## Helpers

### `scripts/verify_proxy.py`

Starts an isolated stub upstream + `KeepaliveProxyServer` on ephemeral `127.0.0.1` ports, runs a doctor check, exercises:

1. Streaming `POST /v1/chat/completions` (`"stream": true`) without Bearer token → expects HTTP `401` (enforced by proxy).
2. Transparent `GET /v1/models` with Bearer token → expects HTTP `200` and stub model JSON.
3. Streaming `POST /v1/chat/completions` with delayed upstream → expects HTTP `200`, `text/event-stream`, at least one `: keepalive` comment, and final `[DONE]` chunk.
4. Oversized `POST /v1/chat/completions` with `--max-input-tokens` → expects HTTP `413`.
5. Event log redaction → confirms the disposable Bearer token never appears verbatim in `proxy-events.jsonl`.
6. Optional web chat UI (`GET /`, `GET /chat`) expects HTTP `200`, `text/html`, `no-store`, `no-referrer`, `nosniff`, CSP with `connect-src 'self'`, and no embedded API key.
7. Upstream connection refused during SSE stream expects an SSE `data: {"error": {"message": ..., "type": "upstream_error"}}` event instead of an empty `200 OK` body.
8. Streaming `POST /v1/messages` (Anthropic) enforces `401` unauth, returns `200 text/event-stream` with `: keepalive` comments and `message_stop`, and asserts `stream_options` is absent from the forwarded body.
9. Streaming `POST /v1/responses` (OpenAI Responses) enforces `401` unauth, returns `200 text/event-stream` with `: keepalive` comments and `response.completed`, and asserts `stream_options` is absent from the forwarded body.
10. `GET`/`HEAD /v1/colab-config` enforces fail-closed Bearer auth (`401` unauth and `401` with wrong/session key when `config_api_key` is set), returns `200` with `no-store`/`no-referrer`/`nosniff` headers, leaks no secrets, returns empty body on `HEAD`, and reflects live `set_runtime_config()` updates.

Invocation:

```bash
uv run --no-project --with pyyaml --with jsonschema python .agents/skills/verify-colab-run-llm/scripts/verify_proxy.py --evidence-dir "$EVIDENCE_DIR/keepalive-proxy"
```

Outputs saved to `--evidence-dir`:

- `report.json` — doctor status, ephemeral ports, per-check HTTP status codes, SSE keepalive count, pass/fail flag.
- `proxy-events.jsonl` — redacted proxy event log written by `KeepaliveProxyServer`.
