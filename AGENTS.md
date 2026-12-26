# AGENTS.md

Repo map and operating guide for `colab-run-llm`. Read this before making changes.

## What this repo is

`colab-run-llm` turns a Google Colab GPU into a private, OpenAI-compatible HTTPS endpoint for 26B to 35B GGUF models, served by `llama-server` (`llama.cpp`) or headless `strata` behind a local HTTP/SSE keepalive proxy and a Cloudflare Quick Tunnel or opt-in Named Tunnel.

## Feature map

Every change maps to one or more features below. Read the matching verification recipe under [.agents/skills/verify-colab-run-llm/features/README.md](.agents/skills/verify-colab-run-llm/features/README.md) before and after editing:

| Feature | Owners | Verification recipe |
| :--- | :--- | :--- |
| Profile schema and sync | `profiles/<owner>/<model>.yaml`, `profiles/schema.json`, `src/colab_llm/profiles.py`, `scripts/sync_profiles.py` | `.agents/skills/verify-colab-run-llm/features/profile-sync.md` |
| Client config updater (`pi`, Hermes, DSH, Claude Code) | `src/colab_llm/client_config.py`, `src/colab_llm/client_config_cli.py`, `scripts/update_clients.py`, `scripts/connect.sh`, `scripts/connect.ps1` | `.agents/skills/verify-colab-run-llm/features/client-config.md` |
| Keepalive HTTP/SSE proxy | `src/colab_llm/proxy.py`, `src/colab_llm/web_ui.py` | `.agents/skills/verify-colab-run-llm/features/keepalive-proxy.md`, `.agents/skills/formal-verify-sse-proxy/SKILL.md` |
| Notebook orchestration | `notebooks/colab_serve.ipynb`, `src/colab_llm/notebook_ui.py`, `src/colab_llm/meta.py` | `.agents/skills/verify-colab-run-llm/features/notebook-integrity.md` |
| HF GGUF audit skill CLIs | `.agents/skills/hf-gguf-colab-audit/scripts/` | `.agents/skills/verify-colab-run-llm/features/skill-audit-clis.md` |
| Colab benchmark CLI | `scripts/bench_colab.py`, `docs/benchmarking.md` | `.agents/skills/verify-colab-run-llm/features/bench-colab.md` |
| Inference backends | `src/colab_llm/server.py`, `src/colab_llm/strata_engine.py`, `src/colab_llm/autotune.py`, `src/colab_llm/binaries.py` | `tests/test_server.py`, `tests/test_strata_engine.py`, `tests/test_autotune.py`, `tests/test_binaries.py` |
| Storage, hardware, secrets, logging, tunnel | `src/colab_llm/storage.py`, `src/colab_llm/hardware.py`, `src/colab_llm/secrets_mgr.py`, `src/colab_llm/logging_mgr.py`, `src/colab_llm/tunnel.py` | `tests/test_storage.py`, `tests/test_hardware.py`, `tests/test_secrets_mgr.py`, `tests/test_logging_mgr.py`, `tests/test_tunnel.py` |

## Module map (`src/colab_llm/`)

| Module | Responsibility | Key entry points |
| :--- | :--- | :--- |
| `autotune.py` | Pure runtime flag tuning (`--lazy-mode`, `--load-mode`, `--cache-ram`, threads, batches, warmup, speculative decoding) | `AutoTuneDecision`, `compute_autotune_decision` |
| `binaries.py` | `llama-server` and `cloudflared` resolution, Drive cache, CUDA precompiled fetch, CMake fallback | `resolve_latest_llama_release_tag`, `validate_llama_server_binary`, `resolve_llama_server_binary`, `ensure_cloudflared_binary` |
| `client_config.py` | Atomic JSON/YAML updaters for `pi`, Hermes Agent, DeepSeek Harness (`!!js` preserved), and Claude Code | `build_pi_provider_entry`, `update_pi_models_json`, `update_hermes_config_yaml`, `update_dsh_config`, `normalize_anthropic_base_url`, `update_claude_code_settings_json` |
| `client_config_cli.py` | `colab-llm-connect` CLI entrypoint (reused by `scripts/update_clients.py` and `uvx`) | `main` |
| `hardware.py` | `nvidia-smi` parser, 6-tier GPU classifier, RAM/disk stats, resource snapshots | `GpuInfo`, `parse_nvidia_smi`, `detect_gpu`, `detect_gpu_and_metrics`, `detect_system_ram_gb`, `collect_hardware_profile`, `collect_resource_snapshot` |
| `logging_mgr.py` | Secret redaction, `llama-server` metrics parsing, token-weighted aggregation, redacted `.zip` export | `SessionLogManager`, `build_run_id`, `redact_text`, `parse_llama_server_metrics`, `aggregate_request_metrics` |
| `meta.py` | Shared project identity and repository URL constants | `AUTHOR_NAME`, `AUTHOR_URL`, `REPO_SLUG`, `REPO_URL` |
| `notebook_ui.py` | Pure HTML Ready Card renderer for Colab Cell 4 (no IPython dep; optional `persistent` badge for named tunnels) | `render_ready_card_html` |
| `profiles.py` | YAML loader, Draft 2020-12 JSON Schema validator, auto engine resolver, Strata compatibility gate, non-secret runtime config builder | `ResolvedProfile`, `StrataTierConfig`, `load_and_validate_profile`, `list_available_profiles`, `strata_can_run`, `resolve_engine`, `resolve_profile`, `build_runtime_config` |
| `proxy.py` | Stdlib HTTP/SSE keepalive proxy, optional static chat UI at `/` & `/chat`, Bearer-protected `/v1/colab-config`, SSE Bearer auth, `max_input_tokens` `413` guard, client-disconnect abort, optional metrics | `KeepaliveProxyServer` |
| `secrets_mgr.py` | Colab Secrets / env / CSPRNG loader, `TunnelConfig` validation (`quick` vs `named`), and redaction helper | `TunnelMode`, `TunnelConfig`, `SessionSecrets`, `load_session_secrets`, `redact` |
| `server.py` | `llama-server` command/env builder, port guard, launcher, readiness poll, `stop_server` | `default_http_get`, `ensure_port_available`, `build_llama_server_cmd`, `build_llama_server_env`, `start_llama_server`, `wait_for_server_ready`, `stop_server` |
| `storage.py` | HF GGUF single/multi-shard resolver, auxiliary files (`mmproj`, `mtp`, `ple`, `control_vector`), `hf_xet` concurrent bundle download, SSD staging, atomic skip-unchanged CUDA JIT `nv-cache` sync | `SHARD_RE`, `ModelBundlePaths`, `ModelPathResult`, `ensure_drive_layout`, `resolve_gguf_files`, `download_gguf_to_drive`, `download_model_bundle_to_drive`, `prepare_model_for_serving`, `sync_dir_skip_unchanged`, `sync_nv_cache`, `start_nv_cache_sync` |
| `strata_engine.py` | Strata install/cache, hardlink model dir, launch command/env, tokenizer/defaults, detached server handle, log/metrics hooks | `resolve_strata_binary`, `needs_cuda12`, `build_strata_model_dir`, `build_strata_launch_cmd`, `StrataServer`, `start_strata_server`, `fetch_strata_metrics` |
| `tunnel.py` | `cloudflared` Quick/Named Tunnel launcher (`TUNNEL_TOKEN` env-only), DoH-pinned auth verification, watchdog loop | `extract_trycloudflare_url`, `build_cloudflared_cmd`, `build_named_tunnel_cmd`, `build_named_tunnel_env`, `start_quick_tunnel`, `start_named_tunnel`, `start_tunnel`, `verify_tunnel_auth`, `verify_or_restart_quick_tunnel`, `verify_or_restart_tunnel`, `SessionWatchdog` |
| `web_ui.py` | Zero-dependency single-file temporary browser chat UI (no CDN, no embedded secret) | `render_chat_html` |

## Invariants

- Pass `LLAMA_API_KEY`, `STRATA_API_KEY`, and `TUNNEL_TOKEN` only through subprocess env, never CLI flags.
- `KeepaliveProxyServer` checks Bearer auth on streaming SSE requests (`_handle_sse_stream`, including OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, and Anthropic `/v1/messages`) and fails closed (`401`) on both SSE auth (empty `api_key`) and `GET`/`HEAD /v1/colab-config` (using `config_api_key or api_key`). Non-streaming transparent routes (`_handle_transparent`, including `GET /v1/models`) rely on the upstream engine for auth. Inject `stream_options.include_usage` only on `_INCLUDE_USAGE_PATHS` (`/v1/chat/completions`, `/v1/completions`), never on `/v1/responses` or `/v1/messages`.
- `KeepaliveProxyServer` routes `GET`/`HEAD` `/`, `/chat`, and `/v1/colab-config` before reading request bodies, snapshots `_runtime_config` once per request, enforces `max_body_bytes` (default `32 MiB`, `413`; invalid/negative `Content-Length` `400`; `Transfer-Encoding: chunked` `501`), caps concurrent SSE streams via `max_concurrent_streams` (default `32`, `503`), and streams non-metric transparent responses via `resp.read1(16384)`.
- Named Tunnel mode is strictly opt-in via Colab Secrets (`CF_TUNNEL_TOKEN` + `CF_TUNNEL_URL`); half-configured state fails fast with `ValueError` inside `load_session_secrets()`, and ingress must target `PROXY_PORT = 18081`.
- Update `/v1/colab-config` via `KeepaliveProxyServer.set_runtime_config(build_runtime_config(...))` so Quick Tunnel restarts update `base_url` atomically without callback exception risk.
- `KeepaliveProxyServer._fetch_upstream` keeps `except Exception` so background-thread failures propagate through `chunk_queue` instead of hanging the request handler.
- `KeepaliveProxyServer._fetch_upstream` returns early when `abort_event.is_set()`, and `_AbortableHTTPConnection.connect()` re-checks `abort_event` before and after `socket.create_connection()` so aborted SSE requests never open or send to upstream (`NoRequestAfterAbort` in `.agents/skills/formal-verify-sse-proxy/`).
- `SessionLogManager._refresh_engine_data` keeps `except Exception` around the injected `_engine_metrics_source` callback during final sync.
- Never hardcode dynamic autotune flags (`--lazy-mode`, `--cache-ram`, `--load-mode`, `-t`, `-tb`) inside profile `extra_flags`.
- Keep `docs/models.md` tables, `README.md` counts, and `notebooks/colab_serve.ipynb` (`MODEL_SLUG` and Cell 0 profile/tier counts) synced via `scripts/sync_profiles.py`.
- Keep all code-cell outputs in `notebooks/colab_serve.ipynb` empty (`outputs == []`).
- Never edit upstream vendored reference docs under `.agents/skills/llama-cpp/` or `.agents/skills/strata/`.
- Keep client config tests isolated with disposable `HOME`, `USERPROFILE` (Windows), and `--dsh-home`.

## Standard verification commands

```bash
uv run --no-project --with ruff ruff check .
uv run --no-project --with ruff ruff format --check .
uv run --no-project --with pyyaml --with jsonschema scripts/sync_profiles.py --check
uv run --no-project --with pytest --with pyyaml --with jsonschema pytest -q
```

For `KeepaliveProxyServer` end-to-end checks on ephemeral `127.0.0.1` ports:

```bash
uv run --no-project --with pyyaml --with jsonschema python .agents/skills/verify-colab-run-llm/scripts/verify_proxy.py --evidence-dir "${TEMP:-/tmp}/colab-run-llm-verify/keepalive-proxy"
```

Local checks do not verify real Colab GPU execution (`llama-server`, `strata`, `cloudflared`, `nvidia-smi`, Drive OAuth, Hugging Face downloads). Report those steps as unverified.

## Keep this map accurate

Update `AGENTS.md` and `.agents/skills/verify-colab-run-llm/features/` in the same change whenever you:

- add, rename, or remove a module or public entry point in `src/colab_llm/`
- add a user-facing CLI flag, env var, or notebook parameter
- change a proxy, auth, or profile schema invariant

## Learned User Preferences

- When a request ends with "do not make changes" (or asks to `/architect`, `/how`, or review first), present the plan/analysis only and wait for explicit approval before editing files.
- Keep architecture documentation separated from engine-specific docs and split topics out of `README.md` into focused `docs/` pages.
- Keep Colab automation ToS-compliant: use `google-colab-cli` default auth (`oauth2`), auto-terminate benchmark VMs (never pass `--keep`), and document official CLI install paths.
- Ensure long-running remote CLI commands stream live progress (stages, heartbeats, inspect/stop commands) instead of buffering output until exit.
- Keep benchmark tooling flexible with custom prompts and domain presets (not only Voxel Pagoda) so specialized models like MedGemma can be tested appropriately.
- Keep optional browser UI features opt-out via a toggle (e.g., `ENABLE_CHAT_UI`) so developers using CLI/API clients (`pi`, Claude Code, etc.) can serve the plain API endpoint without UI interception.
- Style repo web UIs with the `samuele.lol` dual-theme design system (light/dark tokens, flat single-column layout, monospace headings/status) using zero external CDNs.
- Mask secrets visually in the Colab Ready Card behind a Reveal toggle while letting Copy copy the real value directly.
- Keep end-user setup flows zero-clone and free of pre-installed `python`/`git`/`uv` prerequisites by bootstrapping `uv` and delegating to `colab-llm-connect` rather than duplicating logic in standalone native scripts.
- Default connect commands and docs to `--client all` instead of a single client like `claude`.
- Commit only when explicitly requested after verification passes. Never commit directly to `main`; always use feature branches and PRs (repo owner/admin included).
- Keep PRs and issues clean and scoped: file one issue per finding with real engineering titles (no audit labels/UUIDs), keep docs/verification skills updated per PR, and omit unrelated local hook notes (like `AGENTS.md` edits) from PR descriptions.

## Learned Workspace Facts

- Local `google-colab-cli` (`colab`) uses default `oauth2` auth (`--auth=adc` fails with Unauthorized); `colab run` defaults to a 30s kernel-silence timeout, so `scripts/bench_colab.py` passes `--timeout 1800`.
- `scripts/bench_colab.py` supports `--prompt`, `--prompt-file`, `--prompt-preset` (e.g., `medical`), `--strata-set KEY=VAL`, `--strata-context`, `--strata-kv`, `--env KEY[=VAL]` (secret-redacted in dry-run/logs/JSON), and `--out-dir` (`<YYYYMMDD_HHMMSS>_<gpu>-<model>-<engine>.json`), streaming live `[1/6]`–`[6/6]` stages and 15s heartbeats while framing the final JSON report with a sentinel.
- When `ENABLE_CHAT_UI = True` (default), `KeepaliveProxyServer` intercepts `GET`/`HEAD` `/` and `/chat` to serve `src/colab_llm/web_ui.py`; when `False`, it passes `chat_ui_html=None` so `/` passes through transparently to the running engine (`llama-server` or `strata`).
- Connect entrypoints (`src/colab_llm/client_config_cli.py`, `src/colab_llm/notebook_ui.py`, `docs/clients.md`) default to `--client all`.
- Short links on `links.samuele.lol`: `/colab` (repo) and `/runcolab` (open `colab_serve.ipynb` in Colab).
- Project write-up URL: `https://samuele.lol/writing/colab-run-llm/`.
- `ensure_strata_tokenizer()` keeps untouched raw HF tokenizer files under `data_dir / "models" / family_slug / "tokenizer"` because Strata 0.2.35 `qwen4_tokenizer_raw()` checks pinned file size and SHA-256.
- `src/colab_llm/client_config_cli.py` auto-fetches `model`, `context_window`, `max_tokens`, `vision`, and `reasoning` from `GET <url>/v1/colab-config` (Bearer `<config_key or api_key>`) when `--model` or `--ctx` is omitted; `/v1/colab-config` never returns `LLM_API_KEY`, so `--api-key` stays required.
- On live Colab, `strata launch --status --output json` omits `pid` (`name`, `profile`, `state`, `port`, `url`, `host`, `config`); `GET /health` returns HTTP `200` JSON with `"service": "strata"`, `"status": "ok"`, and `"loaded": true`.
- Strata runtime state under `${XDG_STATE_HOME:-~/.local/state}/strata/runtime/` stores the detached `serve.server` PID in `launch-*.ready.json` (`pid`, `bound_port`, `created_at`, no secrets), whereas `launch-*.child.json` (`host_token`) and `launch-*.json` (`token`, `host_pid`) contain secrets and must not be read for PID tracking.
- The GitHub repo disallows merge commits and requires up-to-date `test` CI checks before squash-merging PRs.
- `.gitignore` ignores `.agents/*` except allowlisted skills under `.agents/skills/` (`hf-gguf-colab-audit`, `llama-cpp`, `strata`, `verify-colab-run-llm`, `formal-verify-sse-proxy`, `formal-verify-tunnel-lifecycle`, `formal-verify-log-sync`); local verification scripts include `verify_strata_tar_and_flags.py` and the three TLA+ `check_*_spec.py --mutate` scripts.
