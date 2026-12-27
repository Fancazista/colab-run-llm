# AGENTS.md

Repo map and operating guide for `colab-run-llm`. Read this before making changes.

## What this repo is

`colab-run-llm` serves 26B to 35B GGUF models on a Google Colab GPU over a private OpenAI-compatible HTTPS endpoint. It runs `llama-server` from `llama.cpp` or headless `strata` behind a local HTTP/SSE keepalive proxy and a Cloudflare Quick Tunnel or opt-in Named Tunnel.

## Feature map

Every change maps to one or more features below. Read the matching verification recipe under [.agents/skills/verify-colab-run-llm/features/README.md](.agents/skills/verify-colab-run-llm/features/README.md) before and after editing:

| Feature | Owners | Verification recipe |
| :--- | :--- | :--- |
| Profile schema and sync | `profiles/<owner>/<model>.yaml`, `profiles/schema.json`, `src/colab_llm/profiles.py`, `scripts/sync_profiles.py` | `.agents/skills/verify-colab-run-llm/features/profile-sync.md` |
| Client config updater for `pi`, Hermes, DSH, and Claude Code | `src/colab_llm/client_config.py`, `src/colab_llm/client_config_cli.py`, `scripts/update_clients.py`, `scripts/connect.sh`, `scripts/connect.ps1` | `.agents/skills/verify-colab-run-llm/features/client-config.md` |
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
| `client_config.py` | Atomic JSON and YAML updaters for `pi`, Hermes Agent, DeepSeek Harness with `!!js` preserved, and Claude Code | `build_pi_provider_entry`, `update_pi_models_json`, `update_hermes_config_yaml`, `update_dsh_config`, `normalize_anthropic_base_url`, `update_claude_code_settings_json` |
| `client_config_cli.py` | `colab-llm-connect` CLI entrypoint, reused by `scripts/update_clients.py` and `uvx` | `main` |
| `hardware.py` | `nvidia-smi` parser, 6-tier GPU classifier, RAM/disk stats, resource snapshots | `GpuInfo`, `parse_nvidia_smi`, `detect_gpu`, `detect_gpu_and_metrics`, `detect_system_ram_gb`, `collect_hardware_profile`, `collect_resource_snapshot` |
| `logging_mgr.py` | Secret redaction, `strata_version` capture on `engine_ready`, `llama-server` metrics parsing, disjoint `requests_aborted` vs `requests_failed` + `error_status_counts`, redacted `error_preview`, token-weighted aggregation, redacted `.zip` export | `SessionLogManager`, `build_run_id`, `redact_text`, `parse_llama_server_metrics`, `aggregate_request_metrics` |
| `meta.py` | Shared project identity and repository URL constants | `AUTHOR_NAME`, `AUTHOR_URL`, `REPO_SLUG`, `REPO_URL` |
| `notebook_ui.py` | Pure HTML Ready Card renderer for Colab Cell 4 with no IPython dependency and an optional `persistent` badge for named tunnels | `render_ready_card_html` |
| `profiles.py` | YAML loader, Draft 2020-12 JSON Schema validator, auto engine resolver, Strata compatibility gate, `resolve_effective_vision` / `strata.vision` / runtime vision clamp, non-secret runtime config builder | `ResolvedProfile`, `StrataTierConfig`, `load_and_validate_profile`, `list_available_profiles`, `strata_can_run`, `resolve_engine`, `resolve_profile`, `resolve_effective_vision`, `build_runtime_config` |
| `proxy.py` | Stdlib HTTP/SSE keepalive proxy, optional static chat UI at `/` and `/chat`, Bearer-protected `/v1/colab-config`, SSE Bearer auth, `max_input_tokens` `413` guard, client-disconnect abort, optional metrics | `KeepaliveProxyServer` |
| `secrets_mgr.py` | Colab Secrets, env, and CSPRNG loader, `TunnelConfig` validation for `quick` versus `named`, and redaction helper | `TunnelMode`, `TunnelConfig`, `SessionSecrets`, `load_session_secrets`, `redact` |
| `server.py` | `llama-server` command and env builder, port guard, launcher, readiness poll, `stop_server` | `default_http_get`, `ensure_port_available`, `build_llama_server_cmd`, `build_llama_server_env`, `start_llama_server`, `wait_for_server_ready`, `stop_server` |
| `storage.py` | HF GGUF single and multi-shard resolver, auxiliary files `mmproj`, `mtp`, `ple`, and `control_vector`, `hf_xet` concurrent bundle download, SSD staging, atomic skip-unchanged CUDA JIT `nv-cache` sync | `SHARD_RE`, `ModelBundlePaths`, `ModelPathResult`, `ensure_drive_layout`, `resolve_gguf_files`, `download_gguf_to_drive`, `download_model_bundle_to_drive`, `prepare_model_for_serving`, `sync_dir_skip_unchanged`, `sync_nv_cache`, `start_nv_cache_sync` |
| `strata_engine.py` | Strata install and cache, hardlink model dir, launch command and env (`STRATA_QWEN4_MTP_SIDECAR`), tokenizer and defaults, detached server handle, log start timestamp and memlock limit helpers, log and metrics hooks | `resolve_strata_binary`, `needs_cuda12`, `build_strata_model_dir`, `extract_engine_start_ts`, `detect_memlock_limit`, `build_strata_launch_cmd`, `build_strata_env`, `StrataServer`, `start_strata_server`, `fetch_strata_metrics` |
| `tunnel.py` | `cloudflared` Quick and Named Tunnel launcher with `TUNNEL_TOKEN` passed only through the environment, DoH-pinned auth verification, watchdog loop | `extract_trycloudflare_url`, `build_cloudflared_cmd`, `build_named_tunnel_cmd`, `build_named_tunnel_env`, `start_quick_tunnel`, `start_named_tunnel`, `start_tunnel`, `verify_tunnel_auth`, `verify_or_restart_quick_tunnel`, `verify_or_restart_tunnel`, `SessionWatchdog` |
| `web_ui.py` | Zero-dependency single-file temporary browser chat UI with no CDN and no embedded secret | `render_chat_html` |

## Invariants

- Pass `LLAMA_API_KEY`, `STRATA_API_KEY`, and `TUNNEL_TOKEN` only through subprocess env, never CLI flags.
- `KeepaliveProxyServer` checks Bearer auth in `_handle_sse_stream` for streaming SSE requests on OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, and Anthropic `/v1/messages`. It fails closed with HTTP `401` on empty `api_key` for SSE auth and on `GET` or `HEAD /v1/colab-config` using `config_api_key or api_key`. Non-streaming transparent routes in `_handle_transparent`, including `GET /v1/models`, rely on the upstream engine for auth. Inject `stream_options.include_usage` only on `_INCLUDE_USAGE_PATHS`, which contains `/v1/chat/completions` and `/v1/completions`, never on `/v1/responses` or `/v1/messages`.
- `KeepaliveProxyServer` routes `GET` and `HEAD` for `/`, `/chat`, and `/v1/colab-config` before reading request bodies and snapshots `_runtime_config` once per request. It enforces `max_body_bytes` with a `32 MiB` default returning `413`, rejects invalid or negative `Content-Length` with `400`, and rejects `Transfer-Encoding: chunked` with `501`. It caps concurrent SSE streams with `max_concurrent_streams` at a default of `32` returning `503`, and streams non-metric transparent responses through `resp.read1(16384)`.
- Named Tunnel mode is opt-in through Colab Secrets `CF_TUNNEL_TOKEN` and `CF_TUNNEL_URL`. A half-configured state fails fast with `ValueError` inside `load_session_secrets()`, and ingress must target `PROXY_PORT = 18081`.
- Update `/v1/colab-config` via `KeepaliveProxyServer.set_runtime_config(build_runtime_config(...))` so Quick Tunnel restarts update `base_url` atomically without callback exception risk.
- `KeepaliveProxyServer._fetch_upstream` keeps `except Exception` so background-thread failures propagate through `chunk_queue` instead of hanging the request handler.
- `KeepaliveProxyServer._fetch_upstream` returns early when `abort_event.is_set()`, and `_AbortableHTTPConnection.connect()` re-checks `abort_event` before and after `socket.create_connection()` so aborted SSE requests never open or send to upstream. This satisfies `NoRequestAfterAbort` in `.agents/skills/formal-verify-sse-proxy/`.
- `KeepaliveProxyServer._stream_sse_response` forwards upstream `resp.status` over `chunk_queue` so request metrics record the real upstream HTTP status (for example `400`) while keeping the SSE wire status `200`. When `upstream_status >= 400`, it buffers up to `16 KiB` of the error body, emits a valid SSE error frame (`type: "upstream_error"`, `code: status`) plus `data: [DONE]`, and records a redacted `error_preview` capped at 240 characters. Non-streaming `POST >= 400` in `_handle_transparent` also records `error_preview` while preserving the real HTTP status.
- Effective vision is resolved through one helper (`resolve_effective_vision` / `ResolvedProfile.effective_vision`), clamped by `ENABLE_VISION`, `strata.vision` (when `engine == "strata"`), and live engine truth (`engine.images` on Strata, `GET /props` `modalities.vision` on `llama.cpp`). `client_config_cli.py` gives live `remote_cfg["vision"]` precedence over static profile YAML and warns on stderr if `--vision` is forced when the server reports `vision=false`.
- `SessionLogManager._refresh_engine_data` keeps `except Exception` around the injected `_engine_metrics_source` callback during final sync.
- Never hardcode dynamic autotune flags (`--lazy-mode`, `--cache-ram`, `--load-mode`, `-t`, `-tb`) inside profile `extra_flags`.
- Keep `docs/models.md` tables, `README.md` counts, `notebooks/colab_serve.ipynb` `MODEL_SLUG` and Cell 0 profile and tier counts, and `assets/social-preview.png` `tEXt` metadata synced with `scripts/sync_profiles.py`. (`--check` reads PNG `tEXt` chunks via stdlib without Pillow; write mode invokes `scripts/generate_social_preview.py` lazily when metadata is stale or `--force-social-preview` is passed.)
- Keep all code-cell outputs in `notebooks/colab_serve.ipynb` empty with `outputs == []`.
- Never edit upstream vendored reference docs under `.agents/skills/llama-cpp/` or `.agents/skills/strata/`.
- Keep client config tests isolated with disposable `HOME`, `USERPROFILE` on Windows, and `--dsh-home`.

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

## Learned user preferences

- When a request ends with "do not make changes", or asks for `/architect`, `/how`, or a review first, present the plan or analysis only and wait for explicit approval before editing files.
- Keep architecture documentation separated from engine-specific docs and split topics out of `README.md` into focused `docs/` pages.
- Keep Colab automation compliant with the Terms of Service. Use `google-colab-cli` default `oauth2` auth, auto-terminate benchmark VMs by never passing `--keep`, and document official CLI install paths.
- Stream live progress with stages, heartbeats, and inspect or stop commands for long-running remote CLI commands instead of buffering output until exit.
- Support custom prompts and domain presets, not only Voxel Pagoda, in benchmark tooling so users can test specialized models such as MedGemma.
- Make optional browser UI features opt-out with a toggle such as `ENABLE_CHAT_UI` so CLI and API client users of `pi` or Claude Code can serve the plain API endpoint without UI interception.
- Style repository web UIs with the `samuele.lol` dual-theme design system using light and dark tokens, a flat single-column layout, monospace headings and status text, and zero external CDNs.
- Mask secrets visually in the Colab Ready Card behind a Reveal toggle while letting Copy copy the real value directly.
- Keep end-user setup flows zero-clone without pre-installed `python`, `git`, or `uv` prerequisites. Bootstrap `uv` and delegate to `colab-llm-connect` instead of duplicating logic in standalone native scripts.
- Default connect commands and docs to `--client all` instead of a single client like `claude`.
- Commit only when explicitly requested after verification passes. Never commit directly to `main`, even as repository owner or admin. Always use feature branches and pull requests.
- Keep pull requests and issues scoped. File one issue per finding with real engineering titles and no audit labels or UUIDs. Update docs and verification skills in each pull request, and omit unrelated local hook notes such as `AGENTS.md` edits from pull request descriptions.

## Learned workspace facts

- Local `google-colab-cli` (`colab`) uses default `oauth2` auth because `--auth=adc` fails with Unauthorized. `colab run` defaults to a 30s kernel-silence timeout, so `scripts/bench_colab.py` passes `--timeout 1800`.
- `scripts/bench_colab.py` supports `--prompt`, `--prompt-file`, `--prompt-preset` such as `medical`, `--strata-set KEY=VAL`, `--strata-context`, `--strata-kv`, `--env KEY[=VAL]` redacted in dry-run, logs, and JSON, and `--out-dir` using `<YYYYMMDD_HHMMSS>_<gpu>-<model>-<engine>.json`. It streams live `[1/6]` through `[6/6]` stages and 15s heartbeats while framing the final JSON report with a sentinel.
- When `ENABLE_CHAT_UI = True`, the default, `KeepaliveProxyServer` intercepts `GET` and `HEAD` for `/` and `/chat` to serve `src/colab_llm/web_ui.py`. When `False`, it passes `chat_ui_html=None` so `/` passes through transparently to the running engine, `llama-server` or `strata`.
- Connect entrypoints in `src/colab_llm/client_config_cli.py`, `src/colab_llm/notebook_ui.py`, and `docs/clients.md` default to `--client all`.
- Short links on `links.samuele.lol` are `/colab` for the repository and `/runcolab` to open `colab_serve.ipynb` in Colab.
- Project write-up URL is `https://samuele.lol/writing/colab-run-llm/`.
- `ensure_strata_tokenizer()` keeps untouched raw HF tokenizer files under `data_dir / "models" / family_slug / "tokenizer"` because Strata 0.2.35 `qwen4_tokenizer_raw()` checks pinned file size and SHA-256.
- `src/colab_llm/client_config_cli.py` fetches `model`, `context_window`, `max_tokens`, `vision`, and `reasoning` from `GET <url>/v1/colab-config` with Bearer `<config_key or api_key>` when `--model` or `--ctx` is omitted. `/v1/colab-config` never returns `LLM_API_KEY`, so `--api-key` stays required.
- On live Colab, `strata launch --status --output json` omits `pid` and returns `name`, `profile`, `state`, `port`, `url`, `host`, and `config`. `GET /health` returns HTTP `200` JSON with `"service": "strata"`, `"status": "ok"`, and `"loaded": true`.
- Strata runtime state under `${XDG_STATE_HOME:-~/.local/state}/strata/runtime/` stores the detached `serve.server` PID in `launch-*.ready.json` with `pid`, `bound_port`, `created_at`, and no secrets. `launch-*.child.json` holds `host_token`, and `launch-*.json` holds `token` and `host_pid`, so PID tracking must not read them.
- The GitHub repo disallows merge commits and requires up-to-date `test` CI checks before squash-merging pull requests.
- `.gitignore` ignores `.agents/*` except allowlisted skills under `.agents/skills/`: `hf-gguf-colab-audit`, `llama-cpp`, `strata`, `verify-colab-run-llm`, `formal-verify-sse-proxy`, `formal-verify-tunnel-lifecycle`, and `formal-verify-log-sync`. Local verification scripts include `verify_strata_tar_and_flags.py` and the three TLA+ `check_*_spec.py --mutate` scripts.
