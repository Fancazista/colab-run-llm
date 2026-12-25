# Architecture

`colab-run-llm` turns a Google Colab GPU into a private, OpenAI-compatible HTTPS endpoint served by `llama.cpp` (`llama-server`) or headless [Strata](https://github.com/Niko1221/Strata) behind a local HTTP/SSE keepalive proxy and a Cloudflare Quick Tunnel or opt-in Named Tunnel.

```text
+----------------------------------+
|  Client (pi / Hermes / OpenAI)   |
+----------------+-----------------+
                 | HTTPS + Authorization: Bearer <API_KEY>
                 v
+----------------------------------+
|   Cloudflare Tunnel              |
|   Quick (.trycloudflare) or Named|
+----------------+-----------------+
                 | http://127.0.0.1:18081
                 v
+----------------------------------+
|   KeepaliveProxyServer           |
|   127.0.0.1:18081 (proxy.py)     |
|   - Immediate 200 SSE headers    |
|   - ": keepalive\n\n" every 15s  |
|   - Immediate upstream abort     |
|   - Connection: close            |
|   - Optional metrics & token cap |
+----------------+-----------------+
                 | http://127.0.0.1:18080
                 v
+----------------------------------+
|   Inference engine (ENGINE)      |
|   127.0.0.1:18080                |
|   - llama-server (server.py)     |
|     auth via LLAMA_API_KEY env   |
|   - or Strata (strata_engine.py) |
|     auth via STRATA_API_KEY env  |
|   - Auto-tuned YAML profile      |
+----------------------------------+
```

## Keepalive SSE proxy (`src/colab_llm/proxy.py`)

Cloudflare tunnels drop idle connections during long prompt prefills (`ECONNRESET`). `KeepaliveProxyServer` avoids that without external dependencies:

- On streaming `POST /v1/chat/completions` and `POST /v1/completions` requests, the proxy validates the Bearer token, starts the upstream request on a background thread, and sends `HTTP/1.1 200` with `Content-Type: text/event-stream`, `Cache-Control: no-cache`, `X-Accel-Buffering: no`, and `Connection: close`.
- If the engine is still in prefill after `15s` (`keepalive_interval_s=15.0`), the proxy writes `: keepalive\n\n` to keep the tunnel open.
- **Abort propagation.** If the client disconnects during streaming or prefill (detected via write error or socket EOF polling), the proxy sets `abort_event` and closes the upstream TCP connection (`SHUT_RDWR` and `close()`) so the engine cancels the active slot task. `_fetch_upstream` returns early if `abort_event` is already set before calling `conn.request()`, and `_AbortableHTTPConnection.connect()` re-checks `abort_event` before and after `socket.create_connection()` so an aborted request never attaches a socket or sends HTTP bytes to the upstream engine.
- **Zero-overhead fast path.** When `ENABLE_ANALYTICS = False`, `on_request_metrics` is `None` and `inject_include_usage` is `False`. The proxy skips JSON body parsing, `stream_options.include_usage` injection, and line-by-line SSE inspection, forwarding raw upstream bytes while keeping abort propagation active.
- **Input token cap and body limits.** `GET`/`HEAD` `/`, `/chat`, and `/v1/colab-config` are routed before reading request bodies. `_read_request_body()` enforces `max_body_bytes` (default `32 MiB`, HTTP `413`), rejects invalid or negative `Content-Length` with `400`, and rejects `Transfer-Encoding: chunked` with `501`. An optional `MAX_INPUT_TOKENS` guard also rejects oversized prompts (`len(body) // 4 > max_input_tokens`) with HTTP `413` before hitting the engine.
- **Stream concurrency and transparent streaming.** Active SSE streams are capped by `max_concurrent_streams` (default `32`, returning HTTP `503` when full). Non-metric transparent responses stream in `16 KiB` chunks via `resp.read1()` instead of buffering the full upstream body.
- **Auth split.** The proxy enforces fail-closed Bearer auth (including empty `api_key`) directly on streaming SSE requests (`_handle_sse_stream`) and `/v1/colab-config` (using a single `_runtime_config` snapshot per request). Non-streaming transparent routes (`_handle_transparent`, including `GET /v1/models`) rely on the upstream engine (`llama-server` or `strata`) for auth.

## Fast startup (`src/colab_llm/storage.py`, `src/colab_llm/binaries.py`)

- `storage.py` sets `HF_XET_HIGH_PERFORMANCE=1` for Hugging Face downloads, resolves single or multi-shard GGUF files (`-00001-of-0000N.gguf`) with fallback quantizations, and skips Drive staging when `USE_DRIVE = False` (serving directly from `/content`).
- `download_model_bundle_to_drive()` checks local cache first for weights and each optional sidecar (`mmproj`, `mtp`, `ple`, `control_vector`) when `skip_hub_check_if_cached=True`. Cache hits skip Hub API calls. For cache misses, it calls `HfApi.list_repo_files()` once per unique uncached repo and downloads uncached files through one `ThreadPoolExecutor` (`DEFAULT_DOWNLOAD_MAX_WORKERS = 3`). It calls `hf_hub_download` instead of `snapshot_download` to support cross-repo sidecars, keep exact shard tuple order, write `verify_sha256` sidecars, and skip `repo_info` and `list_repo_tree` calls. On failure, it cancels queued futures and calls `pool.shutdown(wait=False, cancel_futures=True)` so sibling futures do not block the caller.
- `binaries.py` resolves `llama-server` in order: Drive cache (`cached_or_latest` checks cached `b*` tags newest-first; `latest` queries GitHub API with fallback `DEFAULT_LLAMA_RELEASE_TAG = "b13023"`), official Ubuntu CUDA 12.8 precompiled release plus `cudart`, then CMake source build targeting `sm_XX`. `ensure_cloudflared_binary()` stages to `cloudflared.new` and swaps via `os.replace()` to avoid `ETXTBSY` when an earlier tunnel is still running.
- Cell 3 runs a 4-worker `ThreadPoolExecutor` to fetch the engine binary, fetch and pre-start `cloudflared`, run `download_model_bundle_to_drive()` plus SSD staging, and restore `nv-cache` via `sync_nv_cache()` in parallel. Pre-starting `cloudflared` in Quick Tunnel mode overlaps `trycloudflare.com` DNS propagation with model download and load. Named Tunnel mode keeps a fixed hostname.
- `server.py` passes `--no-warmup` on prebuilt native-SASS GPUs (`sm_86`, `sm_89`) and enables warmup on PTX-JIT architectures (`sm_75` T4, `sm_80` A100, `sm_90` H100). It stores CUDA JIT cubins in `CUDA_CACHE_PATH=/content/nv-cache` (`CUDA_CACHE_MAXSIZE = 2 GiB`).
- When `USE_DRIVE and ENGINE == "llama.cpp"`, `storage.py` syncs `drive_layout["nv_cache"]` and `/content/nv-cache` via `sync_dir_skip_unchanged()`. It copies only missing or size-changed files through a per-file temp path and `os.replace()`. It skips source files that vanish mid-sync and aborts with temp cleanup on destination `OSError`. A per-destination non-blocking lock prevents concurrent writers. Cell 3 restores `nv-cache` with `sync_nv_cache()`. Cell 4 starts a daemon write-back with `start_nv_cache_sync()` after `wait_for_server_ready()`. Cell 5 calls `sync_nv_cache()` in `finally` to save kernels compiled after `/health`. When `USE_DRIVE = False`, Drive `nv-cache` is untouched even if `LOG_STORAGE = "drive"`.

## Tunnel and watchdog (`src/colab_llm/tunnel.py`)

- `start_quick_tunnel()` runs `cloudflared tunnel --url http://127.0.0.1:<port> --no-autoupdate`, drains stdout continuously on a daemon thread, and retries up to `max_attempts=3` (`retry_delay_s=2.0`) if `cloudflared` exits early.
- `_default_tunnel_http_get()` tries standard HTTPS first; on status `0`, it resolves the IPv4 `A` record via Cloudflare DoH (`https://1.1.1.1/dns-query`) and opens a `_PinnedHTTPSConnection` with SNI to bypass stale local NXDOMAIN caches.
- `verify_tunnel_auth()` polls `/v1/models` retrying on transient statuses `{0, 502, 503, 530}`, failing if unauthenticated returns anything other than `401` or Bearer-authenticated returns anything other than `200`.
- `verify_or_restart_quick_tunnel()` restarts a timed-out or exited tunnel once and re-verifies it.
- `SessionWatchdog` monitors `server_proc` and `tunnel_proc` independently and restarts only the dead process.

## Secrets and redaction (`src/colab_llm/secrets_mgr.py`, `src/colab_llm/logging_mgr.py`)

- `load_session_secrets()` checks Colab Secrets (`LLM_API_KEY`, `HF_TOKEN`), falls back to the `LLM_API_KEY` environment variable, and otherwise generates a 256-bit ephemeral key via `secrets.token_urlsafe(32)`.
- `LLAMA_API_KEY`, `STRATA_API_KEY`, and `TUNNEL_TOKEN` are passed only through the subprocess environment, never on the command line.
- `redact_text()` replaces explicit session secrets with `***REDACTED***` and strips defensive patterns (`Authorization: Bearer|Basic ...`, `LLAMA_API_KEY=...`, `STRATA_API_KEY=...`, `TUNNEL_TOKEN=...`, `github_pat_...`, `ghp_...`, `hf_...`) before writing logs, `cloudflared` stdout tails, `run_summary.json`, `runs_index.jsonl`, or `.zip` exports.

## Runtime auto-tuning (`src/colab_llm/autotune.py`, `src/colab_llm/server.py`)

`compute_autotune_decision()` computes deterministic flags from detected resources (`effective_avail_gb` is `available_ram_gb`, or `system_ram_gb * 0.85` when only total RAM is known). Explicit `profile.extra_flags` always take precedence.

- **`--lazy-mode` (only when `ple_size_gb > 0`).** `off` if `use_no_mmap` or `effective_avail_gb >= ple_size_gb + 6.0`, else `on`.
- **`--load-mode`.** `none` if `use_no_mmap`; `mmap` if `lazy_mode == "on"`; `none` if `has_cpu_offload` (without `lazy_mode == "on"`); otherwise omitted.
- **`--cache-ram` (MiB).** `0` when `effective_avail_gb` is unknown or `< 20.0 GiB`. Otherwise `residual_gb = effective_avail_gb - ple_resident_gb - offload_overhead_gb` (`6.0 GiB` with CPU offload, else `2.0 GiB`): `< 8.0` gives `0`, `< 24.0` gives `4096`, `< 48.0` gives `8192`, and `>= 48.0` gives `16384`.
- **Threads and batching.** `-t` and `-tb` use `physical_cores`. When `vram_mb >= 22000`, `-b 4096 -ub 1024`; otherwise `-b 2048 -ub 512`. Hybrid MoE profiles with CPU offload on `vram_mb >= 75000` add `--moe-cache-mib 2048`.
- **KV reuse and speculative decoding.** Defaults to `--cache-reuse 256` (unless set on the profile or in `extra_flags`). When no MTP draft is active, sets `--spec-type ngram-mod`, and for `architecture == "moe"` adds `--spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 32 --spec-ngram-mod-n-max 64`.
- **PLE prewarming.** Removed (when `lazy_mode == "off"`, `llama-server` reads PLE tensors eagerly into RAM, so prewarming OS page cache beforehand caused double I/O).
- **GPU tiers (`src/colab_llm/hardware.py`).** `detect_gpu()` queries `nvidia-smi` and classifies `t4_16gb`, `v100_16gb`, `l4_24gb`, `a100_40gb`, `a100_80gb` (`>= 60000 MB`), `h100_80gb`, or `unknown`, plus `cuda_arch` (`sm_XX`) and `driver_version`. `detect_gpu_and_metrics()` gathers `GpuInfo`, hardware profile fields, and startup snapshot metrics in one `nvidia-smi` call (falling back to `detect_gpu()` with `None` metrics if the extended query fails).
- **Server CLI (`build_llama_server_cmd`).** Composes pure flag-group helpers (`_base_server_flags`, `_pre_extra_tuning_flags`, `_aux_asset_flags`, `_post_extra_tuning_flags`) in fixed emission order. Supports `enable_vision=False` (omits `--mmproj`), `enable_control_vector=False` (omits `--control-vector` / `--control-vector-scaled`), `backend_sampling=True` (`--backend-sampling`), automatic `--kv-unified` when `parallel > 1`, and forwards profile `sampling` defaults (`--temp`, `--top-p`, `--top-k`, `--min-p`). `_has_flag()` checks canonical long, short, and negation aliases (including `-cmoe`/`--cpu-moe`, `-no-kvu`/`--no-kv-unified`, `-lm`, `-lzm`, `-mm`, and `-cram`) so explicit `extra_flags` never duplicate defaults. Per-request sampling parameters from clients take precedence.

## Related docs

- [Engines and notebook cells](engines.md)
- [Telemetry and benchmark prompt](telemetry.md)
- [Contributing and repo layout](contributing.md)
