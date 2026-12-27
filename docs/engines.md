# Inference engines and notebook cells

`ENGINE` in Cell 1 selects the inference backend. Both engines share Hugging Face downloads, local SSD staging, the API key, the keepalive proxy, the Cloudflare tunnel, the watchdog, session logs, and client config snippets.

## Comparing `llama.cpp` and Strata

| `ENGINE` | Backend | Notes |
| :--- | :--- | :--- |
| `auto` (default) | `strata` when supported, else `llama-server` | Picks `strata` when the profile has a runnable `strata:` section for the detected GPU tier and mode. Otherwise it falls back to `llama.cpp`. |
| `llama.cpp` | `llama-server` | Works with every profile. Supports vision, control vectors, and runtime auto-tuning. |
| `strata` | [Strata](https://github.com/Niko1221/Strata), headless via `strata launch --no-tui` | Installed with upstream `install.sh` into `~/.local`. A pinned `STRATA_VERSION` must match the installed version exactly and is cached on Drive as `bin/strata/<tag>.tar.gz`. |

On a T4 Free runtime with `ista-daslab/qwen4-35b-a3b-gsq-rco` at `IQ2_S`, Strata generated about 1.8x faster than `llama-server`, around 48 versus 26 output tokens per second, in one session each. Its first launch spends several minutes preparing the model pack, and the first long prompt is slower while the expert cache warms up. Use `llama.cpp` for every other profile, for vision and control vectors, or when startup time matters most.

## How Strata runs in `src/colab_llm/strata_engine.py`

- **Compatible profiles.** Only profiles whose files Strata can identify are compatible. See the **Engines** column in [models.md](models.md). Supported builds are `qwen4-35b-a3b` pinned builds from Unsloth `UD-*` and ISTA-DASLab `GSQ-RCO-*`, `inkling-2-mini`, `qwen`, `coder`, and native `.strata` packs such as `sc117/qwen4-35b-a3b-abliterated-strata`. Strata accepts a Qwen4 GGUF only as one of its pinned builds matched by file name. Files from other makers such as bartowski or abiray end in exit code 5, "not a model size Strata knows". `cvec-uncensored` profiles ignore their control vector under Strata, so set `ENGINE = "llama.cpp"` when you need the control vector. Any incompatible profile stops Cell 2 with the list of compatible profiles before downloading.
- **Model files.** Cell 3 hardlinks shards, plus an MTP file when the profile downloads one, into `/content/strata-model/<model_id>` and passes them with `--model-path`. Strata does not need the `llama.cpp` MTP sidecar. For Qwen4 it builds its own drafter at install, and `--mtp auto` decides whether it runs. A GSQ-RCO repository publishes only shard 1, so Cell 3 links its `ngram/` PLE table under the missing shard-2 name. Cell 3 neither downloads nor links the `llama.cpp` `mmproj`.
- **Aliases and storage.** The launch labels the build `<owner>--<model>`, and `/v1/models` also lists the profile's `model_id` through `run-defaults.json` `aliases`. Strata never downloads the model. It writes its prepared pack to `/content/strata-data`, up to twice the shard size. SSD staging reserves the unwritten part, and Cell 4 warns when disk space is short. First-launch readiness timeout is `1800 s`.
- **Binary resolution and Drive cache.** `resolve_strata_binary()` checks the installed binary first. `_version_matches` extracts the first `X.Y.Z` version so `0.2.29` never matches `0.2.2`. If not installed, it restores a pinned tag from Drive `strata/<version>.tar.gz` through `_safe_extract_tar()`. That helper blocks devices, FIFOs, POSIX absolute member names, traversal outside `home`, escaping hardlinks, and escaping relative symlinks while keeping POSIX absolute symlinks from `install.sh`, and logs a warning with the exception type on failure. Otherwise it runs upstream `install.sh` with `STRATA_FEED` set for pinned tags. `"latest"` is not cached on Drive.
- **Launch flags.** `--access local --port <PORT> --api-key-env STRATA_API_KEY --vision on|off --no-tui --yes --restart --output json` keeps the key off the command line and replaces an earlier server when Cell 4 re-runs. When `family` and `build` are both `None` and `model_dir` holds one `*.strata` file, Strata receives that file directly as `--model-path`. Old GPUs with `sm_XX < 75`, such as V100, and NVIDIA drivers older than 580 get `STRATA_CUDA=12`. Profile `sampling` defaults go to `~/.config/strata/run-defaults.json`.
- **Low-RAM runtimes under 32 GB, such as T4 Free.** Adds `--set STRATA_RAM_KEEP_GIB=<5..8>` computed as `min(8, max(5, ceil(0.2 * system_ram_gb)))` whenever `system_ram_gb` is set. On `< 32 GB`, it adds `--set ple-io=mmap` for `qwen4-35b-a3b` and native `.strata` profiles with a PLE sidecar. For `qwen4-35b-a3b` and `deepseek41` GGUF packs, excluding native `.strata` packs and `inkling-2-mini`, it also adds `--set mmap-experts=on`. Settings already in the profile's `set` list win.
- **Liveness.** `strata launch` detaches. `StrataServer` verifies unauthenticated `GET /health` returns HTTP `200` with `"service": "strata"` and `"status": "ok"`, so an unrelated process on the port fails health checks. It reads the detached `serve.server` PID from `runtime/launch-*.ready.json`, which contains zero secrets, and treats the server as dead once `/health` stays unhealthy for `45 s`.
- **Logs.** Strata's own engine, setup, and server logs plus `/metrics` totals are copied into the run logs. See [telemetry.md](telemetry.md).
- **Not used with Strata.** Control vectors, `llama.cpp` autotune flags, and the CUDA JIT cache.

### `strata:` YAML section

Optional `family`, `build_prefix`, and `vision` (`true`, `false`, or `null` to override `mmproj_filename` when Strata lacks a reader for that build) sit at the top of `strata:`. `build_strata_env(..., mtp_sidecar=...)` passes `STRATA_QWEN4_MTP_SIDECAR` in the process environment, never via `--set`. Then define each tier and mode. A missing tier means unsupported on Strata:

- `quant`, `fallback_quant`
- `context` in total tokens shared by all slots. Strata receives `context / parallel` per slot because every Strata slot reserves the full `--context`.
- `kv` set to `int8`, `q4_0`, `k8v4`, `fp16`, or `fp8`
- `parallel`
- `mtp` set to `on`, `off`, or `auto`
- `tune` set to `quick`, `thorough`, or `skip`
- `effort` set to `off`, `low`, `high`, or `xhigh`
- `mtp_filename`, `mtp_repo`, `ple_filename`, `ple_repo` (optional per-mode sidecar overrides)
- `set` with extra `NAME=value` engine settings for `--set`
- `estimated_vram_gb`

Strata flags and settings are documented offline in `.agents/skills/strata/`.

## Notebook cells in `notebooks/colab_serve.ipynb`

The notebook has 8 cells, **Cell 0** through **Cell 6** in order, plus the optional **Cell 7**:

| Cell | Title | What it does |
| :--- | :--- | :--- |
| **Cell 0** | Bootstrap repository and dependencies | Shallow-clones `REPO_URL` at `REPO_BRANCH`, defaulting to `main`, into `/content/colab-run-llm`. On re-run, it fetches and checks out that branch. It installs missing `PyYAML`, `jsonschema`, and `huggingface_hub` packages and adds `src/` to `sys.path`. It runs `git` anonymously first with `GIT_TERMINAL_PROMPT=0` and reads `GITHUB_TOKEN` from Colab Secrets only as a fallback if `clone` or `fetch` fails. |
| **Cell 1** | Session parameters | Declares runtime knobs: `MODEL_SLUG`, `MODE` as `single` or `parallel`, `ENGINE` as `auto`, `llama.cpp`, or `strata`, `STRATA_VERSION` as `latest` or a tag like `v0.2.29`, `USE_DRIVE`, `ENABLE_ANALYTICS`, `LOG_STORAGE` as `drive` or `none`, `PREFER_LOCAL_SSD`, `LLAMA_RELEASE_TAG` as `cached_or_latest` or `latest`, `PORT` at `18080`, `PROXY_PORT` at `18081`, `MAX_INPUT_TOKENS` with `0` disabled, `MASK_API_KEY` at `True`, `ENABLE_CHAT_UI` at `True`, `ENABLE_VISION` at `True`, `ENABLE_CONTROL_VECTOR` at `True`, and `ENABLE_BACKEND_SAMPLING` at `True`. |
| **Cell 2** | Storage setup, detect GPU, and resolve profile | Conditionally mounts Google Drive only when `USE_DRIVE` is `True`, or when `ENABLE_ANALYTICS` is `True` and `LOG_STORAGE == "drive"`. Runs `detect_gpu_and_metrics()` using one `nvidia-smi` call with a `detect_gpu()` fallback, `resolve_profile()`, and `load_session_secrets()`. It passes the pre-parsed GPU dicts into `collect_hardware_profile()` and `collect_resource_snapshot()` before initializing `SessionLogManager`, or sets `log_mgr = None` when `ENABLE_ANALYTICS = False`. |
| **Cell 3** | Prepare binaries and GGUF model | Uses `ThreadPoolExecutor` with `4` workers, or `5` when a native `.strata` profile needs `ensure_strata_tokenizer()` concurrently. Resolves `llama-server` from Drive cache, the official Ubuntu CUDA 12.8 precompiled release, or a CMake source build. Resolves Strata from the installed binary, Drive cache, or upstream `install.sh`. Fetches `cloudflared` and pre-starts the Quick or Named tunnel, restores `nv-cache` when `USE_DRIVE and ENGINE == "llama.cpp"`, and calls `download_model_bundle_to_drive()` plus SSD staging. The bundle download fetches weights and sidecars concurrently and calls `HfApi.list_repo_files()` once per unique uncached repo. Re-running stops the earlier tunnel first and skips copying already-staged files. |
| **Cell 4** | Start the engine, keepalive proxy, and tunnel | Launches the selected engine on `127.0.0.1:18080` and `KeepaliveProxyServer` on `127.0.0.1:18081`, reuses the pre-started tunnel, polls `/health` plus authenticated `/v1/models`, verifies public tunnel auth with `401` unauthenticated and `200` with Bearer, and prints ready-to-paste `update_clients.py`, `pi`, Hermes, and DeepSeek Harness config snippets. Re-running stops the earlier proxy and engine first. |
| **Cell 5** | Watchdog keep-alive loop | Runs `SessionWatchdog` every `15 s` and restarts the engine with log rotation to `<server log>.restart-N.log`, `cloudflared`, or `KeepaliveProxyServer` if any exits. Records throttled `resource_sample` events every 30 s, syncs logs every 20 cycles, and calls `log_mgr.finalize(status="stopped")` on interrupt. |
| **Cell 6** | Download redacted reports and logs `.zip` | Optional on-demand export using `log_mgr.export_redacted_zip()` and `google.colab.files.download()`. Skipped with a notice when `ENABLE_ANALYTICS = False`. |
| **Cell 7** | Stop inference backend | Optional. `stop_server(server_proc)` stops `llama-server` or Strata using `strata launch --stop`, which targets a named launch by `--preset` rather than `--port`, and waits until exit with a kill after `30 s`. The proxy and tunnel stay up. Re-run Cell 4 to restart the backend. |

## Native engine web UIs when `ENABLE_CHAT_UI = False`

When `ENABLE_CHAT_UI = True`, the default, `KeepaliveProxyServer` intercepts `GET` and `HEAD` `/` and `/chat` to serve the single-file chat page in `src/colab_llm/web_ui.py`.

When `ENABLE_CHAT_UI = False`, `KeepaliveProxyServer` receives `chat_ui_html=None` and forwards `/` straight to the running engine:

- **`llama.cpp`.** `llama-server` ships a built-in SvelteKit web UI at `/`. Some upstream releases returned `401` on hashed static assets when `--api-key` was enabled.
- **`strata`.** Strata ships a built-in web UI at `/` with no external CDN. Strata checks `Origin` and `trusted_origins` on state-changing routes such as `/load` and `/unload`, so those actions may fail behind a non-`localhost` tunnel URL.

No live Colab session has verified either native UI through `cloudflared` and `KeepaliveProxyServer`. Both lack the proxy's `Content-Security-Policy`, `Referrer-Policy: no-referrer`, and `Cache-Control: no-store` headers.

## Related docs

- [Architecture](architecture.md)
- [Models and GPU profiles](models.md)
- [Client configuration](clients.md)
