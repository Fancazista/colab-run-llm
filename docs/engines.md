# Inference engines and notebook cells

`ENGINE` in Cell 1 selects the inference backend. Both engines share Hugging Face downloads, local SSD staging, the API key, the keepalive proxy, the Cloudflare tunnel, the watchdog, session logs, and client config snippets.

## Comparing `llama.cpp` and Strata

| `ENGINE` | Backend | Notes |
| :--- | :--- | :--- |
| `auto` (default) | `strata` when supported, else `llama-server` | Picks `strata` when the profile has a runnable `strata:` section for the detected GPU tier and mode; otherwise falls back to `llama.cpp`. |
| `llama.cpp` | `llama-server` | Works with every profile. Supports vision, control vectors, and runtime auto-tuning. |
| `strata` | [Strata](https://github.com/Niko1221/Strata), headless (`strata launch --no-tui`) | Installed with upstream `install.sh` into `~/.local`. A pinned `STRATA_VERSION` must match the installed version exactly and is cached on Drive as `bin/strata/<tag>.tar.gz`. |

On a T4 Free runtime with `ista-daslab/qwen4-35b-a3b-gsq-rco` (`IQ2_S`), Strata generated about 1.8x faster than `llama-server` (around 48 vs 26 tok/s output) in one session each. Its first launch spends several minutes preparing the model pack, and the first long prompt is slower while the expert cache warms up. Use `llama.cpp` for every other profile, for vision and control vectors, or when startup time matters most.

## How Strata runs (`src/colab_llm/strata_engine.py`)

- **Compatible profiles.** Only profiles whose files Strata can identify (see the **Engines** column in [models.md](models.md)): `qwen4-35b-a3b` pinned builds (Unsloth `UD-*` and ISTA-DASLab `GSQ-RCO-*`), `inkling-2-mini`, `qwen`, `coder`, and native `.strata` packs (such as `sc117/qwen4-35b-a3b-abliterated-strata`). Strata accepts a Qwen4 GGUF only as one of its pinned builds, matched by file name; any other maker's file (bartowski, abiray, etc.) ends in exit code 5 ("not a model size Strata knows"). `cvec-uncensored` profiles ignore their control vector under Strata (use `ENGINE = "llama.cpp"` when you need the control vector). Any incompatible profile stops Cell 2 with the list of compatible ones before downloading.
- **Model files.** Shards (plus an MTP file when the profile downloads one) are hardlinked into `/content/strata-model/<model_id>` and passed with `--model-path`. Strata does not need the `llama.cpp` MTP sidecar: for Qwen4 it builds its own drafter at install, and `--mtp auto` decides whether it runs. A GSQ-RCO repo publishes only shard 1, so its `ngram/` PLE table is linked under the missing shard-2 name. The `llama.cpp` `mmproj` is neither downloaded nor linked.
- **Aliases and storage.** The build is labeled `<owner>--<model>`, and `/v1/models` also lists the profile's `model_id` through `run-defaults.json` `aliases`. Strata never downloads the model. It writes its prepared pack to `/content/strata-data` (up to twice the shard size; SSD staging reserves the unwritten part, and Cell 4 warns when disk space is short). First-launch readiness timeout is `1800 s`.
- **Binary resolution and Drive cache.** `resolve_strata_binary()` checks the installed binary first (`_version_matches` extracts the first `X.Y.Z` so `0.2.29` never matches `0.2.2`), then restores a pinned tag from Drive `strata/<version>.tar.gz` through `_safe_extract_tar()` (blocking devices/FIFOs, POSIX absolute member names, traversal outside `home`, escaping hardlinks, and escaping relative symlinks while keeping POSIX absolute symlinks from `install.sh`; logging a warning with the exception type on failure), else runs upstream `install.sh` with `STRATA_FEED` set for pinned tags. `"latest"` is not cached on Drive.
- **Launch flags.** `--access local --port <PORT> --api-key-env STRATA_API_KEY --vision on|off --no-tui --yes --restart --output json`, so the key never appears on the command line and a re-run of Cell 4 replaces an earlier server. When `family` and `build` are both `None` and `model_dir` holds one `*.strata` file, that file is passed directly as `--model-path`. Old GPUs (`sm_XX < 75`, e.g. V100) and NVIDIA drivers older than 580 get `STRATA_CUDA=12`. Profile `sampling` defaults go to `~/.config/strata/run-defaults.json`.
- **Low-RAM runtimes (`< 32 GB`, e.g. T4 Free).** Adds `--set STRATA_RAM_KEEP_GIB=<5..8>` (`min(8, max(5, ceil(0.2 * system_ram_gb)))`) whenever `system_ram_gb` is set, and on `< 32 GB` adds `--set ple-io=mmap` for `qwen4-35b-a3b` / native `.strata` profiles with a PLE sidecar. For `qwen4-35b-a3b` and `deepseek41` GGUF packs (not native `.strata` packs or `inkling-2-mini`) it also adds `--set mmap-experts=on`. Settings already in the profile's `set` list win.
- **Liveness.** `strata launch` detaches. `StrataServer` verifies unauthenticated `GET /health` returns HTTP `200` with `"service": "strata"` and `"status": "ok"` (so an unrelated process on the port fails health checks), reads the detached `serve.server` PID from `runtime/launch-*.ready.json` (zero secrets), and treats the server as dead once `/health` stays unhealthy for `45 s`.
- **Logs.** Strata's own engine, setup, and server logs plus `/metrics` totals are copied into the run logs. See [telemetry.md](telemetry.md).
- **Not used with Strata.** Control vectors, `llama.cpp` autotune flags, and the CUDA JIT cache.

### `strata:` YAML section

Optional `family` and `build_prefix` name Strata's own build (`--family qwen4-35b-a3b --model GSQ-RCO-<quant>`). Then per tier and mode (a missing tier means unsupported on Strata):

- `quant`, `fallback_quant`
- `context` (total tokens shared by all slots; Strata receives `context / parallel` per slot because every Strata slot reserves the full `--context`)
- `kv` (`int8` / `q4_0` / `k8v4` / `fp16` / `fp8`)
- `parallel`
- `mtp` (`on` / `off` / `auto`)
- `tune` (`quick` / `thorough` / `skip`)
- `effort` (`off` / `low` / `high` / `xhigh`)
- `set` (extra `NAME=value` engine settings for `--set`)
- `estimated_vram_gb`

Strata flags and settings are documented offline in `.agents/skills/strata/`.

## Notebook cells (`notebooks/colab_serve.ipynb`)

The notebook has 8 cells (**Cell 0** through **Cell 6** in order, plus the optional **Cell 7**):

| Cell | Title | What it does |
| :--- | :--- | :--- |
| **Cell 0** | Bootstrap repository and dependencies | Shallow-clones `REPO_URL` at `REPO_BRANCH` (default `main`; on re-run fetches and checks out that branch) into `/content/colab-run-llm`, installs missing Python packages (`PyYAML`, `jsonschema`, `huggingface_hub`), and adds `src/` to `sys.path`. Runs `git` anonymously first with `GIT_TERMINAL_PROMPT=0` and only reads `GITHUB_TOKEN` from Colab Secrets as a fallback if `clone`/`fetch` fails. |
| **Cell 1** | Session parameters | Declares runtime knobs: `MODEL_SLUG`, `MODE` (`single` / `parallel`), `ENGINE` (`auto` / `llama.cpp` / `strata`), `STRATA_VERSION` (`latest` or a tag like `v0.2.29`), `USE_DRIVE`, `ENABLE_ANALYTICS`, `LOG_STORAGE` (`drive` / `none`), `PREFER_LOCAL_SSD`, `LLAMA_RELEASE_TAG` (`cached_or_latest` / `latest`), `PORT` (`18080`), `PROXY_PORT` (`18081`), `MAX_INPUT_TOKENS` (`0` = disabled), `MASK_API_KEY` (`True`), `ENABLE_VISION` (`True`), `ENABLE_CONTROL_VECTOR` (`True`), and `ENABLE_BACKEND_SAMPLING` (`True`). |
| **Cell 2** | Storage setup, detect GPU, and resolve profile | Conditionally mounts Google Drive only when `USE_DRIVE` is `True` or (`ENABLE_ANALYTICS` is `True` and `LOG_STORAGE == "drive"`). Runs `detect_gpu_and_metrics()` (single `nvidia-smi` call with `detect_gpu()` fallback), `resolve_profile()`, and `load_session_secrets()`, then passes the pre-parsed GPU dicts into `collect_hardware_profile()` and `collect_resource_snapshot()` before initializing `SessionLogManager` (or `log_mgr = None` when `ENABLE_ANALYTICS = False`). |
| **Cell 3** | Prepare binaries and GGUF model | Uses `ThreadPoolExecutor` (`4` workers, or `5` when a native `.strata` profile needs `ensure_strata_tokenizer()` concurrently) to resolve the engine (`llama-server`: Drive cache, then official Ubuntu CUDA 12.8 precompiled release, then CMake source build; Strata: installed binary, then Drive cache, then upstream `install.sh`), fetch `cloudflared` and pre-start the tunnel (Quick or Named), restore `nv-cache` when `USE_DRIVE and ENGINE == "llama.cpp"`, and call `download_model_bundle_to_drive()` plus SSD staging. The bundle download fetches weights and sidecars concurrently and calls `HfApi.list_repo_files()` once per unique uncached repo. Re-running stops the earlier tunnel first and skips copying already-staged files. |
| **Cell 4** | Start the engine, keepalive proxy, and tunnel | Launches the selected engine on `127.0.0.1:18080` and `KeepaliveProxyServer` on `127.0.0.1:18081`, reuses the pre-started tunnel, polls `/health` plus authenticated `/v1/models`, verifies public tunnel auth (`401` unauthenticated, `200` with Bearer), and prints ready-to-paste `update_clients.py`, `pi`, Hermes, and DeepSeek Harness config snippets. Re-running stops the earlier proxy and engine first. |
| **Cell 5** | Watchdog keep-alive loop | Runs `SessionWatchdog` every `15 s`, restarting the engine (with log rotation `<server log>.restart-N.log`), `cloudflared`, or `KeepaliveProxyServer` if any exits. Syncs logs every 20 cycles and calls `log_mgr.finalize(status="stopped")` on interrupt. |
| **Cell 6** | Download redacted reports and logs (`.zip`) | Optional on-demand export via `log_mgr.export_redacted_zip()` and `google.colab.files.download()`. Skipped with a notice when `ENABLE_ANALYTICS = False`. |
| **Cell 7** | Stop inference backend | Optional: `stop_server(server_proc)` stops `llama-server` or Strata (`strata launch --stop`, which targets a named launch via `--preset`, not `--port`) and waits until exit (killing after `30 s`). Proxy and tunnel stay up; re-run Cell 4 to restart the backend. |

## Native engine web UIs (`ENABLE_CHAT_UI = False`)

When `ENABLE_CHAT_UI = True` (default), `KeepaliveProxyServer` intercepts `GET` and `HEAD` `/` and `/chat` to serve the single-file chat page in `src/colab_llm/web_ui.py`.

When `ENABLE_CHAT_UI = False`, `KeepaliveProxyServer` receives `chat_ui_html=None` and forwards `/` straight to the running engine:

- **`llama.cpp`:** `llama-server` ships a built-in SvelteKit web UI at `/`. Some upstream releases returned `401` on hashed static assets when `--api-key` was enabled.
- **`strata`:** Strata ships a built-in web UI at `/` with no external CDN. Strata checks `Origin` and `trusted_origins` on state-changing routes such as `/load` and `/unload`, so those actions may fail behind a non-`localhost` tunnel URL.

Neither native UI has been verified through `cloudflared` and `KeepaliveProxyServer` in a live Colab session. Both lack the proxy's `Content-Security-Policy`, `Referrer-Policy: no-referrer`, and `Cache-Control: no-store` headers.

## Related docs

- [Architecture](architecture.md)
- [Models and GPU profiles](models.md)
- [Client configuration](clients.md)
