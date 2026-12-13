# colab-run-llm

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Fancazista/colab-run-llm/blob/main/notebooks/colab_serve.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

**Turn a Google Colab GPU into a private, OpenAI-compatible endpoint for 26B–35B GGUF models, served by `llama.cpp` or [Strata](https://github.com/Niko1221/Strata) behind a Cloudflare Quick Tunnel — with fast local-SSD startup, per-GPU YAML profiles, an SSE keepalive proxy, and redacted telemetry.**

[Architecture](#architecture--how-it-works) ·
[Notebook Cells](#notebook-structure-notebookscolab_serveipynb) ·
[Models & Profiles](#models--optimized-gpu-profiles) ·
[Quick Start & Setup](#quick-start--client-configuration) ·
[Telemetry](#telemetry-metrics--zero-overhead-mode) ·
[Repo Structure](#repository-structure--tech-stack) ·
[Tests](#local-development--testing) ·
[License](#license--third-party-notices)

`colab-run-llm` is a Colab notebook plus a small Python package. You pick a model and an engine, run the cells, and get an HTTPS URL and an API key to paste into an agentic coding client (`pi`, Hermes Agent, DeepSeek Harness, or any OpenAI-compatible SDK). It solves the practical failure modes of running heavy local LLMs on Colab:

- **Two inference engines, one setup:** `ENGINE = "llama.cpp"` (default, every profile) runs `llama-server`; `ENGINE = "strata"` runs the [Strata](https://github.com/Niko1221/Strata) engine headless for profiles that support it. Downloads, proxy, tunnel, watchdog, logs and client configs are shared, see [Inference Engines](#inference-engines-llamacpp-or-strata).
- **No `ECONNRESET` during long prefills:** a stdlib HTTP/SSE keepalive proxy flushes `200 text/event-stream` immediately and emits `: keepalive` comments every 15s so Cloudflare Quick Tunnel does not drop idle connections while the engine processes large prompts.
- **Fast cold startup:** downloads GGUF weights via `hf_xet` directly to Colab's local `/content` SSD (avoiding Google Drive FUSE bottlenecks), fetches the engine, `cloudflared`, and model shards in parallel, pre-starts `cloudflared` to hide DNS propagation, and skips warmup where it can.
- **VRAM-calibrated profiles:** detects the attached NVIDIA GPU via `nvidia-smi` and resolves a JSON-Schema-validated YAML profile for the exact GPU tier and concurrency mode (`single` or `parallel`).
- **Mandatory authentication & secret redaction:** every session is protected by a Bearer API key (from Colab Secrets or CSPRNG), passed to the engine only through its environment (`LLAMA_API_KEY` or `STRATA_API_KEY`), and redacted across all logs, summaries, and `.zip` exports.

---

## Architecture & How It Works

```text
+----------------------------------+
|  Client (pi / Hermes / OpenAI)   |
+----------------+-----------------+
                 | HTTPS + Authorization: Bearer <API_KEY>
                 v
+----------------------------------+
|   Cloudflare Quick Tunnel        |
|   https://<slug>.trycloudflare   |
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

### Key Architectural Decisions

- **Keepalive SSE Proxy (`src/colab_llm/proxy.py`):**
  - On streaming `POST /v1/chat/completions` and `POST /v1/completions` requests, the proxy validates the Bearer token, starts the upstream request to `llama-server` on a background thread, and immediately sends `HTTP/1.1 200` with `Content-Type: text/event-stream`, `Cache-Control: no-cache`, `X-Accel-Buffering: no`, and `Connection: close`.
  - If `llama-server` is still in prefill after `15s` (`keepalive_interval_s=15.0`), the proxy writes `: keepalive\n\n` to keep the Cloudflare tunnel alive.
  - **Immediate abort propagation:** if the client disconnects during token streaming or long prefill (detected via write error or lightweight socket EOF polling), the proxy immediately shuts down and closes the upstream TCP connection (`SHUT_RDWR` + `close()`) so `llama-server` cancels the active slot task instead of continuing generation.
  - **Zero-overhead fast path:** when `ENABLE_ANALYTICS = False`, `on_request_metrics` is `None` and `inject_include_usage` is `False`; the proxy skips JSON body parsing, `stream_options.include_usage` injection, and line-by-line SSE inspection, forwarding raw upstream bytes directly (while preserving immediate abort propagation).
  - Optional `MAX_INPUT_TOKENS` guard rejects oversized prompts (`len(body) // 4 > max_input_tokens`) with HTTP `413` before hitting `llama-server`.
- **Fast Startup (`src/colab_llm/storage.py`, `src/colab_llm/binaries.py`, `notebooks/colab_serve.ipynb`):**
  - `storage.py` enables `HF_XET_HIGH_PERFORMANCE=1` for fast Hugging Face downloads, resolves single or multi-shard GGUF files (`-00001-of-0000N.gguf`) with automatic fallback quantizations, and skips Drive staging when `USE_DRIVE = False` (serving directly from `/content`).
  - Cell 3 runs a 3-worker `ThreadPoolExecutor` to fetch `llama-server`, fetch + pre-start `cloudflared`, and download/stage GGUF shards concurrently. Pre-starting `cloudflared` in Cell 3 masks `trycloudflare.com` DNS propagation behind model download and load time.
  - `server.py` passes `--no-warmup` on prebuilt native-SASS GPUs (`sm_86`, `sm_89`) and automatically enables `llama-server` warmup on PTX-JIT architectures (`sm_75` T4, `sm_80` A100, `sm_90` H100), while persisting CUDA JIT cubins via `CUDA_CACHE_PATH` (`<drive_root>/nv-cache` whenever Google Drive is mounted, else `/content/nv-cache`). Uses `--load-mode dio` automatically on local SSD when `-ot` / `--override-tensor` is present without `--ple`, and falls back to `--load-mode none` when serving directly from Google Drive FUSE.
- **Secrets & Security (`src/colab_llm/secrets_mgr.py`, `src/colab_llm/logging_mgr.py`):**
  - `load_session_secrets()` checks Colab Secrets (`LLM_API_KEY`, `HF_TOKEN`), falls back to the `LLM_API_KEY` environment variable, and otherwise generates a 256-bit ephemeral key via `secrets.token_urlsafe(32)`.
  - `LLAMA_API_KEY` is injected exclusively through the subprocess environment (never on the command line).
  - `redact_text()` strips explicit session secrets plus defensive patterns (`Authorization: Bearer|Basic ...`, `LLAMA_API_KEY=...`, `github_pat_...`, `ghp_...`, `hf_...`) before writing logs, `run_summary.json`, `runs_index.jsonl`, or `.zip` exports.
- **Runtime Auto-Tuning (`src/colab_llm/autotune.py`, `src/colab_llm/server.py`):**
  - Dynamically computes `--lazy-mode` (`off` when `available_ram_gb >= ple_size_gb + 6.0`, else `on`), `--load-mode` (`none` for Drive FUSE or CPU offload without lazy-mode, `mmap` when `lazy-mode=on`), proportional `--cache-ram` (`0` on `<20 GB` RAM, `4096`/`8192`/`16384` MiB on High-RAM), `--cache-reuse 256` (in-VRAM KV shifting across both Free and High-RAM tiers), `-t`/`-tb` from `physical_cores`, `-b`/`-ub` and 80GB `--moe-cache-mib 2048` from `vram_mb`, `use_warmup` on PTX-JIT GPUs (with fast local `/content/nv-cache` + Drive copy-in/copy-out sync), and draftless speculative decoding (`--spec-type ngram-mod`, automatically using `24/32/64` on MoE profiles when no MTP draft is active). Explicit `profile.extra_flags` always take precedence. `run_summary.json` `resource_snapshots` also expose Linux page cache (`cached_gb`) and `llama-server` RSS (`server_rss_gb`).
  - `detect_gpu()` queries `nvidia-smi` and maps the GPU to one of 6 tiers: `t4_16gb`, `v100_16gb`, `l4_24gb`, `a100_40gb`, `a100_80gb`, `h100_80gb` (plus its CUDA compute capability `sm_XX` for binary caching/CMake fallback).
  - `resolve_profile()` validates `profiles/<owner>/<model>.yaml` against `profiles/schema.json` (enforcing `<owner>/<model>` namespacing and `model_id == model_slug`) and rejects unsupported GPU/mode combinations with an explicit reason. All profiles use symmetric KV cache types (`q8_0/q8_0`, `q4_0/q4_0`, or `f16/f16`) to keep native FlashAttention vector kernels active without F16 fallback, and 80GB hybrid MoE profiles use `--moe-cache-mib` + `-b 4096 -ub 1024`.
  - `build_llama_server_cmd()` / `start_llama_server()` support `enable_vision=False` to omit `--mmproj` on text/coding workloads (reclaiming ~0.8–1.5 GB RAM on 12.7 GB Free T4), automatically append `--kv-unified` whenever `parallel > 1`, and forward the profile's `sampling` defaults (`--temp`, `--top-p`, `--top-k`, `--min-p`) unless overridden in `extra_flags`; per-request sampling parameters sent by clients always take precedence over server CLI defaults.

---

## Notebook Structure (`notebooks/colab_serve.ipynb`)

The notebook is organized into 8 cells (**Cell 0** through **Cell 6** in order, plus the optional **Cell 7**):

| Cell | Title | What It Does |
| :--- | :--- | :--- |
| **Cell 0** | Bootstrap Repository & Dependencies | Shallow-clones `REPO_URL` at branch `REPO_BRANCH` (default `main`; on re-run it fetches that branch and checks it out) into `/content/colab-run-llm`, installs missing Python packages (`PyYAML`, `jsonschema`, `huggingface_hub`), and adds `src/` to `sys.path`. Optionally reads `GITHUB_TOKEN` from Colab Secrets for private forks. |
| **Cell 1** | Session Parameters | Declares all runtime knobs: `MODEL_SLUG`, `MODE` (`single` / `parallel`), `ENGINE` (`llama.cpp` / `strata`, see [Inference Engines](#inference-engines-llamacpp-or-strata)), `STRATA_VERSION` (`latest` or a tag like `v0.2.29`), `USE_DRIVE`, `ENABLE_ANALYTICS`, `LOG_STORAGE` (`drive` / `none`), `PREFER_LOCAL_SSD`, `LLAMA_RELEASE_TAG` (`cached_or_latest` / `latest`), `PORT` (`18080`), `PROXY_PORT` (`18081`), `MAX_INPUT_TOKENS` (`0` = disabled), `MASK_API_KEY` (`True`), `ENABLE_VISION` (`True`; set `False` to skip `mmproj` download/load on text/coding workloads), `ENABLE_CONTROL_VECTOR` (`True`; set `False` to skip control vector download/load), and `ENABLE_BACKEND_SAMPLING` (`True`; `--backend-sampling` GPU sampling, auto-falls back to CPU when unsupported). |
| **Cell 2** | Storage Setup, Detect GPU & Resolve Profile | Conditionally mounts Google Drive **only** when `USE_DRIVE` is `True` or (`ENABLE_ANALYTICS` is `True` and `LOG_STORAGE == "drive"`). Runs `detect_gpu()`, `resolve_profile()`, and `load_session_secrets()`, then initializes `SessionLogManager` (or sets `log_mgr = None` when `ENABLE_ANALYTICS = False`). |
| **Cell 3** | Prepare Binaries & GGUF Model | Uses `ThreadPoolExecutor(max_workers=3)` to resolve the engine (`llama-server`: Drive cache -> official Ubuntu CUDA 12.8 precompiled release -> CMake source build; Strata: installed binary -> Drive cache -> upstream `install.sh`), fetch `cloudflared` and pre-start the Quick Tunnel, and download/stage GGUF shards. A re-run stops the earlier tunnel first and does not copy already-staged files again. |
| **Cell 4** | Start the Engine, Keepalive Proxy & Tunnel | Launches the selected engine on `127.0.0.1:18080` and `KeepaliveProxyServer` on `127.0.0.1:18081`, reuses the pre-started tunnel, polls `/health` + authenticated `/v1/models`, verifies public tunnel auth (`401` unauthenticated, `200` with Bearer), and prints ready-to-paste `update_clients.py`, `pi`, `Hermes` and DeepSeek Harness config snippets. A re-run stops the earlier proxy and engine and waits for them to exit before reusing their ports. |
| **Cell 5** | Watchdog Keep-Alive Loop | Runs `SessionWatchdog` every 15s, independently restarting the engine (with log rotation `<server log>.restart-N.log`), `cloudflared`, or `KeepaliveProxyServer` if any process exits. Syncs logs periodically (every 20 cycles) and runs `log_mgr.finalize(status="stopped")` on interrupt; restarted processes are handed back to the notebook so Cell 7 and re-runs stop the live ones. |
| **Cell 6** | Download Redacted Reports & Logs (`.zip`) | Optional on-demand export via `log_mgr.export_redacted_zip()` and `google.colab.files.download()`. Automatically skipped with a notice when `ENABLE_ANALYTICS = False`. |
| **Cell 7** | Stop Inference Backend | Optional: `stop_server(server_proc)` stops `llama-server` or the Strata server (`strata launch --stop`) and waits until it has exited (killing it after 30 s). Proxy and tunnel stay up; re-run Cell 4 to start the backend again. |

### Inference Engines (`llama.cpp` or Strata)

`ENGINE` in Cell 1 selects the backend. Everything else is shared: Hugging Face downloads, local SSD staging, the API key, the keepalive proxy, the Cloudflare tunnel, the watchdog, session logs and the client snippets.

| `ENGINE` | Backend | Notes |
| :--- | :--- | :--- |
| `llama.cpp` (default) | `llama-server` | Works with every profile. |
| `strata` | [Strata](https://github.com/Niko1221/Strata), headless (`strata launch --no-tui`) | Installed with the upstream `install.sh` into `~/.local`. A pinned `STRATA_VERSION` must match the installed version exactly and is cached on Drive as `bin/strata/<tag>.tar.gz`. |

**Which one to pick:** on a T4 Free runtime with `ista-daslab/qwen4-35b-a3b-gsq-rco` (IQ2_S), Strata generated about 1.8× faster than `llama-server` (≈48 vs ≈26 tok/s output) in one session each. The trade-off: its first launch prepares the model for several minutes, and the first long prompt is slower while the expert cache warms up. Use `llama.cpp` for every other profile, for vision and control vectors, or when startup time matters most.

How the Strata backend runs (`src/colab_llm/strata_engine.py`):

- **Compatible profiles:** only profiles whose files Strata can identify (see the **Engines** column in [Included Models](#models--optimized-gpu-profiles)). Strata takes a Qwen4 GGUF only as one of its pinned builds, found by file name: Unsloth `UD-*` or ISTA-DASLab `GSQ-RCO-*`. A Qwen4 quant from any other maker (bartowski, abiray, ...) ends in exit code 5, "not a model size Strata knows", so those profiles stay `llama.cpp` only, even when they carry a `strata:` section. Any other profile stops Cell 2 with the list of compatible ones, before downloading.
- **Model files:** the shards (plus an MTP file, when the profile downloads one) are hardlinked into `/content/strata-model/<model_id>` and passed with `--model-path`. Strata does not need the llama.cpp MTP sidecar: for Qwen4 it builds its own drafter at install, and `--mtp auto` decides whether it runs. A GSQ-RCO repo publishes only shard 1, so its `ngram/` PLE table is linked under the missing shard-2 name; the llama.cpp `mmproj` is neither downloaded nor linked (Strata reads pictures with its own reader). The build is labelled `<owner>--<model>` and `/v1/models` also lists the profile's `model_id` through `run-defaults.json` `aliases`. Strata never downloads the model. It writes its prepared pack to `/content/strata-data` (up to twice the shard size; staging to the SSD reserves the part not written yet, and Cell 4 warns when the disk is short), and the first launch can take several minutes, so the readiness timeout is 1800 s.
- **Launch:** `--access local --port <PORT> --api-key-env STRATA_API_KEY --no-tui --yes --restart`, so the key never appears on the command line and a re-run of Cell 4 replaces an earlier server. Old cards (V100) and NVIDIA drivers older than 580 get `STRATA_CUDA=12`. Profile `sampling` defaults go to `~/.config/strata/run-defaults.json`.
- **Low-RAM runtimes (< 32 GB, e.g. T4 Free):** the launch adds `--set STRATA_RAM_KEEP_GIB=<5..8>` (20% of RAM left free), `--set ple-io=mmap` and `--set mmap-experts=on`, so experts are read through the page cache instead of a 9 GiB RAM arena that would get the process OOM-killed. Settings already in the profile's `set` list win.
- **Liveness:** `strata launch` detaches. The watchdog therefore treats the server as dead only after its port has stayed closed for 45 s, then re-runs the same command.
- **Logs:** Strata's own engine, setup and server logs and its `/metrics` totals are copied into the run logs, see [Telemetry](#telemetry-metrics--zero-overhead-mode).
- **Not used with Strata:** control vectors, the llama.cpp autotune flags and the CUDA JIT cache.

`strata:` section schema: optional `family` and `build_prefix` name Strata's own build (`--family qwen4-35b-a3b --model GSQ-RCO-<quant>`), so Strata takes the files from the folder by the names its catalog pins; then per tier and mode, like `tiers:` (a missing tier means "not supported on Strata"): `quant`, `fallback_quant`, `context` (total tokens shared by all slots; Strata gets `context / parallel` per slot, because every Strata slot reserves the whole `--context`), `kv` (`int8`/`q4_0`/`k8v4`/`fp16`/`fp8`), `parallel`, `mtp` (`on`/`off`/`auto`), `tune` (`quick`/`thorough`/`skip`), `effort` (`off`/`low`/`high`/`xhigh`), `set` (extra `NAME=value` engine settings for `--set`), `estimated_vram_gb`. Strata flags and settings are documented offline in `.agents/skills/strata/`.

---

## Models & Optimized GPU Profiles

All profiles live under `profiles/<owner>/<model>.yaml` (namespaced by **Hugging Face repo owner** to prevent collisions across quantizers/maintainers of the same base model) and are validated against `profiles/schema.json` across 6 GPU tiers (`t4_16gb`, `v100_16gb`, `l4_24gb`, `a100_40gb`, `a100_80gb`, `h100_80gb`) and 2 modes (`single`, `parallel`).

<!-- PROFILES_TABLE_START -->
### Included Models (19)

| Model Slug (`<owner>/<model>`) | Variant | Arch | Engines | Tier Support | Vision | Control Vector | Hugging Face Repo | Sampling (`temp / top_p / top_k / min_p`) |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :--- | :--- |
| `abiray/qwen4-35b-a3b-uncensored-i1` | `abliterated` | **MOE** | `llama.cpp` | All 6 tiers (`t4_16gb` → `h100_80gb`) | Yes (`mmproj-F16.gguf`) | No | [`Abiray/Qwen4-35B-A3B-Uncensored-abliterated-i1-GGUF`](https://huggingface.co/Abiray/Qwen4-35B-A3B-Uncensored-abliterated-i1-GGUF) | `0.7 / 0.95 / 20 / 0.0` |
| `alesha-pro/qwen4-35b-a3b-gsq-rco-uncensored` | `cvec-uncensored` | **MOE** | `llama.cpp` | All 6 tiers (`t4_16gb` → `h100_80gb`) | Yes (`mmproj-F16.gguf`) | Yes (`qwen4-35b-a3b-cvec-nht.gguf`, `scale=1.0`, `L1-39`) | [`alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF`](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF) | `0.7 / 0.95 / 20 / 0.0` |
| `atomicchat/qwen4-35b-a3b-uncensored` | `abliterated` | **MOE** | `llama.cpp` | All 6 tiers (`t4_16gb` → `h100_80gb`) | Yes (`mmproj-Qwen4-35B-A3B-F16.gguf`) | No | [`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) | `0.7 / 0.95 / 20 / 0.0` |
| `bartowski/openuncensored-qwen4-35b-a3b` | `abliterated` | **MOE** | `llama.cpp` | All 6 tiers (`t4_16gb` → `h100_80gb`) | Yes (`mmproj-OpenUncensored_Qwen4-35B-A3B-Uncensored-f16.gguf`) | No | [`bartowski/OpenUncensored_Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/bartowski/OpenUncensored_Qwen4-35B-A3B-Uncensored-GGUF) | `0.7 / 0.95 / 20 / 0.0` |
| `davidau/glm-4.7-flash-heretic-neo-code` | `heretic` | **MOE** | `llama.cpp` | All 6 tiers (`t4_16gb` → `h100_80gb`) | No | No | [`DavidAU/GLM-4.7-Flash-Uncensored-Heretic-NEO-CODE-Imatrix-MAX-GGUF`](https://huggingface.co/DavidAU/GLM-4.7-Flash-Uncensored-Heretic-NEO-CODE-Imatrix-MAX-GGUF) | `0.7 / 0.95 / 40 / 0.01` |
| `davidau/inkling-2-mini-26b` | `heretic` | **MOE** | `llama.cpp`, `strata` | All 6 tiers (`t4_16gb` → `h100_80gb`) | No | No | [`DavidAU/Inkling-2-Mini-26B-Heretic-Uncensored-Turbo-Brilliance-50X-V2-AGI-NEO-GGUF`](https://huggingface.co/DavidAU/Inkling-2-Mini-26B-Heretic-Uncensored-Turbo-Brilliance-50X-V2-AGI-NEO-GGUF) | `0.6 / 0.95 / 20 / 0.05` |
| `davidau/qwen3.8-27b-coder-mtp` | `heretic` | **DENSE** | `llama.cpp` | All 6 tiers (`t4_16gb` → `h100_80gb`) | Yes (`mmproj-F16.gguf`) | No | [`DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NEO-CODER-MAX-MTP-GGUF`](https://huggingface.co/DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NEO-CODER-MAX-MTP-GGUF) | `0.4 / 0.9 / 20 / 0.05` |
| `davidau/qwen4-35b-a3b-turbo-brilliance-200x` | `finetune` | **MOE** | `llama.cpp` | All 6 tiers (`t4_16gb` → `h100_80gb`) | Yes (`mmproj-F16.gguf`) | No | [`DavidAU/Qwen4-35B-A3B-Turbo-Brilliance-200x-INST-REASON-AI-AGI-NEO-GGUF`](https://huggingface.co/DavidAU/Qwen4-35B-A3B-Turbo-Brilliance-200x-INST-REASON-AI-AGI-NEO-GGUF) | `0.7 / 0.95 / 64 / 0.05` |
| `dealignai/qwen4-35b-a3b-uncensored` | `abliterated` | **MOE** | `llama.cpp` | All 6 tiers (`t4_16gb` → `h100_80gb`) | Yes (`mmproj-F16.gguf`) | No | [`dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF`](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF) | `0.7 / 0.95 / 20 / 0.0` |
| `huihui-ai/deepseek-v4-flash-vision-abliterated` | `abliterated` | **MOE** | `llama.cpp` | `a100_80gb`, `h100_80gb` | Yes (`mmproj-model-bf16.gguf`) | No | [`huihui-ai/Huihui-DeepSeek-V4-Flash-Vision-Exp-abliterated-GGUF`](https://huggingface.co/huihui-ai/Huihui-DeepSeek-V4-Flash-Vision-Exp-abliterated-GGUF) | `0.7 / 0.95 / 40 / 0.01` |
| `huihui-ai/glm-5.3-flash-abliterated` | `abliterated` | **MOE** | `llama.cpp` | `a100_80gb`, `h100_80gb` | Yes (`mmproj-model-bf16.gguf`) | No | [`huihui-ai/Huihui-GLM-5.3-Flash-abliterated-GGUF`](https://huggingface.co/huihui-ai/Huihui-GLM-5.3-Flash-abliterated-GGUF) | `0.7 / 0.95 / 40 / 0.01` |
| `ista-daslab/qwen4-35b-a3b-gsq-rco` | `base` | **MOE** | `llama.cpp`, `strata` | All 6 tiers (`t4_16gb` → `h100_80gb`) | Yes (`mmproj-F16.gguf`) | No | [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | `0.7 / 0.95 / 20 / 0.0` |
| `mradermacher/deepseek-v4-pro-qwen3.5-9b-heretic` | `heretic` | **DENSE** | `llama.cpp` | All 6 tiers (`t4_16gb` → `h100_80gb`) | Yes (`mmproj-Q8_0.gguf`) | No | [`mradermacher/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-GGUF`](https://huggingface.co/mradermacher/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-GGUF) | `0.7 / 0.9 / 40 / 0.02` |
| `openuncensored/qwen4-35b-a3b` | `abliterated` | **MOE** | `llama.cpp` | All 6 tiers (`t4_16gb` → `h100_80gb`) | Yes (`mmproj-F16.gguf`) | No | [`OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF) | `0.7 / 0.95 / 20 / 0.0` |
| `oracomputing/qwen4-35b-a3b-ora` | `base` | **MOE** | `llama.cpp` | All 6 tiers (`t4_16gb` → `h100_80gb`) | Yes (`mmproj-Qwen4-35B-A3B-BF16.gguf`) | No | [`oracomputing/Qwen4-35B-A3B-Ora-GGUF`](https://huggingface.co/oracomputing/Qwen4-35B-A3B-Ora-GGUF) | `1.0 / 0.95 / 20 / 0.0` |
| `orcarouter/qwen4-35b-a3b` | `abliterated` | **MOE** | `llama.cpp` | All 6 tiers (`t4_16gb` → `h100_80gb`) | Yes (`mmproj-Qwen4-35B-A3B-Q8_0.gguf`) | No | [`orcarouter/Qwen4-35B-A3B-abliterated-GGUF`](https://huggingface.co/orcarouter/Qwen4-35B-A3B-abliterated-GGUF) | `0.6 / 0.95 / 20 / 0.0` |
| `sc117/qwen4-35b-a3b-abliterated-strata` | `abliterated` | **MOE** | `strata` | All 6 tiers (`t4_16gb` → `h100_80gb`) | No | No | [`SC117/Qwen4-35B-A3B-abliterated-Strata`](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-Strata) | `0.7 / 0.95 / 20 / 0.0` |
| `unsloth/medgemma-2-26b-a4b-it` | `base` | **MOE** | `llama.cpp` | All 6 tiers (`t4_16gb` → `h100_80gb`) | Yes (`mmproj-F16.gguf`) | No | [`unsloth/medgemma-2-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/medgemma-2-26B-A4B-it-GGUF) | `1.0 / 0.95 / 64 / 0.0` |
| `unsloth/medgemma-2-e4b-it` | `base` | **DENSE** | `llama.cpp` | All 6 tiers (`t4_16gb` → `h100_80gb`) | Yes (`mmproj-F16.gguf`) | No | [`unsloth/medgemma-2-E4B-it-GGUF`](https://huggingface.co/unsloth/medgemma-2-E4B-it-GGUF) | `1.0 / 0.95 / 64 / 0.0` |

### Key Tier Configurations (`single` / `parallel`)

> `v100_16gb` mirrors `t4_16gb` with `flash_attn: auto`, and `h100_80gb` mirrors `a100_80gb`.

| Model (`<owner>/<model>`) | `t4_16gb` (16 GB) | `l4_24gb` (24 GB) | `a100_40gb` (40 GB) | `a100_80gb` (80 GB) |
| :--- | :--- | :--- | :--- | :--- |
| **`abiray/qwen4-35b-a3b-uncensored-i1`** | **S:** `IQ3_M`, 128k, `q8_0` KV, `--n-cpu-moe 12`, ~13.0 GB<br>**P (2):** `IQ3_M`, 128k, `q4_0` KV, `--n-cpu-moe 13`, ~12.4 GB | **S:** `IQ4_XS`, 128k, `q8_0` KV, full GPU, MTP, ~20.4 GB<br>**P (2):** `IQ4_XS`, 128k, `q4_0` KV, full GPU, MTP, ~19.9 GB | **S:** `Q6_K`, 512k, `q8_0` KV, full GPU, MTP, ~34.9 GB<br>**P (3):** `Q6_K`, 512k, `q8_0` KV, full GPU, MTP, ~35.2 GB | **S:** `Q6_K`, 1M, `f16` KV, full GPU, MTP, ~50.4 GB<br>**P (4):** `Q6_K`, 1M, `q8_0` KV, full GPU, MTP, ~41.5 GB |
| **`alesha-pro/qwen4-35b-a3b-gsq-rco-uncensored`** | **S:** `IQ3_XXS`, 128k, `q8_0` KV, `--n-cpu-moe 12`, ~12.9 GB<br>**P (2):** `IQ3_XXS`, 128k, `q4_0` KV, `--n-cpu-moe 13`, ~12.2 GB | **S:** `IQ3_XXS`, 256k, `q8_0` KV, full GPU, MTP, ~18.3 GB<br>**P (2):** `IQ3_XXS`, 256k, `q8_0` KV, full GPU, MTP, ~18.4 GB | **S:** `IQ3_XXS`, 1M, `q8_0` KV, full GPU, MTP, ~27.5 GB<br>**P (4):** `IQ3_XXS`, 1M, `q8_0` KV, full GPU, MTP, ~27.8 GB | **S:** `IQ3_XXS`, 1M, `f16` KV, full GPU, MTP, ~37.6 GB<br>**P (4):** `IQ3_XXS`, 1M, `f16` KV, full GPU, MTP, ~38.0 GB |
| **`atomicchat/qwen4-35b-a3b-uncensored`** | **S:** `AD-IQ3_S`, 64k, `q8_0` KV, `--n-cpu-moe 20`, ~12.3 GB<br>**P (2):** `AD-IQ3_S`, 64k, `q8_0` KV, `--n-cpu-moe 21`, ~12.4 GB | **S:** `AD-IQ3_S`, 128k, `q8_0` KV, full GPU, MTP, ~20.4 GB<br>**P (2):** `AD-IQ3_S`, 128k, `q4_0` KV, full GPU, MTP, ~20.0 GB | **S:** `AD-Q4_K_M`, 1M, `q8_0` KV, full GPU, MTP, ~35.5 GB<br>**P (3):** `AD-Q4_K_M`, 1M, `q8_0` KV, full GPU, MTP, ~36.0 GB | **S:** `AD-Q4_K_M`, 1M, `f16` KV, full GPU, MTP, ~45.9 GB<br>**P (4):** `AD-Q4_K_M`, 1M, `f16` KV, full GPU, MTP, ~46.4 GB |
| **`bartowski/openuncensored-qwen4-35b-a3b`** | **S:** `IQ2_XS`, 128k, `q4_0` KV, full GPU, MTP, ~12.5 GB<br>**P (2):** `IQ2_XS`, 128k, `q4_0` KV, full GPU, MTP, ~12.7 GB | **S:** `IQ3_XS`, 256k, `q8_0` KV, full GPU, MTP, ~19.7 GB<br>**P (2):** `IQ3_XS`, 256k, `q8_0` KV, full GPU, MTP, ~19.9 GB | **S:** `Q6_K`, 512k, `q8_0` KV, full GPU, MTP, ~37.0 GB<br>**P (3):** `Q6_K`, 256k, `q8_0` KV, full GPU, MTP, ~34.6 GB | **S:** `Q8_0`, 1M, `f16` KV, full GPU, MTP, ~58.7 GB<br>**P (4):** `Q8_0`, 1M, `q8_0` KV, full GPU, MTP, ~49.8 GB |
| **`davidau/glm-4.7-flash-heretic-neo-code`** | **S:** `IQ3_M`, 32k, `q8_0` KV, `--n-cpu-moe 8`, ~12.8 GB<br>**P (2):** `IQ2_M`, 32k, `q8_0` KV, full GPU, ~12.1 GB | **S:** `Q4_K_M`, 64k, `q8_0` KV, full GPU, ~20.2 GB<br>**P (2):** `IQ4_NL`, 64k, `q8_0` KV, full GPU, ~19.6 GB | **S:** `Q8_0`, 198k, `q8_0` KV, full GPU, ~37.0 GB<br>**P (2):** `Q8_0`, 198k, `q8_0` KV, full GPU, ~37.0 GB | **S:** `Q8_0`, 198k, `f16` KV, full GPU, ~42.0 GB<br>**P (4):** `Q8_0`, 198k, `q8_0` KV, full GPU, ~38.0 GB |
| **`davidau/inkling-2-mini-26b`** | **S:** `Q4_K_M`, 64k, `q8_0` KV, `--n-cpu-moe 6`, ~12.8 GB<br>**P (2):** `IQ4_XS`, 64k, `q8_0` KV, `--n-cpu-moe 4`, ~12.6 GB | **S:** `Q5_K_M`, 128k, `q8_0` KV, full GPU, ~20.5 GB<br>**P (2):** `Q4_K_M`, 128k, `q8_0` KV, full GPU, ~18.5 GB | **S:** `Q8_0`, 512k, `q8_0` KV, full GPU, ~31.0 GB<br>**P (3):** `Q8_0`, 512k, `q8_0` KV, full GPU, ~31.3 GB | **S:** `Q8_0`, 512k, `f16` KV, full GPU, ~41.0 GB<br>**P (4):** `Q8_0`, 512k, `f16` KV, full GPU, ~42.0 GB |
| **`davidau/qwen3.8-27b-coder-mtp`** | **S:** `IQ3_M`, 32k, `q4_0` KV, `ngl=52`, ~12.8 GB<br>**P:** *Unsupported* | **S:** `Q4_K_M`, 96k, `q4_0` KV, full GPU, MTP, ~20.2 GB<br>**P (2):** `IQ4_XS`, 128k, `q4_0` KV, full GPU, MTP, ~19.5 GB | **S:** `Q8_0`, 128k, `q8_0` KV, full GPU, MTP, ~34.0 GB<br>**P (2):** `Q6_K`, 256k, `q8_0` KV, full GPU, MTP, ~33.0 GB | **S:** `Q8_0`, 256k, `q8_0` KV, full GPU, MTP, ~39.5 GB<br>**P (4):** `Q8_0`, 256k, `q8_0` KV, full GPU, MTP, ~46.0 GB |
| **`davidau/qwen4-35b-a3b-turbo-brilliance-200x`** | **S:** `IQ2_S`, 128k, `q8_0` KV, `--n-cpu-moe 4`, MTP, ~13.0 GB<br>**P (2):** `IQ2_S`, 128k, `q4_0` KV, `--n-cpu-moe 5`, MTP, ~12.7 GB | **S:** `IQ3_XXS`, 256k, `q8_0` KV, full GPU, MTP, ~18.3 GB<br>**P (2):** `IQ3_XXS`, 256k, `q8_0` KV, full GPU, MTP, ~18.4 GB | **S:** `Q4_K_M`, 1M, `q8_0` KV, full GPU, MTP, ~33.5 GB<br>**P (4):** `Q4_K_M`, 1M, `q8_0` KV, full GPU, MTP, ~34.0 GB | **S:** `Q4_K_M`, 1M, `f16` KV, full GPU, MTP, ~43.6 GB<br>**P (4):** `Q4_K_M`, 1M, `f16` KV, full GPU, MTP, ~44.0 GB |
| **`dealignai/qwen4-35b-a3b-uncensored`** | **S:** `IQ2_XXS`, 128k, `q4_0` KV, full GPU, MTP, ~12.6 GB<br>**P (2):** `IQ2_XXS`, 128k, `q4_0` KV, full GPU, MTP, ~12.8 GB | **S:** `Q4_K_M`, 128k, `q8_0` KV, `--n-cpu-moe 7`, MTP, ~20.4 GB<br>**P (2):** `Q4_K_M`, 128k, `q4_0` KV, `--n-cpu-moe 7`, MTP, ~20.0 GB | **S:** `Q6_K`, 512k, `q8_0` KV, full GPU, MTP, ~37.0 GB<br>**P (3):** `Q6_K`, 256k, `q8_0` KV, full GPU, MTP, ~34.6 GB | **S:** `Q8_0`, 1M, `f16` KV, full GPU, MTP, ~60.0 GB<br>**P (4):** `Q8_0`, 1M, `f16` KV, full GPU, MTP, ~60.5 GB |
| **`huihui-ai/deepseek-v4-flash-vision-abliterated`** | *Unsupported* | *Unsupported* | *Unsupported* | **S:** `Q3_K`, 64k, `q8_0` KV, `--n-cpu-moe 20`, ~75.7 GB<br>**P:** *Unsupported* |
| **`huihui-ai/glm-5.3-flash-abliterated`** | *Unsupported* | *Unsupported* | *Unsupported* | **S:** `UD-IQ1_S`, 64k, `q8_0` KV, `--n-cpu-moe 10`, ~76.5 GB<br>**P:** *Unsupported* |
| **`ista-daslab/qwen4-35b-a3b-gsq-rco`** | **S:** `IQ2_S`, 128k, `q8_0` KV, full GPU, ~12.5 GB<br>**P (2):** `IQ2_S`, 128k, `q4_0` KV, `--n-cpu-moe 6`, ~12.6 GB | **S:** `IQ3_XXS`, 256k, `q8_0` KV, full GPU, MTP, ~19.3 GB<br>**P (2):** `IQ3_XXS`, 256k, `q8_0` KV, full GPU, MTP, ~19.8 GB | **S:** `IQ3_S`, 1M, `q8_0` KV, full GPU, MTP, ~29.9 GB<br>**P (3):** `IQ3_S`, 1M, `q8_0` KV, full GPU, MTP, ~30.6 GB | **S:** `IQ3_S`, 1M, `f16` KV, full GPU, MTP, ~52.0 GB<br>**P (4):** `IQ3_S`, 1M, `q8_0` KV, full GPU, MTP, ~48.0 GB |
| **`mradermacher/deepseek-v4-pro-qwen3.5-9b-heretic`** | **S:** `Q8_0`, 256k, `q8_0` KV, full GPU, ~13.0 GB<br>**P (2):** `Q8_0`, 128k, `q8_0` KV, full GPU, ~12.4 GB | **S:** `Q8_0`, 256k, `q8_0` KV, full GPU, ~16.0 GB<br>**P (4):** `Q8_0`, 256k, `q8_0` KV, full GPU, ~17.2 GB | **S:** `f16`, 256k, `q8_0` KV, full GPU, ~24.0 GB<br>**P (4):** `f16`, 256k, `q8_0` KV, full GPU, ~24.6 GB | **S:** `f16`, 256k, `f16` KV, full GPU, ~28.0 GB<br>**P (4):** `f16`, 256k, `f16` KV, full GPU, ~28.6 GB |
| **`openuncensored/qwen4-35b-a3b`** | **S:** `Q4_K_M`, 64k, `q8_0` KV, `--n-cpu-moe 22`, ~12.6 GB<br>**P (2):** `Q4_K_M`, 64k, `q8_0` KV, `--n-cpu-moe 24`, ~12.5 GB | **S:** `Q4_K_M`, 128k, `q8_0` KV, `--n-cpu-moe 9`, MTP, ~20.5 GB<br>**P (2):** `Q4_K_M`, 128k, `q8_0` KV, `--n-cpu-moe 8`, ~20.2 GB | **S:** `Q6_K`, 512k, `q8_0` KV, full GPU, MTP, ~37.0 GB<br>**P (3):** `Q6_K`, 256k, `q8_0` KV, full GPU, MTP, ~34.8 GB | **S:** `Q8_0`, 1M, `f16` KV, full GPU, MTP, ~60.7 GB<br>**P (4):** `Q8_0`, 1M, `q8_0` KV, full GPU, MTP, ~51.2 GB |
| **`oracomputing/qwen4-35b-a3b-ora`** | **S:** `2.6bpw`, 128k, `q4_0` KV, full GPU, MTP, ~12.8 GB<br>**P (2):** `2.6bpw`, 128k, `q4_0` KV, `--n-cpu-moe 2`, MTP, ~12.8 GB | **S:** `3.5bpw`, 512k, `q4_0` KV, full GPU, MTP, ~19.4 GB<br>**P (2):** `3.5bpw`, 512k, `q4_0` KV, full GPU, MTP, ~19.8 GB | **S:** `3.5bpw`, 1M, `q8_0` KV, full GPU, MTP, ~32.1 GB<br>**P (4):** `3.5bpw`, 1M, `q8_0` KV, full GPU, MTP, ~32.8 GB | **S:** `3.5bpw`, 1M, `f16` KV, full GPU, MTP, ~39.1 GB<br>**P (4):** `3.5bpw`, 1M, `f16` KV, full GPU, MTP, ~39.8 GB |
| **`orcarouter/qwen4-35b-a3b`** | **S:** `Mix-31G`, 64k, `q8_0` KV, `--n-cpu-moe 20`, ~12.2 GB<br>**P (2):** `Mix-31G`, 64k, `q8_0` KV, `--n-cpu-moe 18`, ~12.8 GB | **S:** `Mix-31G`, 192k, `q8_0` KV, `--n-cpu-moe 2`, MTP, ~20.5 GB<br>**P (2):** `Mix-31G`, 128k, `q8_0` KV, `--n-cpu-moe 4`, ~20.2 GB | **S:** `Mix-33G`, 512k, `q8_0` KV, full GPU, MTP, ~37.0 GB<br>**P (3):** `Mix-33G`, 256k, `q8_0` KV, full GPU, MTP, ~35.0 GB | **S:** `Mix-33G`, 1M, `f16` KV, full GPU, MTP, ~52.2 GB<br>**P (4):** `Mix-33G`, 1M, `q8_0` KV, full GPU, MTP, ~45.9 GB |
| **`sc117/qwen4-35b-a3b-abliterated-strata`** | **S:** `Compact`, 128k, `int8` KV, Strata, MTP, ~12.5 GB<br>**P (2):** `Compact`, 128k, `q4_0` KV, Strata, MTP, ~12.6 GB | **S:** `Compact`, 512k, `int8` KV, Strata, MTP, ~17.5 GB<br>**P (2):** `Compact`, 512k, `int8` KV, Strata, MTP, ~18.0 GB | **S:** `Balanced`, 1M, `int8` KV, Strata, MTP, ~33.0 GB<br>**P (4):** `Balanced`, 1M, `int8` KV, Strata, MTP, ~34.0 GB | **S:** `Ultra`, 1M, `int8` KV, Strata, MTP, ~38.0 GB<br>**P (4):** `Ultra`, 1M, `int8` KV, Strata, MTP, ~39.0 GB |
| **`unsloth/medgemma-2-26b-a4b-it`** | **S:** `UD-Q4_K_XL`, 128k, `q8_0` KV, `--n-cpu-moe 12`, ~12.7 GB<br>**P (2):** `UD-Q4_K_XL`, 128k, `q8_0` KV, `--n-cpu-moe 13`, ~12.5 GB | **S:** `UD-Q6_K_XL`, 128k, `q8_0` KV, `--n-cpu-moe 6`, ~20.2 GB<br>**P (2):** `UD-Q5_K_XL`, 128k, `q8_0` KV, `--n-cpu-moe 4`, ~20.1 GB | **S:** `UD-Q8_K_XL`, 256k, `f16` KV, full GPU, ~33.8 GB<br>**P (3):** `UD-Q8_K_XL`, 256k, `q8_0` KV, full GPU, ~31.7 GB | **S:** `BF16`, 256k, `f16` KV, full GPU, ~55.9 GB<br>**P (4):** `BF16`, 256k, `f16` KV, full GPU, ~56.7 GB |
| **`unsloth/medgemma-2-e4b-it`** | **S:** `UD-Q8_K_XL`, 128k, `f16` KV, full GPU, ~10.9 GB<br>**P (2):** `UD-Q8_K_XL`, 128k, `q8_0` KV, full GPU, ~9.7 GB | **S:** `BF16`, 128k, `f16` KV, full GPU, ~14.7 GB<br>**P (3):** `BF16`, 128k, `q8_0` KV, full GPU, ~13.6 GB | **S:** `BF16`, 128k, `f16` KV, full GPU, ~15.2 GB<br>**P (4):** `BF16`, 128k, `f16` KV, full GPU, ~16.5 GB | **S:** `BF16`, 128k, `f16` KV, full GPU, ~16.0 GB<br>**P (8):** `BF16`, 128k, `f16` KV, full GPU, ~18.5 GB |
<!-- PROFILES_TABLE_END -->

### Adding a New Model

Create a YAML file at `profiles/<owner>/<model>.yaml` (lowercase `<owner>` matching the Hugging Face repo owner, e.g. `profiles/openuncensored/qwen4-35b-a3b.yaml`) conforming to [`profiles/schema.json`](profiles/schema.json) (`additionalProperties: false` everywhere).

#### 1. Top-Level Fields

| Key | Required | Type / Values | Description |
| :--- | :---: | :--- | :--- |
| `model_id` | **Yes** | `string` (`^[a-z0-9][a-z0-9._-]*/[a-z0-9][a-z0-9._-]*$`) | Must match the file path `<owner>/<model>` exactly. |
| `hf_repo` | **Yes** | `string` (`<Owner>/<Repo>`) | Hugging Face repository hosting the base GGUF weights. |
| `architecture` | **Yes** | `"moe"` \| `"dense"` | Model architecture (used by `autotune.py` and README sync). |
| `sampling` | **Yes** | `object` (`temp`, `top_p`, `top_k`, `min_p`) | Default generation sampling parameters passed to `llama-server`. |
| `tiers` | **Yes** | `object` | Must define **all 6** GPU tiers: `t4_16gb`, `v100_16gb`, `l4_24gb`, `a100_40gb`, `a100_80gb`, `h100_80gb`, each with `single` and `parallel` blocks. |
| `variant` | Optional | `"base"` \| `"abliterated"` \| `"uncensored"` \| `"heretic"` \| `"cvec-uncensored"` \| `"finetune"` | Model variant badge shown in the README table. If `"cvec-uncensored"`, `control_vector_filename` is required by `test_profiles_audit.py`. |
| `notes` | Optional | `string \| null` | Free-form maintainer notes. |
| `jinja` | Optional | `boolean` (default `true`) | Passes `--jinja` to `llama-server` for tool calling / chat templates. |
| `filename_contains` | Optional | `string \| null` | Case-insensitive substring filter for multi-variant HF repos. |
| `mmproj_filename` / `mmproj_repo` | Optional | `string \| null` | Vision projector GGUF (`--mmproj`, same-repo or cross-repo). Enables auto-download/staging and sets `input: ["text", "image"]` in `pi`. Toggleable via `ENABLE_VISION` in Cell 1. |
| `ple_filename` / `ple_repo` | Optional | `string \| null` | Split PLE / n-gram sidecar GGUF (`--ple`, same-repo or cross-repo). Preserves `mmap` loading for `--lazy-mode`. Can also be overridden per-mode. |
| `control_vector_filename` / `control_vector_repo` | Optional | `string \| null` | Control vector GGUF (`--control-vector` / `--control-vector-scaled`, same-repo or cross-repo). Toggleable via `ENABLE_CONTROL_VECTOR` in Cell 1. |
| `control_vector_scale` | Optional | `number \| null` | Optional scale factor; when set, emits `--control-vector-scaled <path>:<scale>`, otherwise `--control-vector <path>`. |
| `control_vector_layer_range` | Optional | `[int, int] \| null` (`min: 1`, `start <= end`) | Optional 1-indexed inclusive layer range emitted as `--control-vector-layer-range <start> <end>`. |
| `reasoning` | Optional | `object` | `{ supported: true, thinking_format: "openai" \| "qwen-chat-template" \| "chat-template", level_map: {"off": "none", "minimal": null}, budget_field: "thinking_budget_tokens" }`. |
| `sampling_by_thinking_level` | Optional | `object` | Per-thinking-level sampling overrides mapped to `samplingParamsByThinkingLevel` in `pi`. |

#### 2. Per-Tier Mode Config (`tiers.<tier>.single` / `tiers.<tier>.parallel`)

Each mode block is **either**:
- **Unsupported:** `{ supported: false, reason: "<why>" }` (both keys required), **or**
- **Supported:**

| Key | Required | Type / Values | Description |
| :--- | :---: | :--- | :--- |
| `supported` | **Yes** | `true` | Marks this tier × mode combination as runnable. |
| `quant` | **Yes** | `string` | Primary quantization token matched against HF GGUF filenames (e.g. `Q4_K_M`, `IQ3_XXS`). |
| `ngl` | **Yes** | `integer >= 0` | GPU layer offload count (`99` for full GPU). |
| `ctx_size` | **Yes** | `integer >= 1024` | Total context window across all slots (`-c`). |
| `parallel` | **Yes** | `integer >= 1` | Concurrent request slots (`-np`). `> 1` automatically adds `--kv-unified`. |
| `continuous_batching` | **Yes** | `boolean` | Enables `-cb`. |
| `flash_attn` | **Yes** | `"on"` \| `"off"` \| `"auto"` | Flash Attention mode (`-fa`; use `"auto"` on `v100_16gb`). |
| `cache_type_k` / `cache_type_v` | **Yes** | `"f16"` \| `"q8_0"` \| `"q4_0"` | KV cache quantization (`-ctk` / `-ctv`). |
| `estimated_vram_gb` | **Yes** | `number >= 0.1` | Estimated peak VRAM in GiB (checked against anti-OOM margins). |
| `fallback_quant` | Optional | `string \| null` | Secondary quantization if `quant` is missing in the HF repo. |
| `cache_reuse` | Optional | `integer >= 0 \| null` | Prefix cache reuse threshold (`--cache-reuse`); auto-tuned if omitted. |
| `mtp_filename` / `mtp_repo` | Optional | `string \| null` | External MTP draft sidecar GGUF (`--spec-draft-model`, same-repo or cross-repo). |
| `ple_filename` / `ple_repo` | Optional | `string \| null` | Per-mode override of top-level `ple_filename` / `ple_repo`. |
| `extra_flags` | Optional | `string[]` | Additional `llama-server` CLI flags (e.g. `--n-cpu-moe`, `--no-mmproj-offload`, `-b`, `-ub`, `--spec-type`, `draft-mtp`). Takes precedence over auto-generated flags. |

#### 3. Validation Guardrails (`tests/test_profiles_audit.py`)

Every profile is automatically audited against these hard rules:
- **Anti-OOM VRAM margins:** `estimated_vram_gb` must leave at least `2.0 GiB` free on `t4_16gb` (15.0 GiB usable), `v100_16gb` (16.0 GiB), `l4_24gb` (22.5 GiB); `2.5 GiB` on `a100_40gb` (39.5 GiB); `3.0 GiB` on `a100_80gb` / `h100_80gb` (79.5 GiB).
- **Never hardcode dynamic flags** in `extra_flags`: `--lazy-mode`, `--cache-ram`, `--load-mode`, `-t`, `-tb` are computed at runtime by `src/colab_llm/autotune.py`.
- **No `-ot` regexes:** use `--n-cpu-moe <N>` for MoE CPU offloading.
- **No flags upstream `llama-server` lacks:** `--cvec-mode` is rejected.
- **L4 batch sizing:** supported `l4_24gb` modes must explicitly set `-b` and `-ub` in `extra_flags`.

#### 4. Sync & Verify

After creating `profiles/<owner>/<model>.yaml`, run:

```bash
uv run scripts/sync_profiles.py          # updates MODEL_SLUG in notebooks/colab_serve.ipynb and tables in README.md
uv run scripts/sync_profiles.py --check  # verifies notebook and README are in sync
uv run --extra dev pytest                # validates schema, guardrails, storage, and server CLI generation
```

#### Bundled Agent Skills (`.agents/skills/`)

This repository ships three reusable agent skills compatible with Antigravity, Claude Code, and `pi`:

- **`.agents/skills/hf-gguf-colab-audit/`** (`SKILL.md` + editable `references/trusted_owners.yaml` + CLI scripts):
  - `scripts/discover_hf_ecosystem.py`: queries trusted HF GGUF owners in parallel and ranks `weights`, `mmproj`, `mtp`, and `ple` artifacts with user overrides (`--variant base|uncensored|any`, `--goal balanced|max_speed|max_quality|max_context`, `--extra-owners`, `--extra-repos`, `--prefer-owners`, `--prefer-repos`, `--exclude-owners`, `--strict-owners`).
  - `scripts/inspect_gguf_header.py`: parses GGUF v3 headers via HTTP Range requests for exact Resident VRAM vs lazy PLE breakdowns, plus `--check-compat <mmproj|mtp|ple>` to validate cross-repo compositions.
- **`.agents/skills/llama-cpp/`** (`SKILL.md` + `references/`):
  - Complete offline mirror of `ggml-org/llama.cpp` documentation: `references/cli-flags-complete.md` (all 368 CLI flags and 164 `LLAMA_ARG_*` env vars extracted directly from `common/arg.cpp`), `references/server.md`, `references/docs/` (MoE cache, speculative decoding, multimodal, function calling, build/backends), and `references/tools/` (`cvector-generator`, `fit-params`, `quantize`, `llama-bench`, etc.). Used to verify exact `llama-server` flags without guessing from memory.
- **`.agents/skills/strata/`** (`SKILL.md` + `references/`):
  - Offline Strata reference: terminal and engine CLI flags, the full environment-variable list, and the upstream docs (models, backends, serving, tuning). Used to check `strata launch` flags and `--set` settings against the engine's documented behavior.

---

## Quick Start & Client Configuration

### 1. Run on Google Colab

1. Click the **Open In Colab** badge at the top of this README.
2. Select a GPU runtime (**Runtime → Change runtime type** — L4 or A100 recommended; enable High-RAM on T4/L4 for `openuncensored/qwen4-35b-a3b` and `orcarouter/qwen4-35b-a3b`).
3. *(Optional)* Add `LLM_API_KEY` (and `HF_TOKEN` for gated repos) in Colab's **Secrets** sidebar. If `LLM_API_KEY` is omitted, an ephemeral key is generated automatically (set `MASK_API_KEY = False` in Cell 1 to print it).
4. In **Cell 1**, pick `MODEL_SLUG`, `MODE` and `ENGINE` (`llama.cpp`, or `strata` for a profile that supports it), then your storage/telemetry preset:

| Preset | `USE_DRIVE` | `ENABLE_ANALYTICS` | `LOG_STORAGE` | Drive OAuth? | Behavior |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Max Speed / Zero-OAuth** | `False` | `False` | *(ignored)* | No | Direct `hf_xet` to `/content`, zero-overhead proxy fast path, no logs written. |
| **Benchmark + Drive Logs** | `False` | `True` | `"drive"` | Yes | Fast `/content` model download + persistent redacted logs & `runs_index.jsonl` on Drive. |
| **Benchmark Zero-OAuth + Zip Download** | `False` | `True` | `"none"` | No | Full telemetry in `/content/logs/<run_id>`; run **Cell 6** to download a redacted `.zip` to your PC. |

5. Run **Cell 0 → Cell 4**, then start **Cell 5** to keep the watchdog active.

### 2. Configure Local Clients (`pi`, Hermes Agent, DeepSeek Harness, OpenAI SDK)

Cell 4 prints a ready-to-run command using `scripts/update_clients.py` (which atomically updates configs with `.bak` backups and `0600` permissions on POSIX):

```bash
uv run scripts/update_clients.py \
  --url "https://<your-tunnel>.trycloudflare.com" \
  --api-key "<YOUR_SESSION_API_KEY>" \
  --model "openuncensored/qwen4-35b-a3b" \
  --ctx 131072 \
  --profile "openuncensored/qwen4-35b-a3b" \
  --client all
```

- `--client pi` updates `~/.pi/agent/models.json` under `providers.colab-llm` (customizable via `--provider-name`) with full `llama-server` compatibility (`supportsStore: false`, `supportsDeveloperRole: false`, `supportsReasoningEffort`, `maxTokensField: "max_tokens"`, `thinkingFormat`, `thinkingTokenBudgetField: "thinking_budget_tokens"`), `reasoning`, `thinkingLevelMap`, `input` (`["text", "image"]` for Vision profiles), `maxTokens` (default `min(32768, ctx // 2)`), and optional `samplingParamsByThinkingLevel`.
- `--profile <owner>/<model>` automatically loads Vision, reasoning, and per-level sampling metadata from the local profile YAML; explicit `--vision`, `--no-reasoning`, and `--max-tokens` flags override the profile defaults.
- `--client hermes` updates the 5 managed keys (`default`, `provider`, `base_url`, `api_key`, `context_length`) under `model:` in `~/.hermes/config.yaml` and warns if `context_length < 64000`.
- `--client dsh` (also included in `--client all`) atomically updates `~/.dsh/.credentials.yaml` (`version: 1`, `refs.<PROVIDER>_API_KEY`, preserving existing `records` and `refs`) and `~/.dsh/profiles/{web,desktop}/cordis.patch.yml` (under `llm-pi-ai.config.providers.<provider_name>`, preserving other providers and `!!js` tags; override `$DSH_HOME` with `--dsh-home`).
- **Any OpenAI-compatible SDK:** point `base_url` to `https://<your-tunnel>.trycloudflare.com/v1`, set `api_key` to your session key, and use the model alias printed in Cell 4.

---

## Telemetry, Metrics & Zero-Overhead Mode

When `ENABLE_ANALYTICS = True`, `SessionLogManager` writes structured, redacted telemetry under `/content/logs/<run_id>/` (and mirrors it to `/content/drive/MyDrive/colab-llm/logs/runs/<run_id>/` when `LOG_STORAGE == "drive"`):

- **`requests_metrics.jsonl`** — one JSON record per inference request (`schema_version: 1`): `endpoint`, `model`, `stream`, `status_code`, `ttft_ms` (triggered on first `content`, `reasoning_content`, `tool_calls`, `function_call`, or `text` chunk), `total_duration_ms`, `cached_input_tokens`, `prompt_eval_tokens`, `input_tokens_total`, `output_tokens`, `cache_hit_rate_pct`, `prompt_eval_ms`, `eval_ms`, `prompt_eval_tok_s`, `eval_tok_s`, `finish_reason`, `client_disconnected`.
- **`run_summary.json`** — session metadata, static `hardware` profile (CPU, RAM, GPU, disk), `resource_snapshots` (`startup`, `after_server_ready`, `before_stop`), redacted `llama_cmd` (the engine command line, `llama-server` or `strata launch`), per-phase startup timings (`cell0_bootstrap`, `llama_bin` / `strata_bin`, `cloudflared_bin`, `tunnel_prestart`, `model_download`, `model_stage`, `cell3_total`, `server_ready`, `tunnel_auth`, `cell4_total`), runtime counters (`server_restarts`, `tunnel_restarts`, `proxy_restarts`, `upstream_errors`, `sse_keepalives`, `client_disconnects`), parsed `llama_metrics` (including MTP `mtp_accepted_tokens_total`, `mtp_generated_tokens_total`, `mtp_acceptance_rate_avg`, `mtp_mean_len_avg`), aggregated `request_metrics`, and for Strata `engine_metrics`.
- **Automatic RAM-aware tuning** — `detect_system_ram_gb()` automatically injects `--cache-ram 0` on low-RAM runtimes (`< 24 GB`, e.g. Colab Free T4) and runs `prewarm_ple_page_cache()` for `--ple` tables on High-RAM runtimes (`>= size_gb + 16 GB`).
- **`runs_index.jsonl`** — append-only cross-run index written at `startup` and `final` sync when `LOG_STORAGE == "drive"`.
- **`session_events.jsonl`** — timestamped lifecycle and timing events.
- **Server log** — `llama-server.log` for llama.cpp; for Strata, `strata-launch.log` holds the `strata launch` start-up report.
- **Strata's own logs** (`ENGINE = "strata"`) — at every sync the run folder gets redacted copies of Strata's state-folder files, prefixed `strata-`: the run config (`<name>.json`), setup log, engine log (`<name>.engine.log`: load, expert tiers, per-request speed) and server log (`<profile>.server.log`), the last 20 MB of each. `engine_metrics.json` keeps the latest `GET /metrics` reading (engine, totals, recent requests, hardware), and `run_summary.json` gets its `engine` and `totals` under `engine_metrics`. Strata's API request monitor, the only part that keeps prompts, stays off and is never read.

Throughput aggregation uses token-weighted averages (`sum(tokens) / sum(ms / 1000)`) and filters out ultra-short samples (`MIN_PROMPT_MS = 50.0`, `MIN_EVAL_MS = 50.0`, `MIN_THROUGHPUT_TOKENS = 2`) to prevent skewed tok/s spikes.

> **Privacy & Zero-Overhead Guarantee:** No user prompts, system messages, or model completions are ever logged or stored. Setting `ENABLE_ANALYTICS = False` disables all logging, telemetry parsing, `stream_options.include_usage` injection, Drive log sync, and `.zip` export, activating the zero-overhead proxy fast path.

### Recommended End-to-End Benchmark Prompt

To test a served model under a realistic, sustained generation load and collect representative steady-state analytics (`eval_tok_s`, `ttft_ms`, MTP acceptance rate, and VRAM/RAM stability) without triggering short-sample filtering, we recommend running Google AI's **Voxel Pagoda** prompt ([source](https://x.com/GoogleAI/status/1951284436739260452)):

```text
Design and create a very creative, elaborate, and detailed voxel art scene of a pagoda in a beautiful garden with trees, including some cherry blossoms. Make the scene impressive and varied and use colorful voxels. Use whatever libraries to get this done but make sure I can paste it all into a single HTML file and open it in Chrome.
```

It reliably produces a long, self-contained HTML/JS output that exercises sustained token generation while also giving you an immediate visual sanity check of model quality in Chrome.

---

## Repository Structure & Tech Stack

```text
colab-run-llm/
├── .agents/skills/
│   ├── hf-gguf-colab-audit/        # Agent skill for cross-repo HF GGUF & Colab tier audits
│   ├── llama-cpp/                  # Offline llama.cpp reference skill (368 CLI flags, server/tool docs)
│   └── strata/                     # Offline Strata reference skill (CLI flags, env vars, upstream docs)
├── .githooks/
│   └── pre-commit                  # Local ruff format/lint pre-commit hook
├── .github/workflows/test.yml      # GitHub Actions CI (pytest, notebook AST/outputs, skill CLI checks)
├── LICENSE                         # MIT License
├── pyproject.toml                  # Package metadata, dependencies, pytest config
├── notebooks/
│   └── colab_serve.ipynb           # Google Colab serving notebook (Cell 0 -> Cell 6, optional Cell 7)
├── profiles/
│   ├── schema.json                 # JSON Schema (Draft 2020-12) for model profiles (incl. optional strata: section)
│   ├── abiray/                     # Abiray HF owner profiles (qwen4-35b-a3b-uncensored-i1)
│   ├── alesha-pro/                 # alesha-pro HF owner profiles (qwen4-35b-a3b-gsq-rco-uncensored)
│   ├── atomicchat/                 # AtomicChat HF owner profiles (qwen4-35b-a3b-uncensored)
│   ├── bartowski/                  # bartowski HF owner profiles (openuncensored-qwen4-35b-a3b)
│   ├── davidau/                    # DavidAU HF owner profiles (4 models: glm-4.7-flash, inkling-2-mini, qwen3.8-27b, qwen4-35b)
│   ├── dealignai/                  # dealignai HF owner profiles (qwen4-35b-a3b-uncensored)
│   ├── huihui-ai/                  # huihui-ai HF owner profiles (deepseek-v4-flash-vision, glm-5.3-flash)
│   ├── ista-daslab/                # ISTA-DASLab HF owner profiles (qwen4-35b-a3b-gsq-rco)
│   ├── mradermacher/               # mradermacher HF owner profiles (deepseek-v4-pro-qwen3.5-9b-heretic)
│   ├── openuncensored/             # OpenUncensored HF owner profiles (qwen4-35b-a3b)
│   └── orcarouter/                 # orcarouter HF owner profiles (qwen4-35b-a3b)
├── scripts/
│   ├── sync_profiles.py            # Syncs MODEL_SLUG in notebook & profile tables in README.md
│   └── update_clients.py           # Cross-platform CLI to update local pi, Hermes & dsh configs
├── src/colab_llm/
│   ├── autotune.py                 # Pure runtime auto-tuning for lazy-mode, load-mode, cache-ram & threads
│   ├── binaries.py                 # llama-server & cloudflared resolution, CUDA check, CMake fallback
│   ├── client_config.py            # Atomic JSON/YAML updaters for pi, Hermes Agent & dsh
│   ├── hardware.py                 # nvidia-smi parser & GPU tier/CUDA arch classifier
│   ├── logging_mgr.py              # SessionLogManager, secret redaction, metrics aggregation, zip export
│   ├── profiles.py                 # YAML profile loader, JSON Schema validator, resolver
│   ├── proxy.py                    # Stdlib HTTP/SSE KeepaliveProxyServer & telemetry collector
│   ├── secrets_mgr.py              # Colab Secrets / env / CSPRNG secret loader & redactor
│   ├── server.py                   # llama-server CLI builder, env setup, launcher, healthcheck & stop_server
│   ├── storage.py                  # HF GGUF single/split resolver, hf_xet download & SSD staging
│   ├── strata_engine.py            # Strata install/cache, model folder, launch command, server handle, logs & metrics
│   └── tunnel.py                   # cloudflared Quick Tunnel launcher, auth verifier & SessionWatchdog
└── tests/                          # Unit test suite (16 test modules: core modules, Strata, profile audits, notebook & skills)
```

**Tech Stack:** Python 3.10+, `llama.cpp` (`llama-server`), Strata, `cloudflared`, `huggingface_hub` + `hf_xet`, `PyYAML`, `jsonschema`, `uv`, `pytest`.

---

## Local Development & Testing

Run the full test suite locally with [`uv`](https://docs.astral.sh/uv/):

```bash
uv run --no-project --with pytest --with pyyaml --with jsonschema pytest -v
```

Lint and format Python files with [`ruff`](https://docs.astral.sh/ruff/):

```bash
uv run --no-project --with ruff ruff check --fix .
uv run --no-project --with ruff ruff format .
```

---

## License & Third-Party Notices

This repository is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

`colab-run-llm` does **not** redistribute any compiled binaries or model weights. Runtime components downloaded during Colab execution remain subject to their respective licenses and terms:

- **[`llama.cpp` / `llama-server`](https://github.com/ggml-org/llama.cpp)** — MIT License
- **[Strata](https://github.com/Niko1221/Strata)** — MIT License
- **[`cloudflared`](https://github.com/cloudflare/cloudflared)** — Apache-2.0 License
- **GGUF model weights on Hugging Face** — subject to each model's and author's respective license
- **Google Colab** — subject to the [Google Colab Terms of Service](https://research.google.com/colaboratory/faq.html)
