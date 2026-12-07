# colab-run-llm

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Fancazista/colab-run-llm/blob/main/notebooks/colab_serve.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

**Serve large GGUF LLMs on Google Colab behind a secure, keepalive-protected OpenAI-compatible endpoint — with fast local-SSD startup, hardware-calibrated YAML profiles, and zero-overhead telemetry.**

[Architecture](#architecture--how-it-works) ·
[Notebook Cells](#notebook-structure-notebookscolab_serveipynb) ·
[Models & Profiles](#models--optimized-gpu-profiles) ·
[Quick Start & Setup](#quick-start--client-configuration) ·
[Telemetry](#telemetry-metrics--zero-overhead-mode) ·
[Repo Structure](#repository-structure--tech-stack) ·
[Tests](#local-development--testing) ·
[License](#license--third-party-notices)

`colab-run-llm` solves the practical failure modes of running heavy local LLMs (26B–35B) on Google Colab for agentic coding clients (`pi`, Hermes Agent, or any OpenAI-compatible SDK):

- **No `ECONNRESET` during long prefills:** a stdlib HTTP/SSE keepalive proxy flushes `200 text/event-stream` immediately and emits `: keepalive` comments every 15s so Cloudflare Quick Tunnel does not drop idle connections while `llama-server` processes large prompts.
- **Fast cold startup:** downloads GGUF weights via `hf_xet` directly to Colab's local `/content` SSD (avoiding Google Drive FUSE bottlenecks), fetches `llama-server`, `cloudflared`, and model shards in parallel, pre-starts `cloudflared` to hide DNS propagation, and skips warmup.
- **VRAM-calibrated profiles:** detects the attached NVIDIA GPU via `nvidia-smi` and resolves a JSON-Schema-validated YAML profile for the exact GPU tier and concurrency mode (`single` or `parallel`).
- **Mandatory authentication & secret redaction:** every session is protected by a Bearer API key (from Colab Secrets or CSPRNG), passed only via `LLAMA_API_KEY`, and redacted across all logs, summaries, and `.zip` exports.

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
|   llama-server (llama.cpp)       |
|   127.0.0.1:18080 (server.py)    |
|   - Auth via LLAMA_API_KEY env   |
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
  - Dynamically computes `--lazy-mode` (`off` when `available_ram_gb >= ple_size_gb + 6.0`, else `on`), `--load-mode` (`none` for Drive FUSE or CPU offload without lazy-mode, `mmap` when `lazy-mode=on`), proportional `--cache-ram` (`0` on `<20 GB` RAM, `4096`/`8192`/`16384` MiB on High-RAM), `--cache-reuse 256` (in-VRAM KV shifting across both Free and High-RAM tiers), `-t`/`-tb` from `physical_cores`, `-b`/`-ub` and 80GB `--moe-cache-mib 2048` from `vram_mb`, `use_warmup` on PTX-JIT GPUs (with fast local `/content/nv-cache` + Drive copy-in/copy-out sync), and draftless speculative decoding (`--spec-type ngram-mod`, automatically using `12/16/64` on Full-GPU MoE and `24/32/64` on CPU-offloaded MoE when no MTP draft is active). Explicit `profile.extra_flags` always take precedence. `run_summary.json` `resource_snapshots` also expose Linux page cache (`cached_gb`) and `llama-server` RSS (`server_rss_gb`).
  - `detect_gpu()` queries `nvidia-smi` and maps the GPU to one of 6 tiers: `t4_16gb`, `v100_16gb`, `l4_24gb`, `a100_40gb`, `a100_80gb`, `h100_80gb` (plus its CUDA compute capability `sm_XX` for binary caching/CMake fallback).
  - `resolve_profile()` validates `profiles/<owner>/<model>.yaml` against `profiles/schema.json` (enforcing `<owner>/<model>` namespacing and `model_id == model_slug`) and rejects unsupported GPU/mode combinations with an explicit reason. All profiles use symmetric KV cache types (`q8_0/q8_0`, `q4_0/q4_0`, or `f16/f16`) to keep native FlashAttention vector kernels active without F16 fallback, and 80GB hybrid MoE profiles use `--moe-cache-mib` + `-b 4096 -ub 1024`.
  - `build_llama_server_cmd()` / `start_llama_server()` support `enable_vision=False` to omit `--mmproj` on text/coding workloads (reclaiming ~0.8–1.5 GB RAM on 12.7 GB Free T4), automatically append `--kv-unified` whenever `parallel > 1`, and forward the profile's `sampling` defaults (`--temp`, `--top-p`, `--top-k`, `--min-p`) unless overridden in `extra_flags`; per-request sampling parameters sent by clients always take precedence over server CLI defaults.

---

## Notebook Structure (`notebooks/colab_serve.ipynb`)

The notebook is organized into 7 sequential cells (**Cell 0** through **Cell 6**):

| Cell | Title | What It Does |
| :--- | :--- | :--- |
| **Cell 0** | Bootstrap Repository & Dependencies | Shallow-clones (or fast-forward pulls) `Fancazista/colab-run-llm` into `/content/colab-run-llm`, installs missing Python packages (`PyYAML`, `jsonschema`, `huggingface_hub`), and adds `src/` to `sys.path`. Optionally reads `GITHUB_TOKEN` from Colab Secrets for private forks. |
| **Cell 1** | Session Parameters | Declares all runtime knobs: `MODEL_SLUG`, `MODE` (`single` / `parallel`), `USE_DRIVE`, `ENABLE_ANALYTICS`, `LOG_STORAGE` (`drive` / `none`), `PREFER_LOCAL_SSD`, `LLAMA_RELEASE_TAG` (`cached_or_latest` / `latest`), `PORT` (`18080`), `PROXY_PORT` (`18081`), `MAX_INPUT_TOKENS` (`0` = disabled), `MASK_API_KEY` (`True`), `ENABLE_VISION` (`True`; set `False` to skip `mmproj` download/load on text/coding workloads), and `ENABLE_BACKEND_SAMPLING` (`True`; `--backend-sampling` GPU sampling, auto-falls back to CPU when unsupported). |
| **Cell 2** | Storage Setup, Detect GPU & Resolve Profile | Conditionally mounts Google Drive **only** when `USE_DRIVE` is `True` or (`ENABLE_ANALYTICS` is `True` and `LOG_STORAGE == "drive"`). Runs `detect_gpu()`, `resolve_profile()`, and `load_session_secrets()`, then initializes `SessionLogManager` (or sets `log_mgr = None` when `ENABLE_ANALYTICS = False`). |
| **Cell 3** | Prepare Binaries & GGUF Model | Uses `ThreadPoolExecutor(max_workers=3)` to resolve `llama-server` (Drive cache -> official Ubuntu CUDA 12.8 precompiled release -> CMake source build), fetch `cloudflared` and pre-start the Quick Tunnel, and download/stage GGUF shards. |
| **Cell 4** | Start `llama-server`, Keepalive Proxy & Tunnel | Launches `llama-server` on `127.0.0.1:18080` and `KeepaliveProxyServer` on `127.0.0.1:18081`, reuses the pre-started tunnel, polls `/health` + authenticated `/v1/models`, verifies public tunnel auth (`401` unauthenticated, `200` with Bearer), and prints ready-to-paste `update_clients.py`, `pi`, and `Hermes` config snippets. |
| **Cell 5** | Watchdog Keep-Alive Loop | Runs `SessionWatchdog` every 15s, independently restarting `llama-server` (with log rotation `llama-server.restart-N.log`), `cloudflared`, or `KeepaliveProxyServer` if any process exits. Syncs logs periodically (every 20 cycles) and runs `log_mgr.finalize(status="stopped")` on interrupt. |
| **Cell 6** | Download Redacted Reports & Logs (`.zip`) | Optional on-demand export via `log_mgr.export_redacted_zip()` and `google.colab.files.download()`. Automatically skipped with a notice when `ENABLE_ANALYTICS = False`. |

---

## Models & Optimized GPU Profiles

All profiles live under `profiles/<owner>/<model>.yaml` (namespaced by **Hugging Face repo owner** to prevent collisions across quantizers/maintainers of the same base model) and are validated against `profiles/schema.json` across 6 GPU tiers (`t4_16gb`, `v100_16gb`, `l4_24gb`, `a100_40gb`, `a100_80gb`, `h100_80gb`) and 2 modes (`single`, `parallel`).

> **Choosing between the Qwen4-35B-A3B variants:**
> - **`openuncensored/qwen4-35b-a3b`** — **Open (non-gated, zero `HF_TOKEN`)**, includes **Vision (`mmproj-F16.gguf` cross-repo from `unsloth/Qwen4-35B-A3B-GGUF`, `--no-mmproj-offload` on 16GB/24GB)**, external **MTP sidecar** (`--spec-draft-model`, `mtp-Q4_K_M` on L4 `single`, `mtp-Q8_0` on A100/H100), and **`Q6_K` / `Q8_0` 100% full GPU** on A100/H100.
> - **`ista-daslab/qwen4-35b-a3b-gsq-rco`** — **Open composite cross-repo profile** combining `ISTA-DASLab` GSQ-RCO weights (`IQ2_S` on 16GB, `IQ3_S` 100% Full-GPU on L4 24GB), split `--ple` n-gram table (`ngram-Q8_0.gguf`, lazy `mmap`), `unsloth` `mmproj-F16.gguf` (`--no-mmproj-offload` on 16GB/24GB), and cross-repo `unsloth` `mtp-Q8_0.gguf` (262K ctx on L4, 524K ctx on A100/H100).
> - **`orcarouter/qwen4-35b-a3b`** — **Gated (`HF_TOKEN` required)**, **cross-repo Vision (`mmproj-Qwen4-35B-A3B-Q8_0.gguf`, `--no-mmproj-offload` on 16GB/24GB) + MTP (`mtp-Qwen4-35B-A3B-Q8_0.gguf` on 40GB/80GB)**, and compact `Mix-31G` — fast on **T4 / V100**.

### Included Models (9)

| Model Slug (`<owner>/<model>`) | Architecture & Highlights | Tier Support | Vision (`--mmproj`) | Hugging Face Repo | Sampling (`temp / top_p / top_k / min_p`) |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `openuncensored/qwen4-35b-a3b` | **MoE (35B total / 3B active)** — open (non-gated), hybrid 10 QSA + 30 DeltaNet, `Q4_K_M`/`Q6_K`/`Q8_0` (`ggml-org` recipe) + `--n-cpu-moe` + external MTP sidecar (`--spec-draft-model` on L4 `single` & A100/H100) + `--no-mmproj-offload` on 16GB/24GB. | All 6 tiers (`t4_16gb` → `h100_80gb`) | Yes (`mmproj-F16.gguf` via `unsloth/Qwen4-35B-A3B-GGUF`) | `OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF` | `0.7 / 0.95 / 20 / 0.0` |
| `ista-daslab/qwen4-35b-a3b-gsq-rco` | **MoE (35B total / 3B active)** — cross-repo GSQ-RCO (`IQ2_S`/`IQ3_S`) + split `--ple ngram-Q8_0.gguf` (`--load-mode mmap --lazy-mode on`) + cross-repo `unsloth` `mtp-Q8_0.gguf` (100% Full-GPU on L4 24GB). | All 6 tiers (`t4_16gb` → `h100_80gb`) | Yes (`unsloth` `mmproj-F16.gguf`) | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` | `0.7 / 0.95 / 20 / 0.0` |
| `orcarouter/qwen4-35b-a3b` | **MoE (35B total / 3B active)** — gated (`HF_TOKEN`), hybrid 10 QSA + 30 DeltaNet, `Mix-31G`/`Mix-33G`, `--n-cpu-moe` + cross-repo MTP (`ggml-org` `Q8_0` on 40GB/80GB). | All 6 tiers (`t4_16gb` → `h100_80gb`) | Yes (`mmproj-Qwen4-35B-A3B-Q8_0.gguf` via `ggml-org/Qwen4-35B-A3B-GGUF`) | `orcarouter/Qwen4-35B-A3B-abliterated-GGUF` | `0.6 / 0.95 / 20 / 0.0` |
| `davidau/inkling-2-mini-26b` | **MoE (26B, Looped MoE)** — compact VRAM footprint, fits entirely in VRAM on L4 24GB and above without CPU expert offload. | All 6 tiers (`t4_16gb` → `h100_80gb`) | No | `DavidAU/Inkling-2-Mini-26B-Heretic-Uncensored-Turbo-Brilliance-50X-V2-AGI-NEO-GGUF` | `0.6 / 0.95 / 20 / 0.05` |
| `davidau/qwen3.8-27b-coder-mtp` | **Dense (27B)** — coding-focused with embedded Multi-Token Prediction (`--spec-type draft-mtp --spec-draft-n-max 4`) and Vision (`--no-mmproj-offload` on 16GB/24GB). | All 6 tiers (`single`); `l4_24gb`+ (`parallel`) | Yes (`mmproj-F16.gguf`) | `DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NEO-CODER-MAX-MTP-GGUF` | `0.4 / 0.90 / 20 / 0.05` |
| `davidau/glm-4.7-flash-heretic-neo-code` | **MoE (30B total / 3B active)** — 47 layers, MLA attention, 202K native context; `IQ3_M` + light MoE offload on 16GB, full GPU on 24GB+. | All 6 tiers (`t4_16gb` → `h100_80gb`) | No | `DavidAU/GLM-4.7-Flash-Uncensored-Heretic-NEO-CODE-Imatrix-MAX-GGUF` | `0.7 / 0.95 / 40 / 0.01` |
| `mradermacher/deepseek-v4-pro-qwen3.5-9b-heretic` | **Dense (9.2B)** — 24 Gated DeltaNet + 8 full-attention GQA layers, 262K native context; `Q8_0` 262K on L4, `f16` 262K on A100/H100. | All 6 tiers (`t4_16gb` → `h100_80gb`) | Yes (`mmproj-Q8_0.gguf`) | `mradermacher/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-GGUF` | `0.7 / 0.90 / 40 / 0.02` |
| `huihui-ai/glm-5.3-flash-abliterated` | **MoE (321B total / 18B active)** — `glm5-next` hybrid linear + DSA, `UD-IQ1_S` (86.7 GiB, 3 shards), requires `USE_DRIVE = False`. | **80GB-only HYBRID** (`a100_80gb`, `h100_80gb` `single`; fail-fast on smaller GPUs & `parallel`) | Yes (`mmproj-model-bf16.gguf`) | `huihui-ai/Huihui-GLM-5.3-Flash-abliterated-GGUF` | `0.7 / 0.95 / 40 / 0.01` |
| `huihui-ai/deepseek-v4-flash-vision-abliterated` | **MoE (284B total)** — `deepseek4` architecture, `Q3_K` (126.0 GiB), requires `USE_DRIVE = False`. | **80GB-only HYBRID** (`a100_80gb`, `h100_80gb` `single`; fail-fast on smaller GPUs & `parallel`) | Yes (`mmproj-model-bf16.gguf`) | `huihui-ai/Huihui-DeepSeek-V4-Flash-Vision-Exp-abliterated-GGUF` | `0.7 / 0.95 / 40 / 0.01` |

### Key Tier Configurations (`single` / `parallel`)

> `v100_16gb` mirrors `t4_16gb` with `flash_attn: auto`, and `h100_80gb` mirrors `a100_80gb`. On `t4_16gb`, `v100_16gb`, and `l4_24gb`, both `qwen4-35b-a3b` profiles require Colab High-RAM for partial MoE expert offload (`-ot`).

| Model (`<owner>/<model>`) | `t4_16gb` (16 GB) | `l4_24gb` (24 GB) | `a100_40gb` (40 GB) | `a100_80gb` (80 GB) |
| :--- | :--- | :--- | :--- | :--- |
| **`openuncensored/qwen4-35b-a3b`** | **S:** `Q4_K_M`, 64k, `q8_0` KV, `-ot blk.(18-39)` + Vision (`--no-mmproj-offload`), ~12.6 GB<br>**P (2):** `Q4_K_M`, 64k, `q8_0` KV, `-ot blk.(16-39)` + Vision (`--no-mmproj-offload`), ~12.5 GB | **S:** `Q4_K_M`, 128k, `q8_0` KV, `-ot blk.(31-39)` + Vision (`--no-mmproj-offload`) + `mtp-Q4_K_M` (`n-max=2`), ~20.5 GB<br>**P (2):** `Q4_K_M`, 128k, `q8_0` KV, `-ot blk.(32-39)` + Vision, ~20.2 GB | **S:** `Q6_K`, 256k, `q8_0` KV, full GPU + Vision + `mtp-Q8_0` (`n-max=3`), ~34.5 GB<br>**P (3):** `Q6_K`, 256k, `q8_0` KV, full GPU + Vision + `mtp-Q8_0` (`n-max=2`), ~34.8 GB | **S:** `Q8_0`, 512k, `f16` KV, full GPU + Vision + `mtp-Q8_0` (`n-max=3`), ~50.5 GB<br>**P (4):** `Q8_0`, 512k, `q8_0` KV, full GPU + Vision + `mtp-Q8_0` (`n-max=2`), ~45.8 GB |
| **`ista-daslab/qwen4-35b-a3b-gsq-rco`** | **S:** `IQ2_S`, 64k, `q8_0` KV, `--ple ngram-Q8_0` + `--n-cpu-moe 4` + Vision (`--no-mmproj-offload`), ~12.8 GB<br>**P (2):** `IQ2_S`, 64k, `q8_0` KV, `--n-cpu-moe 6` + Vision (`--no-mmproj-offload`), ~12.6 GB | **S:** `IQ3_S`, 262k, `q8_0` KV, **100% full GPU** + `--ple` + Vision (`--no-mmproj-offload`) + `unsloth` `mtp-Q8_0` (`n-max=3`), ~20.2 GB<br>**P (2):** `IQ3_S`, 262k, `q8_0` KV, full GPU + `mtp-Q8_0` (`n-max=2`), ~20.5 GB | **S:** `IQ3_S`, 524k, `q8_0` KV, full GPU + `--ple` + Vision + `mtp-Q8_0` (`n-max=3`), ~24.5 GB<br>**P (3):** `IQ3_S`, 524k, `q8_0` KV, full GPU + `mtp-Q8_0` (`n-max=2`), ~25.2 GB | **S:** `IQ3_S`, 524k, `f16` KV, full GPU + `--ple` + Vision + `mtp-Q8_0` (`n-max=3`), ~29.0 GB<br>**P (4):** `IQ3_S`, 524k, `q8_0` KV, full GPU + `mtp-Q8_0` (`n-max=2`), ~26.5 GB |
| **`orcarouter/qwen4-35b-a3b`** | **S:** `Mix-31G`, 64k, `q8_0` KV, `-ot blk.(20-39)` + MTP, ~12.2 GB<br>**P (2):** `Mix-31G`, 64k, `q8_0` KV, `-ot blk.(22-39)`, ~12.8 GB | **S:** `Mix-31G`, 192k, `q8_0` KV, `-ot blk.(38-39)` + MTP, ~20.5 GB<br>**P (2):** `Mix-31G`, 128k, `q8_0` KV, `-ot blk.(36-39)`, ~20.2 GB | **S:** `Mix-33G`, 256k, `q8_0` KV, full GPU (`ngl=99`) + MTP, ~34.5 GB<br>**P (3):** `Mix-33G`, 256k, `q8_0` KV, full GPU, ~35.0 GB | **S:** `Mix-33G`, 512k, `f16` KV, full GPU + MTP, ~42.0 GB<br>**P (4):** `Mix-33G`, 512k, `q8_0` KV, full GPU, ~40.5 GB |
| **`davidau/inkling-2-mini-26b`** | **S:** `Q4_K_M`, 64k, `q8_0` KV, `-ot blk.(18-23)`, ~12.8 GB<br>**P (2):** `IQ4_XS`, 64k, `q8_0` KV, `-ot blk.(20-23)`, ~12.6 GB | **S:** `Q5_K_M`, 128k, `q8_0` KV, full GPU (`ngl=99`), ~20.5 GB<br>**P (2):** `Q4_K_M`, 128k, `q8_0` KV, full GPU, ~18.5 GB | **S:** `Q8_0`, 256k, `q8_0` KV, full GPU, ~29.5 GB<br>**P (3):** `Q8_0`, 256k, `q8_0` KV, full GPU, ~29.8 GB | **S:** `Q8_0`, 512k, `f16` KV, full GPU, ~38.0 GB<br>**P (4):** `Q8_0`, 512k, `q8_0` KV, full GPU, ~35.0 GB |
| **`davidau/qwen3.8-27b-coder-mtp`** | **S:** `IQ3_M`, 32k, `q4_0` KV, `ngl=52` + MTP, ~12.8 GB<br>**P:** *Unsupported* (27B dense + multi-slot KV exceeds 16 GB) | **S:** `Q4_K_M`, 64k, `q8_0` KV, full GPU + MTP, ~20.6 GB<br>**P (2):** `IQ4_XS`, 128k, `q4_0` KV, full GPU + MTP, ~19.5 GB | **S:** `Q8_0`, 128k, `q8_0` KV, full GPU + MTP, ~34.0 GB<br>**P (2):** `Q6_K`, 256k, `q8_0` KV, full GPU + MTP, ~33.0 GB | **S:** `Q8_0`, 256k, `f16` KV, full GPU + MTP, ~48.0 GB<br>**P (4):** `Q8_0`, 256k, `q8_0` KV, full GPU + MTP, ~46.0 GB |
| **`davidau/glm-4.7-flash-heretic-neo-code`** | **S:** `IQ3_M`, 32k, `q8_0` KV, `--n-cpu-moe 8`, ~12.8 GB<br>**P (2):** `IQ2_M`, 32k, `q8_0` KV, full GPU, ~12.1 GB | **S:** `Q4_K_M`, 64k, `q8_0` KV, full GPU, ~20.2 GB<br>**P (2):** `IQ4_NL`, 64k, `q8_0` KV, full GPU, ~19.6 GB | **S:** `Q8_0`, 128k, `q8_0` KV, full GPU, ~35.6 GB<br>**P (2):** `Q8_0`, 128k, `q8_0` KV, full GPU, ~35.6 GB | **S:** `Q8_0`, 202k, `f16` KV, full GPU, ~42.5 GB<br>**P (4):** `Q8_0`, 202k, `q8_0` KV, full GPU, ~38.0 GB |
| **`mradermacher/deepseek-v4-pro-qwen3.5-9b-heretic`** | **S:** `Q8_0`, 128k, `q8_0` KV, full GPU + Vision, ~13.0 GB<br>**P (2):** `Q8_0`, 64k, `q8_0` KV, full GPU + Vision, ~12.4 GB | **S:** `Q8_0`, 262k, `q8_0` KV, full GPU + Vision, ~16.0 GB<br>**P (4):** `Q8_0`, 262k, `q8_0` KV, full GPU + Vision, ~16.8 GB | **S:** `f16`, 262k, `q8_0` KV, full GPU + Vision, ~24.0 GB<br>**P (4):** `f16`, 262k, `q8_0` KV, full GPU + Vision, ~24.6 GB | **S:** `f16`, 262k, `f16` KV, full GPU + Vision, ~28.0 GB<br>**P (4):** `f16`, 262k, `f16` KV, full GPU + Vision, ~28.6 GB |
| **`huihui-ai/glm-5.3-flash-abliterated`** | *Unsupported* (fail-fast) | *Unsupported* (fail-fast) | *Unsupported* (fail-fast) | **S (HYBRID):** `UD-IQ1_S`, 32k, `q8_0` KV, `-ot blk.(35-44)` + Vision, ~73.5 GB VRAM<br>**P:** *Unsupported* |
| **`huihui-ai/deepseek-v4-flash-vision-abliterated`** | *Unsupported* (fail-fast) | *Unsupported* (fail-fast) | *Unsupported* (fail-fast) | **S (HYBRID):** `Q3_K`, 16k, `q8_0` KV, `-ot blk.(24-42)` + Vision, ~74.0 GB VRAM<br>**P:** *Unsupported* |

### Adding a New Model

Create a new YAML file in `profiles/<owner>/<model>.yaml` (where `<owner>` is the lowercase Hugging Face repo owner, e.g. `openuncensored/qwen4-35b-a3b`) conforming to `profiles/schema.json` (`model_id` must match `<owner>/<model>`; required top-level keys: `model_id`, `hf_repo`, `architecture`, `sampling`, and all 6 GPU tiers under `tiers` with `single` and `parallel` blocks). Optional declarative keys include:
- `filename_contains` — substring filter for multi-variant Hugging Face repos.
- `mmproj_filename` / `mmproj_repo` — enables Vision `--mmproj` auto-download/staging (from `hf_repo` or a cross-repo source) and automatically sets `input: ["text", "image"]` in `pi`.
- `ple_filename` / `ple_repo` — enables split PLE/n-gram sidecars (`--ple`, e.g. `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`) from `hf_repo` or a cross-repo source, preserving `mmap` loading for `--lazy-mode`.
- `reasoning` — optional object (`supported`, `thinking_format`, `level_map`, `budget_field`; defaults to `supported: true`, `thinking_format: "openai"`, `level_map: {"off": "none", "minimal": null}`, `budget_field: "thinking_budget_tokens"`).
- `sampling_by_thinking_level` — optional per-level sampling overrides mapped to `samplingParamsByThinkingLevel` in `pi`.
- `mtp_filename` / `mtp_repo` (per-mode in `modeConfig`) — enables external MTP sidecar auto-download/staging (same-repo or cross-repo) and `--spec-draft-model`.

Add the `<owner>/<model>` slug to `MODEL_SLUG` in Cell 1 of `notebooks/colab_serve.ipynb`, and run `pytest` to validate all profiles against the schema automatically.

#### Automated Model Auditing Skill (`.agents/skills/hf-gguf-colab-audit/`)
This repository ships a reusable agent skill compatible with Antigravity, Claude Code, and `pi` (`SKILL.md` + editable `references/trusted_owners.yaml` + CLI scripts):
- `scripts/discover_hf_ecosystem.py`: queries trusted HF GGUF owners in parallel and ranks `weights`, `mmproj`, `mtp`, and `ple` artifacts with user overrides (`--variant base|uncensored|any`, `--goal balanced|max_speed|max_quality|max_context`, `--extra-owners`, `--extra-repos`, `--prefer-owners`, `--prefer-repos`, `--exclude-owners`, `--strict-owners`).
- `scripts/inspect_gguf_header.py`: parses GGUF v3 headers via HTTP Range requests for exact Resident VRAM vs lazy PLE breakdowns, plus `--check-compat <mmproj|mtp|ple>` to validate cross-repo compositions.

---

## Quick Start & Client Configuration

### 1. Run on Google Colab

1. Click the **Open In Colab** badge at the top of this README.
2. Select a GPU runtime (**Runtime → Change runtime type** — L4 or A100 recommended; enable High-RAM on T4/L4 for `openuncensored/qwen4-35b-a3b` and `orcarouter/qwen4-35b-a3b`).
3. *(Optional)* Add `LLM_API_KEY` (and `HF_TOKEN` for gated repos) in Colab's **Secrets** sidebar. If `LLM_API_KEY` is omitted, an ephemeral key is generated automatically (set `MASK_API_KEY = False` in Cell 1 to print it).
4. Pick your storage/telemetry preset in **Cell 1**:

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

- `--client pi` updates `~/.pi/agent/models.json` under `providers.colab-llm` (customizable via `--provider-name`) with full `llama-server` compatibility (`supportsStore: false`, `supportsDeveloperRole: false`, `supportsReasoningEffort`, `maxTokensField: "max_tokens"`, `thinkingFormat`, `thinkingTokenBudgetField: "thinking_budget_tokens"`), `reasoning`, `thinkingLevelMap`, `input` (`["text", "image"]` for Vision profiles), `maxTokens` (default `min(16384, ctx // 2)`), and optional `samplingParamsByThinkingLevel`.
- `--profile <owner>/<model>` automatically loads Vision, reasoning, and per-level sampling metadata from the local profile YAML; explicit `--vision`, `--no-reasoning`, and `--max-tokens` flags override the profile defaults.
- `--client hermes` updates the 5 managed keys (`default`, `provider`, `base_url`, `api_key`, `context_length`) under `model:` in `~/.hermes/config.yaml` and warns if `context_length < 64000`.
- `--client dsh` (also included in `--client all`) atomically updates `~/.dsh/.credentials.yaml` (`version: 1`, `refs.<PROVIDER>_API_KEY`, preserving existing `records` and `refs`) and `~/.dsh/profiles/{web,desktop}/cordis.patch.yml` (under `llm-pi-ai.config.providers.<provider_name>`, preserving other providers and `!!js` tags; override `$DSH_HOME` with `--dsh-home`).
- **Any OpenAI-compatible SDK:** point `base_url` to `https://<your-tunnel>.trycloudflare.com/v1`, set `api_key` to your session key, and use the model alias printed in Cell 4.

---

## Telemetry, Metrics & Zero-Overhead Mode

When `ENABLE_ANALYTICS = True`, `SessionLogManager` writes structured, redacted telemetry under `/content/logs/<run_id>/` (and mirrors it to `/content/drive/MyDrive/colab-llm/logs/runs/<run_id>/` when `LOG_STORAGE == "drive"`):

- **`requests_metrics.jsonl`** — one JSON record per inference request (`schema_version: 1`): `endpoint`, `model`, `stream`, `status_code`, `ttft_ms` (triggered on first `content`, `reasoning_content`, `tool_calls`, `function_call`, or `text` chunk), `total_duration_ms`, `cached_input_tokens`, `prompt_eval_tokens`, `input_tokens_total`, `output_tokens`, `cache_hit_rate_pct`, `prompt_eval_ms`, `eval_ms`, `prompt_eval_tok_s`, `eval_tok_s`, `finish_reason`, `client_disconnected`.
- **`run_summary.json`** — session metadata, static `hardware` profile (CPU, RAM, GPU, disk), `resource_snapshots` (`startup`, `after_server_ready`, `before_stop`), redacted `llama_cmd`, per-phase startup timings (`cell0_bootstrap`, `llama_bin`, `cloudflared_bin`, `tunnel_prestart`, `model_download`, `model_stage`, `cell3_total`, `server_ready`, `tunnel_auth`, `cell4_total`), runtime counters (`server_restarts`, `tunnel_restarts`, `proxy_restarts`, `upstream_errors`, `sse_keepalives`, `client_disconnects`), parsed `llama_metrics` (including MTP `mtp_accepted_tokens_total`, `mtp_generated_tokens_total`, `mtp_acceptance_rate_avg`, `mtp_mean_len_avg`), and aggregated `request_metrics`.
- **Automatic RAM-aware tuning** — `detect_system_ram_gb()` automatically injects `--cache-ram 0` on low-RAM runtimes (`< 24 GB`, e.g. Colab Free T4) and runs `prewarm_ple_page_cache()` for `--ple` tables on High-RAM runtimes (`>= size_gb + 16 GB`).
- **`runs_index.jsonl`** — append-only cross-run index written at `startup` and `final` sync when `LOG_STORAGE == "drive"`.
- **`session_events.jsonl`** — timestamped lifecycle and timing events.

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
├── .agents/skills/hf-gguf-colab-audit/ # Public agent skill for cross-repo HF GGUF & Colab tier audits
├── .github/workflows/test.yml      # GitHub Actions CI (pytest, notebook AST/outputs, skill CLI checks)
├── LICENSE                         # MIT License
├── pyproject.toml                  # Package metadata, dependencies, pytest config
├── notebooks/
│   └── colab_serve.ipynb           # 7-cell Google Colab serving notebook (Cell 0 -> Cell 6)
├── profiles/
│   ├── schema.json                 # JSON Schema (Draft 2020-12) for model profiles
│   ├── ista-daslab/                # ISTA-DASLab HF owner profiles (qwen4-35b-a3b-gsq-rco)
│   ├── openuncensored/             # OpenUncensored HF owner profiles (qwen4-35b-a3b)
│   ├── orcarouter/                 # orcarouter HF owner profiles (qwen4-35b-a3b)
│   ├── davidau/                    # DavidAU HF owner profiles (inkling-2-mini-26b, qwen3.8-27b-coder-mtp, glm-4.7-flash)
│   ├── mradermacher/               # mradermacher HF owner profiles (deepseek-v4-pro-qwen3.5-9b-heretic)
│   └── huihui-ai/                  # huihui-ai HF owner profiles (glm-5.3-flash, deepseek-v4-flash-vision)
├── scripts/
│   └── update_clients.py           # Cross-platform CLI to update local pi & Hermes configs
├── src/colab_llm/
│   ├── binaries.py                 # llama-server & cloudflared resolution, CUDA check, CMake fallback
│   ├── client_config.py            # Atomic JSON/YAML updaters for pi & Hermes Agent
│   ├── hardware.py                 # nvidia-smi parser & GPU tier/CUDA arch classifier
│   ├── logging_mgr.py              # SessionLogManager, secret redaction, metrics aggregation, zip export
│   ├── profiles.py                 # YAML profile loader, JSON Schema validator, resolver
│   ├── proxy.py                    # Stdlib HTTP/SSE KeepaliveProxyServer & telemetry collector
│   ├── secrets_mgr.py              # Colab Secrets / env / CSPRNG secret loader & redactor
│   ├── autotune.py                 # Pure runtime auto-tuning for lazy-mode, load-mode, cache-ram & threads
│   ├── server.py                   # llama-server CLI builder, env setup, launcher & healthcheck
│   ├── storage.py                  # HF GGUF single/split resolver, hf_xet download & SSD staging
│   └── tunnel.py                   # cloudflared Quick Tunnel launcher, auth verifier & SessionWatchdog
└── tests/                          # Unit test suite (10 test modules, 1:1 with src/colab_llm/)
```

**Tech Stack:** Python 3.10+, `llama.cpp` (`llama-server`), `cloudflared`, `huggingface_hub` + `hf_xet`, `PyYAML`, `jsonschema`, `uv`, `pytest`.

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
- **[`cloudflared`](https://github.com/cloudflare/cloudflared)** — Apache-2.0 License
- **GGUF model weights on Hugging Face** — subject to each model's and author's respective license
- **Google Colab** — subject to the [Google Colab Terms of Service](https://research.google.com/colaboratory/faq.html)
