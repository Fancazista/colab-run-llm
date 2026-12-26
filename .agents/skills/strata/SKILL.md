---
name: strata
description: Use when configuring, installing, benchmarking, or troubleshooting Strata (niko1221/strata) — including strata launch, engine binary CLI flags, model families and quantizations (Qwen3.8-Flash-Next, Qwen3.6-35B-A3B, Qwen4-35B, DeepSeek-V4.1-Flash, Muse-Glimmer-1.5, NemoChonk-Nano-95B, Inkling, Ling32, Hy4.1-Flash, ISTA-DASLab, Unsloth, Gyro, NVFP4), STRATA_* engine env vars, VRAM/RAM/SSD memory tiering, KV cache, batching, multi-GPU, older GPUs (V100/SM70, Pascal), CUDA/HIP/SYCL/Metal backends, or OpenAI/Anthropic API serving.
---

# Strata Complete Reference

Complete offline mirror of `niko1221/strata` documentation and CLI/settings definitions (pinned to upstream commit `464a7bde8c67caf98a65a971fa8bc9856720941c`, tag `v0.2.44`). Contains 73 curated docs + 2 data JSONs (`data/capabilities.json`, `data/release.json`), all **377** engine binary CLI flags extracted from primary `engine/src/*/*_main*.cpp` entrypoints, all **84** `strata launch` + **265** `strata` CLI flags + **72** launcher settings extracted from `terminal/strata_cli/` and `terminal/data/settings-register.json`, and all **1,399** active `STRATA_*` environment variables (`default`, `opt-in`, `rollback`).

## Core Rule: Verify Against Local References

**Never guess a CLI flag, `STRATA_*` env var, model family selector, provider preference, default value, or hardware limit from memory.**
Strata evolves rapidly across multiple engine binaries (`concurrent`, `q36`, `q4lite`, `inkling2`, `ling32`, `hy4flash`, `dsv41`, `glimmer`, `nemochonk`) and hardware backends (NVIDIA CUDA, AMD HIP, Intel Arc SYCL, Apple Metal). Always grep `references/cli-flags-terminal.md`, `references/cli-flags-engine.md`, or `references/env-vars-complete.md` — or open the specific topic file in `references/docs/` — before answering, sizing a model, or writing a launch command.

## Quick Reference Router

| Task / Question | Read This File |
|---|---|
| `strata launch` flags, subcommands, and launcher settings | `references/cli-flags-terminal.md` |
| Direct engine binary CLI flags (`--serve`, `--batch`, `--vram-elastic`, `--peer-device`, etc.) | `references/cli-flags-engine.md` |
| Any `STRATA_*` engine env var, type, default, status, and backend applicability | `references/env-vars-complete.md` |
| Product facts, model families, provider preference order, API URLs, `strata connect` | `references/docs/AI_REFERENCE.md` |
| Installing Strata (app, Terminal, Linux/Windows/macOS, engine downloads) | `references/docs/INSTALL.md` + `references/docs/AI_SETUP.md` |
| Building from source or running in Docker | `references/docs/SOURCE_INSTALL.md` + `references/docs/DOCKER.md` |
| Terminal workflow, `strata launch --plan` / `--set`, and live telemetry | `references/docs/TERMINAL_LAUNCH.md` + `references/docs/TERMINAL.md` |
| Supported models, memory/disk sizing (`#will-it-fit`), and quantization packs | `references/docs/models/MODELS.md` + `references/docs/models/QUANTS.md` |
| Hardware capability matrix (which model runs on which GPU/OS) | `references/docs/CAPABILITIES.md` |
| Architecture, VRAM/RAM/SSD tiering, and engine internals | `references/docs/HOW_IT_WORKS.md` + `references/docs/DETAILS.md` |
| Continuous batching, parallel slots, and decode/prefill scheduling | `references/docs/tuning/BATCHING.md` + `references/docs/tuning/SPLIT_SERVE.md` |
| VRAM elasticity, KV cache (`STRATA_KVA`), KV prefetch, and prompt caching | `references/docs/tuning/VRAM_ELASTIC.md` + `references/docs/tuning/KVA.md` + `references/docs/tuning/KV_PREFETCH.md` |
| Disjoint expert cache, batched DMA, exchange rotation, expert decoding | `references/docs/tuning/DISJOINT_EXPERT_CACHE.md` + `references/docs/tuning/BATCHED_DMA.md` + `references/docs/tuning/EXCHANGE_ROTATION.md` + `references/docs/tuning/EXPERTDEC.md` |
| NVIDIA V100 (SM70), older GPUs (Pascal/Turing), NVFP4, DGX Spark | `references/docs/backend/NVIDIA_V100.md` + `references/docs/backend/OLDER_GPUS.md` + `references/docs/models/NVFP4.md` + `references/docs/backend/DGX_SPARK_LINUX.md` |
| Multi-GPU and secondary GPU setups | `references/docs/backend/MULTI_GPU.md` + `references/docs/backend/SECOND_GPU.md` |
| AMD HIP / Radeon / Strix Halo / 780M tuning | `references/docs/backend/AMD_HIP.md` + `references/docs/backend/AMD_HIP_PERFORMANCE.md` + `references/docs/backend/STRIX_HALO.md` |
| Intel Arc / SYCL & Apple Silicon / Metal | `references/docs/backend/INTEL_ARC.md` + `references/docs/backend/MAC.md` |
| Multimodal images, MCP server, `llama-swap`, deterministic mode | `references/docs/serving/IMAGES.md` + `references/docs/serving/MCP_SERVER.md` + `references/docs/serving/LLAMA_SWAP.md` + `references/docs/serving/DETERMINISTIC.md` |
| Benchmarking protocol and community measurements | `references/docs/BENCHMARK_PROTOCOL.md` + `references/docs/COMMUNITY_BENCHMARKS.md` |
| Troubleshooting errors and common runtime issues | `references/docs/TROUBLESHOOTING.md` |

## Complete Reference Directory

### 1. Source-Extracted CLI & Env Var References (`references/`)
- `references/cli-flags-terminal.md` — All 84 `strata launch` flags, 72 `launch_settings` register entries, and 265 top-level `strata` CLI flags extracted from `terminal/strata_cli/`.
- `references/cli-flags-engine.md` — All 377 direct engine binary CLI flags mapped to their primary engine binaries (`concurrent`, `dsv41`, `glimmer`, `hy4flash`, `inkling2`, `ling32`, `nemochonk`, `q36`, `q4lite`). Excludes the 13 static passthrough table entries in `q4lite/q4_main.cpp:135-138`.
- `references/env-vars-complete.md` — All 1,399 active `STRATA_*` env vars (`default`, `opt-in`, `rollback`) with type, default, status, backends, doc mentions, and notes.
- `references/README.md` — Upstream project overview and quickstart.
- `scripts/extract_strata.py` — Deterministic extractor (`--check` supported). Always pin refreshes to the latest tagged `Niko1221/Strata` release (currently `v0.2.44` / `464a7bde8c67caf98a65a971fa8bc9856720941c`), not un-tagged `main` commits.

### 2. Core Guides & Setup (`references/docs/`)
- `AI_REFERENCE.md` — Authoritative facts: model families, provider preference (`ISTA-DASLab` → `Unsloth` → `Gyro` → others), family selectors, API base URLs, and `strata connect` adapters.
- `AI_SETUP.md`, `INSTALL.md`, `SOURCE_INSTALL.md`, `DOCKER.md` — Installation, source builds, and Docker deployment.
- `HOW_IT_WORKS.md` & `DETAILS.md` — Tiered execution architecture (VRAM / pinned RAM / SSD) and engine internals.
- `CAPABILITIES.md` & `RELEASE_GRID.md` — Per-hardware/per-model compatibility matrix and release grid.
- `TERMINAL.md`, `TERMINAL_LAUNCH.md`, `TERMINAL_QUICKSTART.md`, `TERMINAL_TELEMETRY_FIELDS.md` — Terminal CLI, `strata launch`, and telemetry fields.
- `BENCHMARK_PROTOCOL.md` & `COMMUNITY_BENCHMARKS.md` — Standard benchmark protocol and community results.
- `TROUBLESHOOTING.md` & `SAFETY.md` — Common runtime errors and privacy/network behavior.

### 3. Models & Quantizations (`references/docs/models/`)
- `MODELS.md` & `QUANTS.md` — Model catalog, memory/disk planning rules (`#will-it-fit`), and quantization tradeoffs.
- `QWEN36.md`, `QWEN4_35B.md`, `DEEPSEEK41.md`, `DEEPSEEK_MAC.md`, `HY4_FLASH.md`, `NEMOCHONK.md` — Model family guides.
- `GYRO.md`, `NVFP4.md`, `ORCA.md`, `ORCA_Q4_K_S.md`, `UNSLOTH_Q4.md`, `UNSLOTH_Q6.md` — Provider and quantization pack guides.
- `INKLING_KV.md`, `INKLING_SM120.md`, `INKLING_TURBO.md` — Inkling KV cache, SM120, and Turbo specifics.

### 4. Performance, Memory Tiering, Caching & Batching (`references/docs/tuning/`)
- `BATCHING.md`, `SPLIT_ENGINE.md`, `SPLIT_SERVE.md` — Continuous batching, parallel slots, and split serving.
- `BATCHED_DMA.md`, `DISJOINT_EXPERT_CACHE.md`, `EXCHANGE_ROTATION.md`, `EXPERTDEC.md` — Expert caching, DMA batching, and expert decoding.
- `KVA.md`, `KV_PREFETCH.md`, `VRAM_ELASTIC.md` — KV cache approximation (`STRATA_KVA`), KV prefetching, and elastic VRAM (`POST /v1/vram`).
- `MESSAGE_BOUNDARY_CACHE.md`, `PROMPT_CACHE_TAIL.md` — Prompt/message boundary prefix caching.
- `GDN_CONTRACT.md`, `PREFILL_HEAD_ALIAS.md`, `MMVQ_IL_TABLE.md`, `QSAROWS.md` — Kernel-level GDN, prefill, and quantization contracts.

### 5. Hardware Backends & Multi-GPU (`references/docs/backend/`)
- `MULTI_GPU.md` & `SECOND_GPU.md` — Multi-GPU tensor/expert distribution and heterogeneous second-GPU setups.
- `NVIDIA_V100.md`, `OLDER_GPUS.md`, `DGX_SPARK_LINUX.md` — Volta (`sm_70`), Pascal (`sm_60`/`sm_61`), Turing (`sm_75`), and DGX Spark (GB10).
- `AMD_HIP.md`, `AMD_HIP_PERFORMANCE.md`, `STRIX_HALO.md`, `STRIX_HALO_WINDOWS.md`, `RADEON_780M.md` — AMD ROCm/HIP and Ryzen AI Max.
- `INTEL_ARC.md`, `INTEL.md`, `INTEL_INT8_EXPERTS.md`, `A770_SPEED_SPEC.md` — Intel Arc SYCL backend and INT8 experts.
- `MAC.md` — Apple Silicon Metal backend.

### 6. Serving, Multimodal & Integrations (`references/docs/serving/`)
- `IMAGES.md`, `MCP_SERVER.md`, `MCP_IMAGES.md` — Vision/image inputs and MCP server integration.
- `LLAMA_SWAP.md`, `LOGIT_BIAS.md`, `LOOPED_ADAPTER.md`, `DETERMINISTIC.md`, `MANAGEMENT_PROTOCOL.md` — Serving integrations, logit bias, adapters, deterministic mode, and control protocol.

## Common Mistakes

- **Promoting Gyro as a fast option**: Gyro (`agentionai`) is a memory-saving fallback and is slower than ISTA-DASLab / Unsloth packs. Follow the provider preference in `references/docs/AI_REFERENCE.md`: `ISTA-DASLab` → `Unsloth` → `Gyro` → others (`swift`, `nvfp4`, `orca`).
- **Confusing `strata launch` flags with engine binary flags or `STRATA_*` env vars**: Terminal flags live in `references/cli-flags-terminal.md`, direct engine binary flags in `references/cli-flags-engine.md`, and engine tuning switches in `references/env-vars-complete.md` (passed via env or `strata launch --set NAME=value`).
- **Assuming every GPU supports every model/quant**: Always verify `references/docs/CAPABILITIES.md` (e.g., `NVFP4` is NVIDIA-only; `Qwen3.6-35B-A3B` does not run on Intel Arc or Apple Silicon; V100/SM70 and Pascal require CUDA 12 engine via `STRATA_CUDA=12`).
- **Double-counting unified memory or confusing download vs runtime footprint**: RAM, VRAM, unified memory, download size, and temporary conversion space are distinct; check `references/docs/models/MODELS.md#will-it-fit`.
- **Using wrong Anthropic vs OpenAI base URLs**: Default local server is `http://127.0.0.1:8080` — OpenAI endpoints use base `http://127.0.0.1:8080/v1` (`/v1/chat/completions`, `/v1/responses`), while Anthropic Messages uses base `http://127.0.0.1:8080` (`POST /v1/messages`).
- **Assuming `conversation_cache` uses VRAM or has a Qwen4 CLI flag**: `conversation_cache` sits in host RAM, sized by `STRATA_PLE_AUTO_RAM`, not VRAM. The `--conversation-cache-*` CLI flags exist only on `inkling2` and `hy4flash`, not `qwen4`. Reducing it does not free VRAM for evicted experts.
- **Assuming Hy4-Flash is still `.strata`-first or missing new `v0.2.44` families**: `hy4-flash` now defaults to Tencent `Hy4.1-Flash` AngelSlim GGUFs (legacy local `Hy4.0 .strata` packs stay read-only). `v0.2.44` also adds `glimmer` (`meta-models/Muse-Glimmer-1.5-30B`), `nemochonk` (`mistralai/NemoChonk-Nano-95B-A7B-Preview`), and `deepseek41` (`deepseek-ai/DeepSeek-V4.1-Flash-1214`), plus `--vision-mode` and `--vram-reserve-mib` on `strata launch`. Upstream has no `mistral5` or `glm5next` family selector (Mistral 5 / NemoChonk is keyed under `nemochonk`).
