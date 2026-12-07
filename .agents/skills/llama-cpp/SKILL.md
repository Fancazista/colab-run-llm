---
name: llama-cpp
description: Use when configuring, building, benchmarking, quantizing, or troubleshooting llama.cpp (llama-server, llama-cli, llama-quantize, llama-bench, llama-imatrix, llama-rpc, llama-mtmd, llama-perplexity, llama-fit-params) — including CLI flags, env vars, GPU/MoE offloading, speculative decoding, KV cache, router/preset mode, multimodal, function calling, or hardware backends.
---

# llama.cpp Complete Reference

Complete offline mirror of `ggml-org/llama.cpp` documentation and CLI definitions (pinned to upstream commit `5c28615b8266246ce5859320fad5ca622682e4aa`). Contains all 56 `docs/` markdown files, `tools/server/README.md`, 21 additional tool READMEs, and all 368 CLI flag definitions + 164 environment variables extracted directly from `common/arg.cpp`.

## Core Rule: Verify Against Local References

**Never guess a flag, env var, default value, or claim a feature does not exist from memory.**
`llama.cpp` adds and renames flags rapidly (e.g., `--moe-cache-mib`, `--fit`, `--models-preset`, `--kv-unified-per-slot`, `-lm`). Always check `references/cli-flags-complete.md` (grep for the flag or keyword) or open the specific topic file in `references/` before answering or writing a command.

## Quick Reference Router

| Task / Question | Read This File |
|---|---|
| Any CLI flag, short alias, `LLAMA_ARG_*` env var, or tool applicability | `references/cli-flags-complete.md` |
| `llama-server` setup, HTTP/OpenAI/Anthropic endpoints, slots, router mode, auth, CORS, metrics | `references/server.md` |
| Router mode & multi-model `presets.ini` configuration | `references/docs/preset.md` + `references/server.md` |
| Automatic VRAM/RAM parameter fitting (`--fit`, `llama-fit-params`) | `references/tools/fit-params.md` + `references/cli-flags-complete.md` |
| MoE CPU offloading (`-cmoe`, `-ncmoe`, `-ot`) & MoE GPU expert cache (`--moe-cache-mib`) | `references/docs/moe-cache.md` |
| Multi-GPU split modes (`-sm layer/row/none`), tensor split (`-ts`), RPC | `references/docs/multi-gpu.md` + `references/tools/rpc.md` |
| Speculative decoding (draft model, n-gram, lookup cache) | `references/docs/speculative.md` |
| Function calling / tool use / chat templates / autoparser | `references/docs/function-calling.md` + `references/docs/autoparser.md` |
| Structured outputs / GBNF grammars / `llguidance` | `references/docs/llguidance.md` |
| Quantization (`llama-quantize`) & importance matrix (`llama-imatrix`) | `references/tools/quantize.md` + `references/tools/imatrix.md` |
| Benchmarking (`llama-bench`, `llama-batched-bench`, server bench) | `references/tools/llama-bench.md` + `references/tools/batched-bench.md` |
| Perplexity & KL-divergence evaluation | `references/tools/perplexity.md` |
| Multimodal (vision/audio via `llama-mtmd` & `llama-server`) | `references/docs/multimodal.md` + `references/tools/mtmd.md` |
| Building from source (CMake, CUDA, ROCm, Vulkan, Metal, SYCL, OpenCL, CPU) | `references/docs/build.md` |
| Prebuilt binaries, package managers, Docker images | `references/docs/install.md` + `references/docs/docker.md` |
| Token generation performance tuning | `references/docs/development/token_generation_performance_tips.md` |

## Complete Reference Directory

### 1. CLI & Server
- `references/cli-flags-complete.md` — Every CLI flag, short flag, value hint, `LLAMA_ARG_*` env var, and `LLAMA_EXAMPLE_*` scope from `common/arg.cpp` (368 options, 164 env vars).
- `references/server.md` — Full `tools/server/README.md` (API endpoints, OpenAI/Anthropic compatibility, streaming, slots, KV cache, router mode, metrics, embeddings, reranking, LoRA, multimodal).
- `references/tools/server-dev.md` — Server architecture and developer notes.
- `references/tools/server-bench.md` & `references/tools/server-bench-speed-bench.md` — Server benchmarking suites.
- `references/tools/server-tests.md` — Server test harness.

### 2. Core Features & Optimization (`references/docs/`)
- `references/docs/install.md` — Installing prebuilt releases (`brew`, `winget`, `nix`, binaries).
- `references/docs/build.md` — Complete CMake build flags for all backends and platforms.
- `references/docs/build-profiling.md` — Build profiling and compiler flags.
- `references/docs/docker.md` — Official Docker images (`full`, `server`, `light`, CUDA/ROCm/Vulkan/Intel).
- `references/docs/models.md` — Supported model architectures and GGUF metadata.
- `references/docs/preset.md` — Preset INI configuration format (`--models-preset`).
- `references/docs/multi-gpu.md` — Multi-GPU strategies, split modes, and device selection.
- `references/docs/moe-cache.md` — MoE expert GPU cache (`--moe-cache-mib`, `--moe-cache-cpu-share`, `LLAMA_MOE_CACHE_DIRECT_IO`, `scripts/moe-cache-tune.py`).
- `references/docs/speculative.md` — Speculative decoding modes, draft models, and tuning.
- `references/docs/function-calling.md` — Tool/function calling formats, Jinja templates, and server integration.
- `references/docs/autoparser.md` — PEG/autoparser for reasoning + tool call extraction.
- `references/docs/llguidance.md` — `llguidance` constrained decoding integration.
- `references/docs/completions.md` — Shell tab-completion setup.
- `references/docs/ops.md` — GGML operator support matrix overview.
- `references/docs/tts-norm-patterns.md` — TTS text normalization patterns.
- `references/docs/android.md` & `references/docs/xcframework.md` — Mobile builds (Android / Apple XCFramework).
- `references/docs/build-riscv64-spacemit.md` & `references/docs/build-s390x.md` — RISC-V & s390x builds.
- `references/docs/release.md` — Release process.

### 3. Hardware Backends (`references/docs/backend/`)
- `CUDA-FEDORA.md` — CUDA on Fedora.
- `SYCL.md` — Intel SYCL / oneAPI.
- `OPENCL.md` — OpenCL backend (including Adreno/Qualcomm).
- `OPENVINO.md` — Intel OpenVINO backend.
- `CANN.md` — Huawei Ascend CANN backend.
- `AOCL.md` & `ZenDNN.md` — AMD CPU libraries.
- `BLIS.md` — BLIS CPU backend.
- `ET.md` — Esperanto backend.
- `zDNN.md` — IBM zDNN backend.
- `VirtGPU.md`, `VirtGPU/configuration.md`, `VirtGPU/development.md` — VirtGPU / Venus passthrough.
- `snapdragon/README.md`, `snapdragon/linux.md`, `snapdragon/windows.md`, `snapdragon/developer.md` — Qualcomm Snapdragon / Hexagon.

### 4. Multimodal & Audio (`references/docs/multimodal/`)
- `references/docs/multimodal.md` — Multimodal overview (`--mmproj`, image/audio input).
- Model-specific guides: `gemma3.md`, `glmedge.md`, `granitevision.md`, `llava.md`, `MobileVLM.md`, `minicpmv2.5.md`, `minicpmv2.6.md`, `minicpmo2.6.md`, `minicpmv4.0.md`, `minicpmo4.0.md`, `minicpmv4.5.md`, `minicpmv4.6.md`, `minicpmv4.7.md`, `tts.md`.

### 5. CLI Tools (`references/tools/`)
- `cli.md` — Interactive `llama-cli`.
- `completion.md` — `llama-completion` (legacy/non-interactive completion CLI).
- `quantize.md` — `llama-quantize` (quantization types, `--imatrix`, `--output-tensor-type`, `--token-embedding-type`, `--tensor-type`, `--leave-output-tensor`).
- `imatrix.md` — `llama-imatrix` (computing importance matrices, chunking, output formats).
- `llama-bench.md` — `llama-bench` (pp/tg microbenchmarking, sweep flags, CSV/JSON/Markdown output).
- `batched-bench.md` — `llama-batched-bench` (parallel batch throughput).
- `perplexity.md` — `llama-perplexity` (PPL, KL-divergence, HellaSwag, WinoGrande, MMLU).
- `fit-params.md` — `llama-fit-params` (auto-fitting `-ngl`, `-c`, `-ot` to available VRAM).
- `rpc.md` — `rpc-server` & `--rpc` distributed inference across machines.
- `mtmd.md` & `mtmd-dev.md` — `llama-mtmd-cli` multimodal CLI and libmtmd internals.
- `cvector-generator.md` — Control vector generation.
- `export-lora.md` — Merging/exporting LoRA adapters to GGUF.
- `gguf-split.md` — Splitting/merging multi-part GGUF files.
- `tts.md` — `llama-tts` text-to-speech tool.
- `tuning.md` & `results.md` — Tuning utilities and result scripts.

### 6. Development (`references/docs/development/`)
- `token_generation_performance_tips.md` — Performance optimization checklist.
- `HOWTO-add-model.md` — Adding a new model architecture.
- `parsing.md` — Chat/tool output parsing internals.
- `debugging-tests.md` — Running and debugging CTest suites.

## Common Mistakes

- **Assuming MoE expert caching does not exist**: `llama.cpp` has native GPU MoE expert caching via `--moe-cache-mib N` and `--moe-cache-cpu-share F` (see `references/docs/moe-cache.md`), distinct from `-cmoe`/`-ncmoe`/`-ot`.
- **Confusing `-b` and `-ub`**: `-b` (`--batch-size`) is the *logical* max batch size; `-ub` (`--ubatch-size`) is the *physical* max batch size per forward pass.
- **Wrong `-fa` syntax**: Flash Attention takes `-fa on|off|auto` (not a bare boolean in recent versions; check `references/cli-flags-complete.md`).
- **Ignoring `-ot` evaluation order**: `--override-tensor` (`-ot "<regex>=<buffer_type>"`) is evaluated in order (first match wins); unmatched tensors fall back to `-ngl`.
- **Quantizing embeddings/output blindly**: Always verify `--token-embedding-type` and `--output-tensor-type` in `references/tools/quantize.md` when using `--imatrix`.
