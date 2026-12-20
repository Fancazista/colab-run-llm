---
name: hf-gguf-colab-audit
description: Use when auditing a Hugging Face GGUF model or base model ecosystem to design optimal llama-server configurations, cross-repo compositions (weights + mmproj + mtp + ple), exact VRAM/RAM/SSD budgets, or MoE CPU-offload rules across Google Colab GPU tiers.
license: MIT
compatibility: Requires Python 3.10+ (with PyYAML for discovery) and network access to Hugging Face Hub and GitHub. Scripts automatically resolve `HF_TOKEN` from the environment, a gitignored `.env` file, or `~/.cache/huggingface/token`.
metadata:
  author: "Samuele Lucariello (@Fancazista)"
  repository: "https://github.com/Fancazista/colab-run-llm"
  version: "2.0.0"
---

# Hugging Face GGUF & Colab GPU Tier Audit (v2)

## Overview

Design empirically verified, cross-repo `llama-server` configurations across all 6 Google Colab GPU tiers (`t4_16gb`, `v100_16gb`, `l4_24gb`, `a100_40gb`, `a100_80gb`, `h100_80gb`). Never guess VRAM from disk size or rely on outdated blog posts: discover the full HF ecosystem, inspect binary GGUF v3 headers, and verify flags against `ggml-org/llama.cpp` `master`.

## 5-Phase Workflow

### Phase 1A: Cross-Repo Ecosystem Discovery
1. Run the bundled discovery script against `references/trusted_owners.yaml` (which includes both trusted `owners` and curated `trusted_repos` from `profiles/`):
   ```bash
   uv run --no-project --with pyyaml python .agents/skills/hf-gguf-colab-audit/scripts/discover_hf_ecosystem.py \
     --query "<BaseModel>" --variant any|base|uncensored --goal balanced|max_speed|max_quality|max_context
   ```
   - Supports `--extra-owners`, `--extra-repos`, `--prefer-owners`, `--prefer-repos`, `--exclude-owners`, `--strict-owners`.
   - **Variant safety rule:** when `--variant uncensored` is requested, never substitute base censored weights; base repos remain eligible only for auxiliary `mmproj` / `ple` artifacts.

### Phase 1B: GGUF Header & Cross-Repo Compatibility Audit
1. Run the header parser on each candidate quant and sidecar (`mmproj`, `mtp-*`, `ngram-*`/`--ple`):
   ```bash
   python .agents/skills/hf-gguf-colab-audit/scripts/inspect_gguf_header.py <owner/repo> <file1.gguf> [file2.gguf ...]
   ```
2. For any cross-repo composition (`weights` from repo A + `mmproj`/`mtp`/`ple` from repo B), run:
   ```bash
   python .agents/skills/hf-gguf-colab-audit/scripts/inspect_gguf_header.py --check-compat <mmproj|mtp|ple> <target_repo> <target_file> <aux_repo> <aux_file>
   ```
   - `mmproj`: safe across quants/abliterations if `projection_dim == embedding_length` (prefer `F16` over `BF16` on T4/V100).
   - `mtp`: safe across quants of the same base checkpoint; warn on heavy fine-tunes/merges.
   - `--ple` (`ngram-*`): **only** safe across quants of the exact same base checkpoint.
3. Record exact values: Disk size (total SSD `/content` required), Resident VRAM (excluding lazy PLE tables), System RAM required (CPU-offloaded experts + overhead), `block_count`, `full_attention_interval`, `head_count_kv`, `head_dim`, `ffn_*_exps` MiB/layer, and author-recommended sampling.

### Phase 2: `llama.cpp` `master` Source Verification
Fetch raw files from `https://raw.githubusercontent.com/ggml-org/llama.cpp/master/` (`common/arg.cpp`, `common/speculative.cpp`, `tools/server/server-context.cpp`) to verify:
- `--ple <file>` / `--shard <file>` (split n-gram/PLE sidecar)
- `--n-cpu-moe <N>` (`-ncmoe`, offloads first N MoE layers cleanly without touching `blk.40` MTP) vs `-ot`
- `--no-mmproj-offload` (runs Vision encoder on CPU, saving ~1.1 GiB VRAM on 16GB/24GB tiers)
- `--load-mode mmap|dio|none` + `--lazy-mode on|auto|off` (`lazy-mode` requires `mmap`; never force `dio` when `--ple` is active)
- `--cache-ram 0` (prevents System RAM spikes on 12.7 GB Colab Free T4 or heavy hybrid tiers)
- `-ub <64|128|256|512>` (reduces compute buffer VRAM at ≥256K–1M context)
- `--spec-draft-model`, `--spec-type draft-mtp`, `--spec-draft-n-max`, `--kv-unified`, `--no-warmup`

### Phase 3: Colab-Aware VRAM, System RAM & SSD Budget Math
| Tier | Usable VRAM | Target Anti-OOM Margin | Typical Colab RAM |
|---|---:|---:|---|
| `t4_16gb` | `15.0 GiB` | `>= 2.0 GiB` | 12.7 GB Free / 51 GB High-RAM |
| `v100_16gb` | `16.0 GiB` | `>= 2.0 GiB` | 51 GB High-RAM |
| `l4_24gb` | `22.5 GiB` | `>= 2.0 GiB` | 53 GB |
| `a100_40gb` | `39.5–40.0 GiB` | `>= 2.5 GiB` | 83 GB |
| `a100_80gb` / `h100_80gb` | `79.5–80.0 GiB` | `>= 3.0 GiB` | 167 GB |

- **Runtime Auto-Tuning Rule (Never Hardcode):** `--lazy-mode`, `--cache-ram`, `--load-mode`, `-t`, and `-tb` are computed dynamically at runtime by `src/colab_llm/autotune.py` from real `available_ram_gb`, `physical_cores`, `ple_size_gb`, `use_drive`, and CPU offload flags. Do **not** hardcode these flags in profile YAML `extra_flags` (except when a specific model architecture strictly requires an override).
- **System RAM Rule:** if `Offloaded_Weights + Overhead > 9.5 GiB`, mark tier as `Requires Colab High-RAM`. On Free T4 (`12.7 GB`), `autotune.py` automatically sets `--cache-ram 0` and `--lazy-mode on`. On High-RAM tiers (`>= 51 GB`) with `--ple`, `autotune.py` sets `--lazy-mode off` and proportional `--cache-ram` (`4096`–`16384`). PLE page-cache prewarming is not used because `llama-server` already reads PLE tensors eagerly when `lazy_mode == "off"`.
- **Vision Rule (16GB/24GB):** prefer `--no-mmproj-offload` when VRAM margin is tight (~1.1 GiB saved, zero penalty on text turns).
- **MTP & Bandwidth Rule:** L4 (`300 GB/s`) decode is memory-bandwidth-bound; Full-GPU + `mtp-Q8_0` (`n-max 3` single, `2` parallel) always beats CPU MoE offload. Disable MTP when `> 30%` of MoE expert layers are on CPU.
- **Prefill & Ultra-Long Context Rule:** use `-b 2048 -ub 512` on L4 (`262K`, or `-ub 256` if VRAM margin `< 2.5 GiB` or with `MTP`; never `-ub 1024` on L4 when margin `< 3.0 GiB` as `compute pp buffers` scale linearly with `-ub` and can exceed `1 GiB`) and `-b 4096 -ub 1024` on A100/H100; lower `-ub` (`256`/`128`/`64`) and evaluate `-ctk q4_0 -ctv q4_0` with `-fa on` at `>= 524K–1M` context.

### Phase 4 & 5: Codebase Audit & Deliverable
Inspect `profiles/schema.json`, `src/colab_llm/{profiles,storage,server}.py`, and `notebooks/colab_serve.ipynb` with exact `file:line` citations, then output: (1) Cross-Repo Inventory Table, (2) Verified `llama-server` Flag Matrix, (3) Tier × Mode Optimization Matrix (VRAM + System RAM + SSD), (4) Atomic TDD Plan, (5) Accountability & Risks.
