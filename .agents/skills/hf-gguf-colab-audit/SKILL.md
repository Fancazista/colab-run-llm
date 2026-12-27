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

# Hugging Face GGUF and Colab GPU tier audit (v2)

## Overview

Design cross-repo `llama-server` configurations for all 6 Google Colab GPU tiers: `t4_16gb`, `v100_16gb`, `l4_24gb`, `a100_40gb`, `a100_80gb`, and `h100_80gb`. Do not guess VRAM from disk size or rely on old blog posts. Discover the Hugging Face ecosystem, inspect binary GGUF v3 headers, and check flags against `ggml-org/llama.cpp` `master`.

## 5-phase workflow

### Phase 1A. Cross-repo ecosystem discovery
1. Run the discovery script against `references/trusted_owners.yaml`, which holds trusted `owners` and `trusted_repos` from `profiles/`:
   ```bash
   uv run --no-project --with pyyaml python .agents/skills/hf-gguf-colab-audit/scripts/discover_hf_ecosystem.py \
     --query "<BaseModel>" --variant any|base|uncensored --goal balanced|max_speed|max_quality|max_context
   ```
   - Supports `--extra-owners`, `--extra-repos`, `--prefer-owners`, `--prefer-repos`, `--exclude-owners`, and `--strict-owners`.
   - Variant safety rule. When the user requests `--variant uncensored`, never substitute base censored weights. Use base repos only for auxiliary `mmproj` and `ple` artifacts.

### Phase 1B. GGUF header and cross-repo compatibility audit
1. Run the header parser on each candidate quant and sidecar (`mmproj`, `mtp-*`, `ngram-*`, or `--ple`):
   ```bash
   python .agents/skills/hf-gguf-colab-audit/scripts/inspect_gguf_header.py <owner/repo> <file1.gguf> [file2.gguf ...]
   ```
2. For any cross-repo composition combining `weights` from repo A with `mmproj`, `mtp`, or `ple` from repo B, run:
   ```bash
   python .agents/skills/hf-gguf-colab-audit/scripts/inspect_gguf_header.py --check-compat <mmproj|mtp|ple> <target_repo> <target_file> <aux_repo> <aux_file>
   ```
   - `mmproj`: safe across quants and abliterations if `projection_dim == embedding_length`. Prefer `F16` over `BF16` on T4 and V100.
   - `mtp`: safe across quants of the same base checkpoint. Warn on heavy fine-tunes or merges.
   - `--ple` (`ngram-*`): safe only across quants of the exact same base checkpoint.
3. Record exact values: disk size for total SSD under `/content`, resident VRAM excluding lazy PLE tables, system RAM for CPU-offloaded experts and overhead, `block_count`, `full_attention_interval`, `head_count_kv`, `head_dim`, `ffn_*_exps` MiB per layer, and author-recommended sampling.

### Phase 2. `llama.cpp` `master` source verification
Fetch raw files from `https://raw.githubusercontent.com/ggml-org/llama.cpp/master/` (`common/arg.cpp`, `common/speculative.cpp`, `tools/server/server-context.cpp`) to verify:
- `--ple <file>` and `--shard <file>` for split n-gram and PLE sidecars.
- `--n-cpu-moe <N>` (`-ncmoe`) offloads the first `N` MoE layers without touching `blk.40` MTP. Compare this with `-ot`.
- `--no-mmproj-offload` runs the vision encoder on CPU and saves about 1.1 GiB of VRAM on 16GB and 24GB tiers.
- `--load-mode mmap|dio|none` and `--lazy-mode on|auto|off`. `lazy-mode` requires `mmap`. Never force `dio` when `--ple` is active.
- `--cache-ram 0` prevents system RAM spikes on 12.7 GB Colab Free T4 or hybrid offload tiers.
- `-ub <64|128|256|512>` reduces compute buffer VRAM at 256K to 1M context.
- `--spec-draft-model`, `--spec-type draft-mtp`, `--spec-draft-n-max`, `--kv-unified`, and `--no-warmup`.

### Phase 3. Colab-aware VRAM, system RAM, and SSD budget math
| Tier | Usable VRAM | Target Anti-OOM Margin | Typical Colab RAM |
|---|---:|---:|---|
| `t4_16gb` | `15.0 GiB` | `>= 2.0 GiB` | 12.7 GB Free / 51 GB High-RAM |
| `v100_16gb` | `16.0 GiB` | `>= 2.0 GiB` | 51 GB High-RAM |
| `l4_24gb` | `22.5 GiB` | `>= 2.0 GiB` | 53 GB |
| `a100_40gb` | `39.5 to 40.0 GiB` | `>= 2.5 GiB` | 83 GB |
| `a100_80gb` / `h100_80gb` | `79.5 to 80.0 GiB` | `>= 3.0 GiB` | 167 GB |

- Runtime auto-tuning rule. Do not hardcode `--lazy-mode`, `--cache-ram`, `--load-mode`, `-t`, or `-tb` in profile YAML `extra_flags` unless a model architecture requires an override. `src/colab_llm/autotune.py` computes these flags at runtime from real `available_ram_gb`, `physical_cores`, `ple_size_gb`, `use_drive`, and CPU offload flags.
- System RAM rule. If `Offloaded_Weights + Overhead > 9.5 GiB`, mark the tier as `Requires Colab High-RAM`. On Free T4 with 12.7 GB RAM, `autotune.py` sets `--cache-ram 0` and `--lazy-mode on`. On High-RAM tiers with at least 51 GB RAM and `--ple`, `autotune.py` sets `--lazy-mode off` and proportional `--cache-ram` between `4096` and `16384`. Do not prewarm the PLE page cache, because `llama-server` reads PLE tensors eagerly when `lazy_mode == "off"`.
- Vision rule for 16GB and 24GB tiers. Prefer `--no-mmproj-offload` when VRAM margin is tight. It saves about 1.1 GiB with zero penalty on text turns.
- MTP and bandwidth rule. L4 decode at 300 GB/s is memory-bandwidth-bound. Full-GPU placement with `mtp-Q8_0` (`n-max 3` single, `2` parallel) beats CPU MoE offload. Disable MTP when more than 30% of MoE expert layers run on CPU.
- Prefill and ultra-long context rule. Use `-b 2048 -ub 512` on L4 at 262K context, or `-ub 256` if VRAM margin is under 2.5 GiB or with MTP. Never use `-ub 1024` on L4 when margin is under 3.0 GiB, because `compute pp buffers` scale linearly with `-ub` and can exceed 1 GiB. Use `-b 4096 -ub 1024` on A100 and H100. At 524K to 1M context, lower `-ub` to `256`, `128`, or `64`, and evaluate `-ctk q4_0 -ctv q4_0` with `-fa on`.

### Phase 4 and 5. Codebase audit and deliverable
Inspect `profiles/schema.json`, `src/colab_llm/{profiles,storage,server}.py`, and `notebooks/colab_serve.ipynb` with exact `file:line` citations. Then output: (1) cross-repo inventory table, (2) verified `llama-server` flag matrix, (3) tier-by-mode optimization matrix covering VRAM, system RAM, and SSD, (4) atomic TDD plan, and (5) accountability and risks.
