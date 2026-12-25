# Contributing and repository guide

## Adding a new model

Create a YAML file at `profiles/<owner>/<model>.yaml` (lowercase `<owner>` matching the Hugging Face repo owner, e.g. `profiles/openuncensored/qwen4-35b-a3b.yaml`) conforming to [`profiles/schema.json`](../profiles/schema.json) (`additionalProperties: false` everywhere).

### 1. Top-level fields

| Key | Required | Type / Values | Description |
| :--- | :---: | :--- | :--- |
| `model_id` | Yes | `string` (`^[a-z0-9][a-z0-9._-]*/[a-z0-9][a-z0-9._-]*$`) | Must match the file path `<owner>/<model>` exactly. |
| `hf_repo` | Yes | `string` (`<Owner>/<Repo>`) | Hugging Face repository hosting the base GGUF weights. |
| `architecture` | Yes | `"moe"` \| `"dense"` | Model architecture (used by `autotune.py` and profile sync). |
| `sampling` | Yes | `object` (`temp`, `top_p`, `top_k`, `min_p`) | Default generation sampling parameters passed to `llama-server`. |
| `tiers` | Yes | `object` | Must define all 6 GPU tiers (`t4_16gb`, `v100_16gb`, `l4_24gb`, `a100_40gb`, `a100_80gb`, `h100_80gb`), each with `single` and `parallel` blocks. |
| `variant` | No | `"base"` \| `"abliterated"` \| `"uncensored"` \| `"heretic"` \| `"cvec-uncensored"` \| `"finetune"` | Model variant badge shown in `docs/models.md`. If `"cvec-uncensored"`, `control_vector_filename` is required by `test_profiles_audit.py`. |
| `notes` | No | `string \| null` | Free-form maintainer notes. |
| `jinja` | No | `boolean` (default `true`) | Passes `--jinja` to `llama-server` for tool calling and chat templates. |
| `filename_contains` | No | `string \| null` | Case-insensitive substring filter for multi-variant HF repos. |
| `mmproj_filename` / `mmproj_repo` | No | `string \| null` | Vision projector GGUF (`--mmproj`, same-repo or cross-repo). Toggleable via `ENABLE_VISION` in Cell 1. |
| `ple_filename` / `ple_repo` | No | `string \| null` | Split PLE / n-gram sidecar GGUF (`--ple`, same-repo or cross-repo). Can be overridden per mode. |
| `control_vector_filename` / `control_vector_repo` | No | `string \| null` | Control vector GGUF (`--control-vector` / `--control-vector-scaled`). Toggleable via `ENABLE_CONTROL_VECTOR` in Cell 1. |
| `control_vector_scale` | No | `number \| null` | Optional scale factor; emits `--control-vector-scaled <path>:<scale>`. |
| `control_vector_layer_range` | No | `[int, int] \| null` (`min: 1`, `start <= end`) | Optional 1-indexed inclusive layer range emitted as `--control-vector-layer-range <start> <end>`. |
| `reasoning` | No | `object` | `{ supported: true, thinking_format: "openai" \| "qwen-chat-template" \| "chat-template", level_map: {"off": "none", "minimal": null}, budget_field: "thinking_budget_tokens" }`. |
| `sampling_by_thinking_level` | No | `object` | Per-thinking-level sampling overrides mapped to `samplingParamsByThinkingLevel` in `pi`. |

### 2. Per-tier mode config (`tiers.<tier>.single` / `tiers.<tier>.parallel`)

Each mode block is either unsupported (`{ supported: false, reason: "<why>" }`) or supported:

| Key | Required | Type / Values | Description |
| :--- | :---: | :--- | :--- |
| `supported` | Yes | `true` | Marks this tier and mode combination as runnable. |
| `quant` | Yes | `string` | Primary quantization token matched against HF GGUF filenames (e.g. `Q4_K_M`, `IQ3_XXS`). |
| `ngl` | Yes | `integer >= 0` | GPU layer offload count (`99` for full GPU). |
| `ctx_size` | Yes | `integer >= 1024` | Total context window across all slots (`-c`). |
| `parallel` | Yes | `integer >= 1` | Concurrent request slots (`-np`). `> 1` adds `--kv-unified`. |
| `continuous_batching` | Yes | `boolean` | Enables `-cb`. |
| `flash_attn` | Yes | `"on"` \| `"off"` \| `"auto"` | Flash Attention mode (`-fa`; use `"auto"` on `v100_16gb`). |
| `cache_type_k` / `cache_type_v` | Yes | `"f16"` \| `"q8_0"` \| `"q4_0"` | KV cache quantization (`-ctk` / `-ctv`). |
| `estimated_vram_gb` | Yes | `number >= 0.1` | Estimated peak VRAM in GiB (checked against anti-OOM margins). |
| `fallback_quant` | No | `string \| null` | Secondary quantization if `quant` is missing in the HF repo. |
| `cache_reuse` | No | `integer >= 0 \| null` | Prefix cache reuse threshold (`--cache-reuse`); auto-tuned if omitted. |
| `mtp_filename` / `mtp_repo` | No | `string \| null` | External MTP draft sidecar GGUF (`--spec-draft-model`). |
| `ple_filename` / `ple_repo` | No | `string \| null` | Per-mode override of top-level `ple_filename` / `ple_repo`. |
| `extra_flags` | No | `string[]` | Extra `llama-server` CLI flags. Takes precedence over auto-generated flags. |

### 3. Validation guardrails (`tests/test_profiles_audit.py`)

- **Anti-OOM VRAM margins.** `estimated_vram_gb` must leave at least `2.0 GiB` free on `t4_16gb` (15.0 GiB usable), `v100_16gb` (16.0 GiB), and `l4_24gb` (22.5 GiB); `2.5 GiB` on `a100_40gb` (39.5 GiB); `3.0 GiB` on `a100_80gb` and `h100_80gb` (79.5 GiB).
- **No dynamic flags in `extra_flags`.** `--lazy-mode`, `--cache-ram`, `--load-mode`, `-t`, and `-tb` are computed at runtime by `src/colab_llm/autotune.py`.
- **No `-ot` regexes.** Use `--n-cpu-moe <N>` for MoE CPU offloading.
- **No unsupported flags.** `--cvec-mode` is rejected.
- **L4 batch sizing.** Supported `l4_24gb` modes must explicitly set `-b` and `-ub` in `extra_flags`.

### 4. Sync and verify

```bash
uv run --no-project --with pyyaml --with jsonschema scripts/sync_profiles.py
uv run --no-project --with pyyaml --with jsonschema scripts/sync_profiles.py --check
uv run --no-project --with pytest --with pyyaml --with jsonschema pytest -v
```

## Local development and testing

```bash
uv run --no-project --with ruff ruff check .
uv run --no-project --with ruff ruff format --check .
uv run --no-project --with pyyaml --with jsonschema scripts/sync_profiles.py --check
uv run --no-project --with pytest --with pyyaml --with jsonschema pytest -q
```

End-to-end loopback proxy check (`KeepaliveProxyServer`):

```bash
uv run --no-project --with pyyaml --with jsonschema python .agents/skills/verify-colab-run-llm/scripts/verify_proxy.py --evidence-dir "${TEMP:-/tmp}/colab-run-llm-verify/keepalive-proxy"
```

CI (`.github/workflows/test.yml`) runs `ruff`, `sync_profiles.py --check`, `pytest`, `verify_proxy.py`, notebook JSON/AST/empty-output checks, and skill CLI `--help` smoke checks.

## Bundled agent skills (`.agents/skills/`)

- **`.agents/skills/hf-gguf-colab-audit/`** (`SKILL.md`, `references/trusted_owners.yaml`, `scripts/`):
  - `discover_hf_ecosystem.py`: queries trusted HF GGUF owners in parallel and ranks `weights`, `mmproj`, `mtp`, and `ple` artifacts.
  - `inspect_gguf_header.py`: parses GGUF v3 headers via HTTP Range requests for Resident VRAM vs lazy PLE breakdowns and `--check-compat`.
- **`.agents/skills/llama-cpp/`** (`SKILL.md`, `references/`): offline mirror of `ggml-org/llama.cpp` CLI flags, env vars, server docs, and tools.
- **`.agents/skills/strata/`** (`SKILL.md`, `references/`): offline Strata reference (CLI flags, env vars, upstream docs).
- **`.agents/skills/verify-colab-run-llm/`** (`SKILL.md`, `features/`, `scripts/verify_proxy.py`): local verification recipes and loopback proxy harness.
- **`.agents/skills/formal-verify-sse-proxy/`** (`SKILL.md`, `specs/SseStreamProxy.tla`, `specs/*.cfg`, `scripts/check_proxy_spec.py`): TLA+ / TLC model checking for `_ProxyHandler._handle_sse_stream`, `_stream_sse_response`, `_fetch_upstream`, and `_AbortableHTTPConnection` (auth ordering, error propagation, abort race, liveness). Run with `uv run --no-project python .agents/skills/formal-verify-sse-proxy/scripts/check_proxy_spec.py` (requires Java and `tla2tools.jar`).

## Repository structure

```text
colab-run-llm/
├── .agents/skills/                 # Bundled agent skills (audit, llama-cpp, strata, verify)
├── .githooks/pre-commit            # Local ruff format/lint pre-commit hook
├── .github/workflows/test.yml      # GitHub Actions CI
├── docs/                           # User, operator, and contributor documentation
├── notebooks/colab_serve.ipynb     # Google Colab notebook (Cell 0 through Cell 7)
├── profiles/                       # JSON Schema and per-owner model YAML profiles
├── scripts/
│   ├── bench_colab.py              # Optional one-shot Colab benchmark CLI (google-colab-cli)
│   ├── connect.ps1                 # No-clone Windows launcher (installs uv, runs colab-llm-connect)
│   ├── connect.sh                  # No-clone macOS/Linux launcher (installs uv, runs colab-llm-connect)
│   ├── sync_profiles.py            # Syncs MODEL_SLUG/Cell 0 counts, README counts & docs/models.md
│   └── update_clients.py           # Local wrapper for colab_llm.client_config_cli
├── src/colab_llm/
│   ├── autotune.py                 # Runtime flag tuning
│   ├── binaries.py                 # llama-server & cloudflared resolution
│   ├── client_config.py            # Atomic JSON/YAML client updaters
│   ├── client_config_cli.py        # colab-llm-connect CLI entrypoint
│   ├── hardware.py                 # nvidia-smi parser & 6-tier GPU classifier
│   ├── logging_mgr.py              # SessionLogManager, redaction, metrics, zip export
│   ├── meta.py                     # Shared author credit and repository URL constants
│   ├── notebook_ui.py              # Pure HTML Ready Card renderer for Cell 4
│   ├── profiles.py                 # YAML loader, schema validator, auto engine, Strata gate
│   ├── proxy.py                    # Stdlib HTTP/SSE KeepaliveProxyServer
│   ├── secrets_mgr.py              # Colab Secrets / env / CSPRNG secret loader
│   ├── server.py                   # llama-server CLI builder, launch, healthcheck, stop_server
│   ├── storage.py                  # HF GGUF resolver, hf_xet download & SSD staging
│   ├── strata_engine.py            # Strata install, model dir, launch, logs & metrics
│   ├── tunnel.py                   # cloudflared Quick/Named Tunnel, DoH auth check & watchdog
│   └── web_ui.py                   # Single-file temporary browser chat UI (no CDN)
└── tests/                          # Unit test suite (18 test modules)
```

Tech stack: Python 3.10+, `llama.cpp` (`llama-server`), Strata, `cloudflared`, `huggingface_hub` + `hf_xet`, `PyYAML`, `jsonschema`, `uv`, `pytest`.

## Related docs

- [Contributing guide](../CONTRIBUTING.md)
- [Security policy](../SECURITY.md)
- [Architecture](architecture.md)
- [Models and GPU profiles](models.md)
- [Engines and notebook cells](engines.md)
- [Benchmarking CLI](benchmarking.md)
