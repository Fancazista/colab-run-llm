# Contributing and repository guide

## Adding a new model

Create a YAML file at `profiles/<owner>/<model>.yaml` that conforms to [`profiles/schema.json`](../profiles/schema.json), which sets `additionalProperties: false` everywhere. Use a lowercase `<owner>` matching the Hugging Face repository owner, for example `profiles/openuncensored/qwen4-35b-a3b.yaml`.

### 1. Top-level fields

| Key | Required | Type / Values | Description |
| :--- | :---: | :--- | :--- |
| `model_id` | Yes | `string` (`^[a-z0-9][a-z0-9._-]*/[a-z0-9][a-z0-9._-]*$`) | Must match the file path `<owner>/<model>` exactly. |
| `hf_repo` | Yes | `string` (`<Owner>/<Repo>`) | Hugging Face repository hosting the base GGUF weights. |
| `architecture` | Yes | `"moe"` \| `"dense"` | Model architecture used by `autotune.py` and profile sync. |
| `sampling` | Yes | `object` (`temp`, `top_p`, `top_k`, `min_p`) | Default generation sampling parameters passed to `llama-server`. |
| `tiers` | Yes | `object` | Must define all 6 GPU tiers: `t4_16gb`, `v100_16gb`, `l4_24gb`, `a100_40gb`, `a100_80gb`, and `h100_80gb`. Each tier needs `single` and `parallel` blocks. |
| `variant` | No | `"base"` \| `"abliterated"` \| `"uncensored"` \| `"heretic"` \| `"cvec-uncensored"` \| `"finetune"` | Model variant badge shown in `docs/models.md`. `test_profiles_audit.py` requires `control_vector_filename` when `variant` is `"cvec-uncensored"`. |
| `notes` | No | `string \| null` | Free-form maintainer notes. |
| `jinja` | No | `boolean` (default `true`) | Passes `--jinja` to `llama-server` for tool calling and chat templates. |
| `filename_contains` | No | `string \| null` | Case-insensitive substring filter for multi-variant HF repos. |
| `mmproj_filename` / `mmproj_repo` | No | `string \| null` | Vision projector GGUF passed as `--mmproj`, same-repo or cross-repo. Toggleable with `ENABLE_VISION` in Cell 1. |
| `ple_filename` / `ple_repo` | No | `string \| null` | Split PLE or n-gram sidecar GGUF passed as `--ple`, same-repo or cross-repo. Overridable per mode. |
| `control_vector_filename` / `control_vector_repo` | No | `string \| null` | Control vector GGUF passed as `--control-vector` or `--control-vector-scaled`. Toggleable with `ENABLE_CONTROL_VECTOR` in Cell 1. |
| `control_vector_scale` | No | `number \| null` | Optional scale factor. Emits `--control-vector-scaled <path>:<scale>`. |
| `control_vector_layer_range` | No | `[int, int] \| null` (`min: 1`, `start <= end`) | Optional 1-indexed inclusive layer range emitted as `--control-vector-layer-range <start> <end>`. |
| `reasoning` | No | `object` | `{ supported: true, thinking_format: "openai" \| "qwen-chat-template" \| "chat-template", level_map: {"off": "none", "minimal": null}, budget_field: "thinking_budget_tokens" }`. |
| `sampling_by_thinking_level` | No | `object` | Per-thinking-level sampling overrides mapped to `samplingParamsByThinkingLevel` in `pi`. |

### 2. Per-tier mode config (`tiers.<tier>.single` / `tiers.<tier>.parallel`)

Each mode block is either unsupported as `{ supported: false, reason: "<why>" }`, or supported:

| Key | Required | Type / Values | Description |
| :--- | :---: | :--- | :--- |
| `supported` | Yes | `true` | Marks this tier and mode combination as runnable. |
| `quant` | Yes | `string` | Primary quantization token matched against HF GGUF filenames, for example `Q4_K_M` or `IQ3_XXS`. |
| `ngl` | Yes | `integer >= 0` | GPU layer offload count. Use `99` for full GPU. |
| `ctx_size` | Yes | `integer >= 1024` | Total context window across all slots, passed as `-c`. |
| `parallel` | Yes | `integer >= 1` | Concurrent request slots, passed as `-np`. Values above `1` add `--kv-unified`. |
| `continuous_batching` | Yes | `boolean` | Enables `-cb`. |
| `flash_attn` | Yes | `"on"` \| `"off"` \| `"auto"` | Flash Attention mode passed as `-fa`. Use `"auto"` on `v100_16gb`. |
| `cache_type_k` / `cache_type_v` | Yes | `"f16"` \| `"q8_0"` \| `"q4_0"` | KV cache quantization passed as `-ctk` and `-ctv`. |
| `estimated_vram_gb` | Yes | `number >= 0.1` | Estimated peak VRAM in GiB, checked against anti-OOM margins. |
| `fallback_quant` | No | `string \| null` | Secondary quantization if `quant` is missing in the HF repo. |
| `cache_reuse` | No | `integer >= 0 \| null` | Prefix cache reuse threshold for `--cache-reuse`. Auto-tuned if omitted. |
| `mtp_filename` / `mtp_repo` | No | `string \| null` | External MTP draft sidecar GGUF passed as `--spec-draft-model`. |
| `ple_filename` / `ple_repo` | No | `string \| null` | Per-mode override of top-level `ple_filename` and `ple_repo`. |
| `extra_flags` | No | `string[]` | Extra `llama-server` CLI flags. Takes precedence over auto-generated flags. |

### 3. Validation guardrails in `tests/test_profiles_audit.py`

- **Anti-OOM VRAM margins.** `estimated_vram_gb` must leave at least `2.0 GiB` free on `t4_16gb` with `15.0 GiB` usable, `v100_16gb` with `16.0 GiB`, and `l4_24gb` with `22.5 GiB`. It must leave `2.5 GiB` on `a100_40gb` with `39.5 GiB`, and `3.0 GiB` on `a100_80gb` and `h100_80gb` with `79.5 GiB`.
- **No dynamic flags in `extra_flags`.** `src/colab_llm/autotune.py` computes `--lazy-mode`, `--cache-ram`, `--load-mode`, `-t`, and `-tb` at runtime.
- **No `-ot` regexes.** Use `--n-cpu-moe <N>` for MoE CPU offloading.
- **No unsupported flags.** The audit rejects `--cvec-mode`.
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

End-to-end loopback proxy check for `KeepaliveProxyServer`:

```bash
uv run --no-project --with pyyaml --with jsonschema python .agents/skills/verify-colab-run-llm/scripts/verify_proxy.py --evidence-dir "${TEMP:-/tmp}/colab-run-llm-verify/keepalive-proxy"
```

CI in `.github/workflows/test.yml` runs `ruff`, `sync_profiles.py --check`, `pytest`, `verify_proxy.py`, notebook JSON, AST, and empty-output checks, and skill CLI `--help` smoke checks.

## Bundled agent skills in `.agents/skills/`

- **`.agents/skills/hf-gguf-colab-audit/`** contains `SKILL.md`, `references/trusted_owners.yaml`, and `scripts/`:
  - `discover_hf_ecosystem.py` queries trusted HF GGUF owners in parallel and ranks `weights`, `mmproj`, `mtp`, and `ple` artifacts.
  - `inspect_gguf_header.py` parses GGUF v3 headers over HTTP Range requests for Resident VRAM versus lazy PLE breakdowns and `--check-compat`.
- **`.agents/skills/llama-cpp/`** contains `SKILL.md` and `references/`, an offline mirror of `ggml-org/llama.cpp` CLI flags, environment variables, server docs, and tools.
- **`.agents/skills/strata/`** contains `SKILL.md` and `references/`, an offline Strata reference covering CLI flags, environment variables, and upstream docs.
- **`.agents/skills/verify-colab-run-llm/`** contains `SKILL.md`, `features/`, and `scripts/verify_proxy.py` with local verification recipes and the loopback proxy script.
- **`.agents/skills/formal-verify-sse-proxy/`** contains `SKILL.md`, `specs/SseStreamProxy.tla`, `specs/*.cfg`, and `scripts/check_proxy_spec.py`. It runs TLA+ and TLC model checking for `_ProxyHandler._handle_sse_stream`, `_stream_sse_response`, `_fetch_upstream`, and `_AbortableHTTPConnection`, checking auth ordering, error propagation, abort race, and liveness. Run it with `uv run --no-project python .agents/skills/formal-verify-sse-proxy/scripts/check_proxy_spec.py`, which requires Java and `tla2tools.jar`.
- **`.agents/skills/formal-verify-log-sync/`** contains `SKILL.md`, `specs/LogSync.tla`, `specs/*.cfg`, and `scripts/check_log_sync_spec.py`. It verifies concurrent counter increments, event-line serialization, and atomic mirror writes in `SessionLogManager`.
- **`.agents/skills/formal-verify-tunnel-lifecycle/`** contains `SKILL.md`, `specs/TunnelLifecycle.tla`, `specs/*.cfg`, and `scripts/check_tunnel_spec.py`. It verifies tunnel mode selection, `TUNNEL_TOKEN` handling, Named Tunnel URL stability, watchdog recovery, and `/v1/colab-config` convergence.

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
│   ├── generate_social_preview.py  # Renders 1280x640 social-preview.png with tEXt metadata
│   ├── sync_profiles.py            # Syncs notebook, README, docs/models.md, and social-preview.png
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
└── tests/                          # Unit test suite (19 test modules)
```

The stack uses Python 3.10+, `llama.cpp` with `llama-server`, Strata, `cloudflared`, `huggingface_hub` with `hf_xet`, `PyYAML`, `jsonschema`, `uv`, and `pytest`.

## Related docs

- [Contributing guide](../CONTRIBUTING.md)
- [Security policy](../SECURITY.md)
- [Architecture](architecture.md)
- [Models and GPU profiles](models.md)
- [Engines and notebook cells](engines.md)
- [Benchmarking CLI](benchmarking.md)
