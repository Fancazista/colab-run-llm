# colab-run-llm

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Fancazista/colab-run-llm/blob/main/notebooks/colab_serve.ipynb)

Serve GGUF LLMs on Google Colab with `llama.cpp` (`llama-server`), Google Drive caching, automatic GPU tier detection, mandatory `LLAMA_API_KEY` authentication, and Cloudflare Quick Tunnel (`trycloudflare.com`).

## 1. Colab Secrets Setup

Open the **Secrets** (key icon) panel in Google Colab and enable **Notebook access** for:

- `HF_TOKEN` *(recommended)*: Hugging Face access token for faster/authenticated GGUF downloads (`hf_xet` with `HF_XET_HIGH_PERFORMANCE=1`).
- `LLM_API_KEY` *(optional)*: Static bearer token for `llama-server`. If omitted, an ephemeral key is generated per session (set `MASK_API_KEY = False` in Cell 1 to print it).

### Google Drive Toggle (`USE_DRIVE`) & Binary Caching (`LLAMA_RELEASE_TAG`)

In **Cell 1**:

- `USE_DRIVE = True` *(default)*: mounts Google Drive (`/content/drive/MyDrive/colab-llm`) for persistent model and binary caching across sessions.
- `USE_DRIVE = False` *(recommended for fastest startup on models >20 GB)*: zero-permissions `local_only` mode on Colab's ephemeral NVMe SSD (`/content/colab-llm`) — skips `drive.mount()` and downloads directly from Hugging Face via `hf_xet` (typically 2x–3x faster than copying >20 GB from Drive FUSE).
- `LLAMA_RELEASE_TAG = "cached_or_latest"` *(default)*: reuses the newest validated `llama-server` binary already cached for the current CUDA architecture without querying GitHub Releases API; falls back to `"latest"` when the cache is empty.

## 2. Supported Models

| Model Slug | Architecture | Hugging Face Repo | Notes |
| --- | --- | --- | --- |
| `inkling-2-mini-26b` | MoE | `DavidAU/Inkling-2-Mini-26B-Heretic-Uncensored-Turbo-Brilliance-50X-V2-AGI-NEO-GGUF` | MoE CPU offload on T4/V100; full GPU on L4/A100/H100 |
| `qwen4-35b-a3b` | MoE | `orcarouter/Qwen4-35B-A3B-abliterated-GGUF` | `Mix-31G`/`Mix-33G`; requires **Colab High-RAM** on T4/V100/L4 (`-ot ".ffn_.*_exps.=CPU"`), full GPU on A100/H100 |
| `qwen3.8-27b-coder-mtp` | Dense | `DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NEO-CODER-MAX-MTP-GGUF` | `MAX-MTP` variant; `IQ3_M`/`IQ2_M` single-slot on T4/V100, full GPU on L4/A100/H100 |

## 3. Connect Local Clients (`pi` & Hermes Agent)

After Cell 4 prints the tunnel URL and session parameters, run on your local machine:

```bash
python scripts/update_clients.py \
  --url "https://<your-tunnel>.trycloudflare.com" \
  --api-key "<YOUR_SESSION_API_KEY>" \
  --model "qwen4-35b-a3b" \
  --ctx 65536 \
  --client all
```

- `--client pi` updates `~/.pi/agent/models.json`
- `--client hermes` updates `~/.hermes/config.yaml` (requires `--ctx >= 64000`)
- `--client all` updates both atomically with `.bak` backups

## 4. Session Logging & Cross-Run Analytics

Each Colab session writes live logs to local SSD (`/content/logs/<run_id>/`) and syncs redacted copies to `<storage_root>/logs/runs/<run_id>/` (`llama-server.log`, `cloudflared.log`, `proxy.log`, `session_events.jsonl`, `requests_metrics.jsonl`, `run_summary.json`) at startup, periodically in the watchdog, and on shutdown (`finally`/`atexit`). Per-request telemetry (`requests_metrics.jsonl`, zero prompt/response content) records cached vs newly evaluated input tokens, output tokens, KV cache hit rate, TTFT, and prefill/generation throughput; `run_summary.json` and the flat append-only `<storage_root>/logs/runs_index.jsonl` aggregate token-weighted averages across sessions for analysis with `jq` or `pandas`. All secrets (`LLM_API_KEY`, `HF_TOKEN`, `GITHUB_TOKEN`, `Authorization` headers) are automatically redacted before persistence.

## 5. Local Tests

```bash
uv run --no-project --with pytest --with pyyaml --with jsonschema pytest -v
```
