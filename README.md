# colab-run-llm

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Fancazista/colab-run-llm/blob/main/notebooks/colab_serve.ipynb)

Serve GGUF LLMs on Google Colab with `llama.cpp` (`llama-server`), Google Drive caching, automatic GPU tier detection, mandatory `LLAMA_API_KEY` authentication, and Cloudflare Quick Tunnel (`trycloudflare.com`).

## 1. Colab Secrets Setup

Open the **Secrets** (key icon) panel in Google Colab and enable **Notebook access** for:

- `HF_TOKEN` *(recommended)*: Hugging Face access token for faster/authenticated GGUF downloads (`hf_transfer`).
- `LLM_API_KEY` *(optional)*: Static bearer token for `llama-server`. If omitted, an ephemeral key is generated per session (set `MASK_API_KEY = False` in Cell 1 to print it).

### Google Drive Toggle (`USE_DRIVE`)

In **Cell 1**, set `USE_DRIVE`:

- `True` *(default)*: mounts Google Drive (`/content/drive/MyDrive/colab-llm`) for persistent model and binary caching across sessions.
- `False`: zero-permissions `local_only` mode on Colab's ephemeral local SSD (`/content/colab-llm`) — skips `drive.mount()` and requires no Google Drive OAuth permissions.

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

## 4. Local Tests

```bash
uv run --no-project --with pytest --with pyyaml --with jsonschema pytest -v
```
