# colab-run-llm

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Fancazista/colab-run-llm/blob/main/notebooks/colab_serve.ipynb)
[![Tests](https://github.com/Fancazista/colab-run-llm/actions/workflows/test.yml/badge.svg)](https://github.com/Fancazista/colab-run-llm/actions/workflows/test.yml)
[![GitHub stars](https://img.shields.io/github/stars/Fancazista/colab-run-llm?style=social)](https://github.com/Fancazista/colab-run-llm)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

**Run 26B to 35B GGUF models on a free Google Colab T4 and plug it into Claude Code, `pi`, Hermes, or DeepSeek Harness in 1 command.** Private OpenAI- and Anthropic-compatible API served by `llama.cpp` or [Strata](https://github.com/Niko1221/Strata) behind a keepalive SSE proxy and a Cloudflare Quick Tunnel or opt-in Named Tunnel (T4, L4, A100, H100).

![colab-run-llm — OpenAI & Anthropic API on Google Colab](assets/social-preview.png)

## Measured on a free Colab T4 (12.67 GiB RAM)

Every number below was recorded with [`scripts/bench_colab.py`](docs/benchmarking.md) on a standard free-tier `Tesla T4` (`15360 MiB`, `sm_75`, driver `580.82.07`, no Google Drive OAuth, `2048` output tokens, direct loopback `127.0.0.1:18080`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/visuals/benchmarks-t4-dark.png">
  <img alt="Measured Colab T4 benchmark comparison: decode speed, VRAM used, and total cold run time" src="assets/visuals/benchmarks-t4-light.png">
</picture>

| Model | Engine | Quant | Context | Prompt | Decode speed | MTP accept | VRAM used | RAM used | Total cold run |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sc117/qwen4-35b-a3b-abliterated-strata` | `strata` | `Compact` | `131072` | 10-req session (`6514` out tok) | **`42.62 tok/s`** | off | `12.0 / 14.9 GiB` | `7.47 / 12.67 GiB` | `15m 48s` |
| `ista-daslab/qwen4-35b-a3b-gsq-rco` | `strata` | `IQ2_S` | `131072` | Voxel Pagoda (`91` tok) | **`40.5 tok/s`** | `75.8%` | `14.3 / 14.9 GiB` | `5.90 / 12.67 GiB` | `17m 32s` |
| `unsloth/medgemma-2-e4b-it` | `llama.cpp` | `UD-Q8_K_XL` | `131072` | Medical (`142` tok) | **`32.21 tok/s`** | n/a | `9.1 / 14.9 GiB` | `3.10 / 12.67 GiB` | `8m 10s` |

Reproduce either run with one command (requires optional [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli); VM terminates automatically on finish):

```bash
uv run scripts/bench_colab.py --profile ista-daslab/qwen4-35b-a3b-gsq-rco --gpu T4 --engine strata --out results/t4-qwen4-strata.json
uv run scripts/bench_colab.py --profile unsloth/medgemma-2-e4b-it --gpu T4 --engine llama.cpp --prompt-preset medical --out results/t4-medgemma.json
```

> Cold-run time includes downloading weights (no `HF_TOKEN`) and first-launch setup (`bin_resolve_s`, `model_download_s`, `server_ready_s`). `medgemma-2-e4b-it` TTFT on the first prompt was `78.6 s` (`1.81 tok/s`) due to first-prompt `sm_75` PTX JIT; `qwen4-35b-a3b-gsq-rco` prompt eval was `41.2 tok/s` (`TTFT 2.33 s`).

## Quick start (5 minutes to an endpoint)

1. Click **Open In Colab** above.
2. Select a GPU runtime (**Runtime**, then **Change runtime type**; free T4 works out of the box, L4 or A100 recommended for larger quants).
3. In **Cell 1**, pick `MODEL_SLUG`. Leave `ENGINE = "auto"`, `USE_DRIVE = False`, `LOG_STORAGE = "none"`, and `ENABLE_CHAT_UI = True`. These defaults do not mount Google Drive.
   - To run API-only without the browser chat page, set `ENABLE_CHAT_UI = False`. Cell 4 then prints plain text and leaves `/` unintercepted.
4. Click **Runtime**, then **Run all** to execute Cell 0 through Cell 5. Keep the Colab tab open so the watchdog keeps the tunnel alive.
5. In **Cell 4**, pick how you want to connect:
   - Browser chat. Click **Open Web Chat** and paste your session API key. Messages stay in browser memory.
   - Desktop apps (Chatbox, Cherry Studio, Jan, Msty). Add a custom OpenAI-compatible provider with the `OpenAI Base URL`, `API Key`, and `Model Name` shown on the card.
   - Coding clients (Claude Code, `pi`, Hermes, DeepSeek Harness). Copy the no-clone command from Cell 4 (auto-installs `uv` if missing and runs `colab-llm-connect` without `git` or Python), or see [docs/clients.md](docs/clients.md):

```bash
# macOS / Linux (no clone needed)
curl -fsSL https://raw.githubusercontent.com/Fancazista/colab-run-llm/main/scripts/connect.sh | bash -s -- \
  --url "https://<your-tunnel>.trycloudflare.com" \
  --api-key "<YOUR_SESSION_API_KEY>"
```

```powershell
# Windows PowerShell (no clone needed)
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/Fancazista/colab-run-llm/main/scripts/connect.ps1))) `
  --url "https://<your-tunnel>.trycloudflare.com" `
  --api-key "<YOUR_SESSION_API_KEY>"
```

The command fetches model, context window, vision, and reasoning from `GET <url>/v1/colab-config`. It defaults to `--client all` and updates Claude Code (`~/.claude/settings.json` via `/v1/messages`), `pi`, Hermes Agent, and DeepSeek Harness atomically with `.bak` backups. See [docs/tunnels.md](docs/tunnels.md) for persistent Named Tunnels and separate `--config-key` values, or [docs/clients.md](docs/clients.md) for all flags and local `uv run scripts/update_clients.py` usage.

## Why people use it

- **Works with both OpenAI and Anthropic clients.** Both `llama-server` and `strata` serve `/v1/chat/completions` and Anthropic `/v1/messages` natively.
- **No `ECONNRESET` during long prefills.** `KeepaliveProxyServer` returns `200 text/event-stream` immediately and writes `: keepalive` comments every `15 s` so Cloudflare tunnels stay open while the GPU processes large prompts.
- **Fast local-SSD cold starts.** Downloads GGUF weights via `hf_xet` directly to `/content` in parallel with the engine and `cloudflared`, and pre-starts the tunnel to overlap DNS propagation.
- **22 VRAM-calibrated profiles.** Detects the GPU via `nvidia-smi` and validates every YAML profile against `profiles/schema.json` across 6 GPU tiers (`t4_16gb` through `h100_80gb`).
- **Two engines, one notebook.** Use `llama.cpp` for every profile, vision, and control vectors; switch to `strata` for faster decode on supported Qwen4 / Inkling builds.
- **Built-in benchmarking CLI.** Reproduce tok/s, TTFT, and VRAM numbers with [`scripts/bench_colab.py`](docs/benchmarking.md) using official `google-colab-cli` one-shot VMs.

## Documentation

| Guide | What it covers |
| :--- | :--- |
| [Architecture](docs/architecture.md) | System diagram, `KeepaliveProxyServer`, fast startup, tunnel DoH verification, redaction, auto-tuning. |
| [Tunnels and config discovery](docs/tunnels.md) | Default Quick Tunnel, opt-in Persistent Named Tunnel setup, Colab Secrets, and `/v1/colab-config`. |
| [Engines and notebook cells](docs/engines.md) | `llama.cpp` vs Strata, compatible profiles, `strata:` schema, Cell 0 through Cell 7. |
| [Models and GPU profiles](docs/models.md) | Auto-generated table of all 22 included models and per-tier VRAM/context configs. |
| [Client configuration](docs/clients.md) | Configuring Claude Code, `pi`, Hermes Agent, DeepSeek Harness (`dsh`), and OpenAI SDKs. |
| [Telemetry and benchmarks](docs/telemetry.md) | Storage presets, `requests_metrics.jsonl`, `run_summary.json`, Strata logs, benchmark prompt. |
| [Benchmarking CLI](docs/benchmarking.md) | Optional ToS-safe one-shot GPU benchmarks via `google-colab-cli`. |
| [Contributing and repo guide](docs/contributing.md) | Adding a model YAML, guardrails, sync/test commands, bundled skills, repo tree. |
| [Contributing guidelines](CONTRIBUTING.md) | Pull request workflow, local checks, and issue reporting. |
| [Security policy](SECURITY.md) | Vulnerability reporting and proxy, secret, and tunnel trust boundaries. |

## Local tests

```bash
uv run --no-project --with ruff ruff check .
uv run --no-project --with ruff ruff format --check .
uv run --no-project --with pyyaml --with jsonschema scripts/sync_profiles.py --check
uv run --no-project --with pytest --with pyyaml --with jsonschema pytest -q
```

## Support the project

Built by [Samuele Lucariello](https://samuele.lol). If `colab-run-llm` saved you setup time or got a 35B model running on your free Colab T4, star it on GitHub so others can find it. Benchmark runs from L4, A100, or H100 GPUs (via `scripts/bench_colab.py`) and new validated model profiles are welcome.

## License and third-party notices

Licensed under the MIT License. See [LICENSE](LICENSE).

`colab-run-llm` does not redistribute compiled binaries or model weights. Runtime components downloaded during Colab execution remain subject to their respective licenses and terms:

- [`llama.cpp` / `llama-server`](https://github.com/ggml-org/llama.cpp): MIT License
- [Strata](https://github.com/Niko1221/Strata): MIT License
- [`cloudflared`](https://github.com/cloudflare/cloudflared): Apache-2.0 License
- GGUF model weights on Hugging Face: subject to each model's and author's license
- Google Colab: subject to the [Google Colab Terms of Service](https://research.google.com/colaboratory/faq.html)
