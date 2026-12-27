# colab-run-llm

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Fancazista/colab-run-llm/blob/main/notebooks/colab_serve.ipynb)
[![Tests](https://github.com/Fancazista/colab-run-llm/actions/workflows/test.yml/badge.svg)](https://github.com/Fancazista/colab-run-llm/actions/workflows/test.yml)
[![GitHub stars](https://img.shields.io/github/stars/Fancazista/colab-run-llm?style=social)](https://github.com/Fancazista/colab-run-llm)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

**Run 26B to 35B GGUF models on a free Google Colab T4 and connect Claude Code, `pi`, Hermes, or DeepSeek Harness in 1 command.** It serves an OpenAI- and Anthropic-compatible API through `llama.cpp` or [Strata](https://github.com/Niko1221/Strata) behind a keepalive SSE proxy and a Cloudflare Quick Tunnel or opt-in Named Tunnel on T4, L4, A100, or H100 GPUs.

![colab-run-llm OpenAI and Anthropic API on Google Colab](assets/social-preview.png)

## Measured on a free Colab T4 with 12.67 GiB RAM

[`scripts/bench_colab.py`](docs/benchmarking.md) recorded every number below on a standard free-tier `Tesla T4` with `15360 MiB` VRAM, `sm_75`, driver `580.82.07`, no Google Drive OAuth, `2048` output tokens, and direct loopback `127.0.0.1:18080`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/visuals/benchmarks-t4-dark.png">
  <img alt="Measured Colab T4 benchmark comparison of decode speed, VRAM used, and total cold run time" src="assets/visuals/benchmarks-t4-light.png">
</picture>

| Model | Engine | Quant | Context | Prompt | Decode speed | MTP accept | VRAM used | RAM used | Total cold run |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sc117/qwen4-35b-a3b-abliterated-strata` | `strata` | `Compact` | `131072` | 10-req session (`6514` out tok) | **`42.62 tok/s`** | off | `12.0 / 14.9 GiB` | `7.47 / 12.67 GiB` | `15m 48s` |
| `ista-daslab/qwen4-35b-a3b-gsq-rco` | `strata` | `IQ2_S` | `131072` | Voxel Pagoda (`91` tok) | **`40.5 tok/s`** | `75.8%` | `14.3 / 14.9 GiB` | `5.90 / 12.67 GiB` | `17m 32s` |
| `unsloth/medgemma-2-e4b-it` | `llama.cpp` | `UD-Q8_K_XL` | `131072` | Medical (`142` tok) | **`32.21 tok/s`** | n/a | `9.1 / 14.9 GiB` | `3.10 / 12.67 GiB` | `8m 10s` |

Reproduce either run with one command. This requires the optional [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli), and the VM terminates automatically on finish.

```bash
uv run scripts/bench_colab.py --profile ista-daslab/qwen4-35b-a3b-gsq-rco --gpu T4 --engine strata --out results/t4-qwen4-strata.json
uv run scripts/bench_colab.py --profile unsloth/medgemma-2-e4b-it --gpu T4 --engine llama.cpp --prompt-preset medical --out results/t4-medgemma.json
```

> Cold-run time includes downloading weights without `HF_TOKEN` and first-launch setup: `bin_resolve_s`, `model_download_s`, and `server_ready_s`. On the first prompt, `medgemma-2-e4b-it` had a TTFT of `78.6 s`, or `1.81 tok/s`, due to first-prompt `sm_75` PTX JIT. `qwen4-35b-a3b-gsq-rco` prompt eval was `41.2 tok/s` with a `2.33 s` TTFT.

## Measured on Colab A100-40GB (no Drive, 512K context)

**Recommended `qwen4-35b-a3b` profile:** `sc117/qwen4-35b-a3b-abliterated-ud` (Unsloth-matched `UD-*` on all 6 tiers via `llama.cpp`, and `l4_24gb` through `h100_80gb` via Strata; on free T4, pick `sc117/qwen4-35b-a3b-abliterated-strata` for Strata).

| Model | Engine | Quant | Context | Long-context decode (`20K` to `49K`, `n = 15`) | Peak decode | Peak prefill | Cache-hit TTFT | VRAM used |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sc117/qwen4-35b-a3b-abliterated-ud` | `strata` (`0.1.94`) | `UD-Q6_K_XL` | `524288` | **`117.3 tok/s`** mean (`103.4` weighted, `91.8` to `171.5`) | **`171.5 tok/s`** | **`4,335.5 tok/s`** | **`111` to `717 ms`** | `31.7 / 39.5 GiB` |

> Full `n = 18` session (including 3 tiny `< 1K`-token smoke tests at `28.7` to `51.8 tok/s`): `99.6 tok/s` token-weighted avg, `103.9 tok/s` mean, `26,172` output tokens, `87.84%` prefix cache hit, `99.83%` KV VRAM hit. All numbers come from one run (`n = 1`) **without** `blk.40` MTP active (suffix drafts only, `45.5%` accept) and with `RLIMIT_MEMLOCK = 0` (unlocked `20.3 GiB` PLE table). Cold first `20,377`-token prefill was `171.8 tok/s`; cold startup was `12m 19s`. Five image requests returned HTTP `400` (`images: false` on this Strata build).

## Quick start in 5 minutes

1. Click **Open In Colab** above.
2. Select a GPU runtime through **Runtime**, then **Change runtime type**. Use a free T4 with default settings, or pick an L4 or A100 for larger quants.
3. In **Cell 1**, pick `MODEL_SLUG`. Leave `ENGINE = "auto"`, `USE_DRIVE = False`, `LOG_STORAGE = "none"`, and `ENABLE_CHAT_UI = True`. These defaults do not mount Google Drive.
   - To run API-only without the browser chat page, set `ENABLE_CHAT_UI = False`. Cell 4 then prints plain text and leaves `/` unintercepted.
4. Click **Runtime**, then **Run all** to execute Cell 0 through Cell 5. Keep the Colab tab open so the watchdog keeps the tunnel running.
5. In **Cell 4**, pick how you want to connect:
   - Browser chat. Click **Open Web Chat** and paste your session API key. Messages stay in browser memory.
   - Desktop apps such as Chatbox, Cherry Studio, Jan, and Msty. Add a custom OpenAI-compatible provider with the `OpenAI Base URL`, `API Key`, and `Model Name` shown on the card.
   - Coding clients including Claude Code, `pi`, Hermes, and DeepSeek Harness. Copy the no-clone command from Cell 4, or see [docs/clients.md](docs/clients.md). That command installs `uv` if missing and runs `colab-llm-connect` without `git` or Python:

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

The command fetches model, context window, vision, and reasoning from `GET <url>/v1/colab-config`. It defaults to `--client all` and updates Claude Code at `~/.claude/settings.json` through `/v1/messages`, `pi`, Hermes Agent, and DeepSeek Harness atomically with `.bak` backups. See [docs/tunnels.md](docs/tunnels.md) for persistent Named Tunnels and separate `--config-key` values, or [docs/clients.md](docs/clients.md) for all flags and local `uv run scripts/update_clients.py` usage.

## Why people use it

- **Works with both OpenAI and Anthropic clients.** Both `llama-server` and `strata` serve `/v1/chat/completions` and Anthropic `/v1/messages` natively.
- **No `ECONNRESET` during long prefills.** `KeepaliveProxyServer` returns `200 text/event-stream` immediately and writes `: keepalive` comments every `15 s` so Cloudflare tunnels stay open while the GPU processes large prompts.
- **Fast local-SSD cold starts.** Downloads GGUF weights with `hf_xet` directly to `/content` in parallel with the engine and `cloudflared`, and pre-starts the tunnel to overlap DNS propagation.
- **38 VRAM-calibrated profiles.** Detects the GPU via `nvidia-smi` and validates every YAML profile against `profiles/schema.json` across 6 GPU tiers (`t4_16gb` through `h100_80gb`).
- **Two engines, one notebook.** Use `llama.cpp` for every profile, vision, and control vectors. Switch to `strata` for faster decode on supported Qwen4 and Inkling builds.
- **Built-in benchmarking CLI.** Reproduce tok/s, TTFT, and VRAM numbers with [`scripts/bench_colab.py`](docs/benchmarking.md) and official `google-colab-cli` one-shot VMs.

## Documentation

| Guide | What it covers |
| :--- | :--- |
| [Architecture](docs/architecture.md) | System diagram, `KeepaliveProxyServer`, fast startup, tunnel DoH verification, redaction, and auto-tuning. |
| [Tunnels and config discovery](docs/tunnels.md) | Default Quick Tunnel, opt-in Persistent Named Tunnel setup, Colab Secrets, and `/v1/colab-config`. |
| [Engines and notebook cells](docs/engines.md) | `llama.cpp` versus Strata, compatible profiles, `strata:` schema, and Cell 0 through Cell 7. |
| [Models and GPU profiles](docs/models.md) | Auto-generated table of all 38 included models and per-tier VRAM and context configs. |
| [Client configuration](docs/clients.md) | Configuring Claude Code, `pi`, Hermes Agent, DeepSeek Harness, and OpenAI SDKs. |
| [Telemetry and benchmarks](docs/telemetry.md) | Storage presets, `requests_metrics.jsonl`, `run_summary.json`, Strata logs, and the benchmark prompt. |
| [Benchmarking CLI](docs/benchmarking.md) | Optional ToS-safe one-shot GPU benchmarks through `google-colab-cli`. |
| [Contributing and repo guide](docs/contributing.md) | Adding a model YAML, guardrails, sync and test commands, bundled skills, and the repository tree. |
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

Built by [Samuele Lucariello](https://samuele.lol). If `colab-run-llm` saved you setup time or got a 35B model running on your free Colab T4, star it on GitHub so others can find it. Benchmark runs from L4, A100, or H100 GPUs produced with `scripts/bench_colab.py` and new validated model profiles are welcome.

## License and third-party notices

Licensed under the MIT License. See [LICENSE](LICENSE).

`colab-run-llm` does not redistribute compiled binaries or model weights. Runtime components downloaded during Colab execution remain subject to their respective licenses and terms:

- [`llama.cpp` / `llama-server`](https://github.com/ggml-org/llama.cpp) uses the MIT License.
- [Strata](https://github.com/Niko1221/Strata) uses the MIT License.
- [`cloudflared`](https://github.com/cloudflare/cloudflared) uses the Apache-2.0 License.
- GGUF model weights on Hugging Face remain subject to each model's and author's license.
- Google Colab remains subject to the [Google Colab Terms of Service](https://research.google.com/colaboratory/faq.html).
