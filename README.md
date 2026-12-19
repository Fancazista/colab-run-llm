# colab-run-llm

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Fancazista/colab-run-llm/blob/main/notebooks/colab_serve.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

**Run 26B to 35B GGUF models on a Google Colab GPU as a private, OpenAI-compatible endpoint served by `llama.cpp` or [Strata](https://github.com/Niko1221/Strata) behind a Cloudflare Quick Tunnel.**

## What it solves

- **Two inference engines.** `ENGINE = "llama.cpp"` (default, every profile) runs `llama-server`. `ENGINE = "strata"` runs [Strata](https://github.com/Niko1221/Strata) headless for supported profiles. Both share downloads, proxy, tunnel, watchdog, logs, and client configs.
- **No `ECONNRESET` during long prefills.** A stdlib HTTP/SSE keepalive proxy returns `200 text/event-stream` at once and sends `: keepalive` comments every 15s so Cloudflare Quick Tunnel keeps idle connections open.
- **Fast cold startup.** Downloads GGUF weights via `hf_xet` directly to Colab's local `/content` SSD in parallel with the engine and `cloudflared`, and pre-starts the tunnel to overlap DNS propagation.
- **VRAM-calibrated profiles.** Detects the GPU via `nvidia-smi` and resolves a JSON-Schema-validated YAML profile for the tier and concurrency mode (`single` or `parallel`).
- **Authentication and redaction.** Protects every session with a Bearer API key (Colab Secrets or CSPRNG), passed only via `LLAMA_API_KEY` or `STRATA_API_KEY` env, and redacts secrets across logs and `.zip` exports.

## Quick start

1. Click the **Open In Colab** badge above.
2. Pick a GPU runtime (**Runtime**, then **Change runtime type**; L4 or A100 recommended, High-RAM on T4/L4 for larger 35B profiles).
3. *(Optional)* Add `LLM_API_KEY` (and `HF_TOKEN` for gated repos) in Colab's **Secrets** sidebar. Otherwise an ephemeral key is generated (set `MASK_API_KEY = False` in Cell 1 to print it).
4. In **Cell 1**, choose `MODEL_SLUG`, `MODE`, `ENGINE`, and your storage/telemetry preset (see [docs/telemetry.md](docs/telemetry.md)).
5. Run **Cell 0** through **Cell 4**, then start **Cell 5** to keep the watchdog active.
6. Connect `pi`, Hermes Agent, DeepSeek Harness, or any OpenAI-compatible SDK using the command printed in Cell 4 (see [docs/clients.md](docs/clients.md)).

## Pick an engine

| Engine | Best for | Notes |
| :--- | :--- | :--- |
| `llama.cpp` (default) | Every profile, vision, control vectors, fastest startup | Uses `llama-server` with runtime auto-tuning. |
| `strata` | Supported Qwen4 / Inkling profiles when decode speed matters | About 1.8x faster than `llama-server` on T4 Free in one session each, with a slower first-launch pack step. |

See [docs/engines.md](docs/engines.md) for compatibility rules, low-RAM T4 settings, and the full Cell 0 through Cell 7 table.

## Documentation

| Guide | What it covers |
| :--- | :--- |
| [Architecture](docs/architecture.md) | System diagram, `KeepaliveProxyServer`, fast startup, secret redaction, runtime auto-tuning. |
| [Engines and notebook cells](docs/engines.md) | `llama.cpp` vs Strata, compatible profiles, `strata:` schema, Cell 0 through Cell 7. |
| [Models and GPU profiles](docs/models.md) | Auto-generated table of all 19 included models and per-tier VRAM/context configs. |
| [Client configuration](docs/clients.md) | Configuring `pi`, Hermes Agent, DeepSeek Harness (`dsh`), and OpenAI SDKs. |
| [Telemetry and benchmarks](docs/telemetry.md) | Storage presets, `requests_metrics.jsonl`, `run_summary.json`, Strata logs, benchmark prompt. |
| [Benchmarking CLI](docs/benchmarking.md) | Optional ToS-safe one-shot GPU benchmarks via `google-colab-cli`. |
| [Contributing and repo guide](docs/contributing.md) | Adding a model YAML, guardrails, sync/test commands, bundled skills, repo tree. |

## Local tests

```bash
uv run --no-project --with ruff ruff check .
uv run --no-project --with ruff ruff format --check .
uv run --no-project --with pyyaml --with jsonschema scripts/sync_profiles.py --check
uv run --no-project --with pytest --with pyyaml --with jsonschema pytest -q
```

## License and third-party notices

Licensed under the MIT License. See [LICENSE](LICENSE).

`colab-run-llm` does not redistribute compiled binaries or model weights. Runtime components downloaded during Colab execution remain subject to their respective licenses and terms:

- [`llama.cpp` / `llama-server`](https://github.com/ggml-org/llama.cpp): MIT License
- [Strata](https://github.com/Niko1221/Strata): MIT License
- [`cloudflared`](https://github.com/cloudflare/cloudflared): Apache-2.0 License
- GGUF model weights on Hugging Face: subject to each model's and author's license
- Google Colab: subject to the [Google Colab Terms of Service](https://research.google.com/colaboratory/faq.html)
