# Benchmarking CLI (`scripts/bench_colab.py`)

`scripts/bench_colab.py` validates a model profile locally and runs a single one-shot benchmark inside Google Colab using the official [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli).

`google-colab-cli` is optional. Regular notebook users do not need it.

## Install `google-colab-cli`

Install from the official repository ([googlecolab/google-colab-cli](https://github.com/googlecolab/google-colab-cli)):

```bash
uv tool install google-colab-cli
# or: pip install google-colab-cli
```

Authentication uses the official `google-colab-cli` flows:

- **`--auth oauth2` (default):** browser consent flow cached in your OS keyring.
- **`--auth adc` (headless agents):** Application Default Credentials with all 4 required scopes:

```bash
gcloud auth application-default login \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
```

## Google Colab ToS and credit safety

This script follows the [Google Colab Terms of Service and FAQ](https://research.google.com/colaboratory/faq.html):

- **Official CLI only.** Invokes `colab` via `shutil.which("colab")`. If missing, exits with code `1` and prints the official install link. Never calls undocumented endpoints, scrapes tokens, or rotates accounts.
- **One-shot auto-teardown.** Always invokes `colab run` without `--keep` and stops the engine inside `try ... finally` so the VM is released immediately on success or error.
- **No tunnel or keepalive loops.** Requests hit `127.0.0.1:18080` inside the VM (or local `KeepaliveProxyServer` when `--with-proxy` is passed). `cloudflared` is never started.
- **Strict fail-fast.** Does not retry aggressively or silently swap GPUs on `400` (quota unavailable), `401`/`403` (auth or scope error), or `429` (rate limit).
- **Local pre-flight before renting.** Validates `profiles/schema.json`, strict GPU allowlist (`T4`, `L4`, `A100`, `H100`), tier support, and `strata_can_run` locally so invalid configs never allocate a billable VM.

## Usage

Preview without renting a GPU (`--dry-run` works even when `colab` is not installed):

```bash
uv run scripts/bench_colab.py \
  --profile ista-daslab/qwen4-35b-a3b-gsq-rco \
  --gpu T4 \
  --engine strata \
  --dry-run
```

Run a real one-shot benchmark (defaults to Google AI's Voxel Pagoda prompt from [telemetry.md](telemetry.md#recommended-end-to-end-benchmark-prompt) with `--max-tokens 2048`):

```bash
uv run scripts/bench_colab.py \
  --profile unsloth/medgemma-2-e4b-it \
  --gpu T4 \
  --engine llama.cpp \
  --out results/t4-medgemma.json
```

Key flags:

| Flag | Default | Purpose |
| :--- | :--- | :--- |
| `--profile <owner>/<model>` | *(required)* | Profile slug to validate and benchmark. |
| `--gpu {T4,L4,A100,H100}` | *(required)* | Strict GPU allowlist (prevents silent fallback to `A100`). |
| `--mode {single,parallel}` | `single` | Concurrency mode. |
| `--engine {llama.cpp,strata}` | `llama.cpp` | Inference backend. |
| `--strata-version <ver>` | `latest` | Strata release version to install/use (Strata only). |
| `--llama-release-tag <tag>` | `cached_or_latest` | `llama.cpp` release tag to fetch or reuse. |
| `--vision {on,off}` | `on` | Include `--mmproj` (`llama.cpp`) or `--vision on` (Strata). |
| `--control-vector {on,off}` | `on` | Include control vector (`llama.cpp` only). |
| `--backend-sampling {on,off}` | `on` | Enable `--backend-sampling` (`llama.cpp` only). |
| `--with-proxy` | `false` | Route through local `KeepaliveProxyServer` instead of direct loopback. |
| `--auth {oauth2,adc}` | `oauth2` | Passed before `colab run`. |
| `--timeout <seconds>` | `1800` | Silence timeout forwarded to `colab run --timeout`. |
| `--prompt-preset {voxel-pagoda,medical,coding}` | `voxel-pagoda` | Built-in prompt preset (use `medical` for MedGemma). |
| `--prompt <text\|->` | *(preset)* | Inline custom prompt text, or `-` to read from stdin. |
| `--prompt-file <path>` | *(preset)* | Read custom prompt text from a local file. |
| `--strata-set KEY=VAL` | *(none)* | Override or append a Strata `--set KEY=VAL` flag (repeatable, Strata only). |
| `--strata-context <N>` | *(profile)* | Override Strata total context length across slots for A/B testing (Strata only, `>= 4096`; in `parallel` mode Strata receives `N // parallel` per slot, matching profile schema). |
| `--strata-kv {int8,k8v4,q4_0,fp16}` | *(profile)* | Override Strata KV cache format for A/B testing (Strata only). |
| `--env KEY[=VAL]` | *(none)* | Inject an env var into the remote VM (repeatable; pass `KEY` alone to read from local `os.environ`, e.g. `--env HF_TOKEN`). Secret-looking keys are redacted in dry-run, logs, and JSON output. |
| `--max-tokens <N>` | `2048` | Cap output tokens to limit runtime and credit usage. |
| `--repo-url` / `--repo-ref` | `main` | Git repository and branch/tag cloned on the remote VM. |
| `--dry-run` | `false` | Validate locally and print the exact `colab run` command JSON. |
| `--out <path>` | *(stdout only)* | Write JSON output to a file in addition to printing stdout. |
| `--out-dir <dir>` | *(stdout only)* | Write JSON output to `<dir>/<YYYYMMDD_HHMMSS>_<gpu>-<model>-<engine>.json` (dots stripped from `<engine>`, e.g. `llama.cpp` → `llamacpp`). |

Strata A/B override example (with `--env HF_TOKEN` read from local `os.environ` and secret-masked in `--dry-run`, logs, and JSON output):

```bash
uv run scripts/bench_colab.py \
  --profile ista-daslab/qwen4-35b-a3b-gsq-rco \
  --gpu T4 \
  --engine strata \
  --env HF_TOKEN \
  --strata-kv q4_0 \
  --strata-set STRATA_SPEC_GUMBEL=1 \
  --out-dir notes/benchmarks
```

## Live progress and early stop

Every live run assigns a short session name (`-s bench-<id>`), streams `[bench <stage>]` lines to `stderr` in real time, and prints the exact inspect and stop commands at startup:

- Stages: `[1/6 bootstrap]`, `[2/6 hardware]`, `[3/6 binary]`, `[4/6 download]`, `[5/6 engine_ready]`, `[6/6 stream]`, `[done]`.
- Heartbeats run every `15s` during binary resolve, model download (GiB on disk), and engine startup (latest redacted log line).
- Streaming progress prints every `256` chunks (`elapsed`, `chunks/s`).
- `Ctrl+C` (or `SIGTERM`) terminates the local `colab run` process and invokes `colab stop -s bench-<id>` so the billable VM is released immediately.
- Remote JSON is framed between `__BENCH_JSON_START__` and `__BENCH_JSON_END__` (with `HF_HUB_DISABLE_PROGRESS_BARS=1`), so stray library output goes to `stderr` and never corrupts `--out`.

## JSON output

On success, stdout contains one redacted JSON object:

- `run_id`, `profile`, `engine`, `mode`, `quant`, `ctx_size`, `parallel`, `with_proxy`
- `strata_overrides` (`set`, `context`, `kv`) and `env_keys` (injected env var names only, never secret values)
- `gpu` (`name`, `vram_mb`, `compute_cap`, `cuda_arch`, `tier`, `driver_version`)
- `hardware` (CPU, RAM, disk profile)
- `timings_s` (`bin_resolve_s`, `model_download_s`, `server_ready_s`, `total_s`)
- `benchmark` (`status_code`, `ttft_ms`, `total_duration_ms`, `prompt_tokens`, `output_tokens`, `prompt_eval_ms`, `eval_ms`, `prompt_eval_tok_s`, `eval_tok_s`, `finish_reason`)
- `resource_snapshots` (`startup`, `after_server_ready`, `after_bench` with `ram`, `gpu`, `disk`)
- `engine_metrics` (parsed `llama-server` metrics including MTP stats, or Strata `/metrics`)

## Related docs

- [Models and GPU profiles](models.md)
- [Engines and notebook cells](engines.md)
- [Telemetry and benchmark prompt](telemetry.md)
