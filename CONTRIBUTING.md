# Contributing to colab-run-llm

Contributions are welcome. This repository accepts changes through pull requests targeting `main`. Do not push directly to `main`.

## Before you open a pull request

1. Fork the repository and create a feature branch from `main`.
2. Keep each change focused on one topic.
3. Update related documentation in the same pull request. If you add, rename, or remove a module in `src/colab_llm/`, change a CLI flag, change an environment variable, or change a proxy or schema invariant, update `AGENTS.md` and the matching file under `.agents/skills/verify-colab-run-llm/features/`.
4. Never commit secrets, API keys, tokens, or personal logs.
5. Never commit code-cell outputs in `notebooks/colab_serve.ipynb`. All code cells must keep `outputs: []`.
6. Do not edit vendored upstream reference docs under `.agents/skills/llama-cpp/` or `.agents/skills/strata/`.

## Adding or updating model profiles

Model profiles live at `profiles/<owner>/<model>.yaml` and must conform to [`profiles/schema.json`](profiles/schema.json).

Read [`docs/contributing.md`](docs/contributing.md) for:

- Top-level and per-tier profile fields
- Validation guardrails for anti-OOM VRAM margins, banned `extra_flags`, and L4 batch sizing
- Profile sync workflow with `scripts/sync_profiles.py`
- Repository layout and bundled agent skills

Do not hardcode dynamic autotune flags (`--lazy-mode`, `--cache-ram`, `--load-mode`, `-t`, `-tb`) inside profile `extra_flags`.

## Running local checks

Run the same checks that CI runs in [`.github/workflows/test.yml`](.github/workflows/test.yml):

```bash
uv run --no-project --with ruff ruff check .
uv run --no-project --with ruff ruff format --check .
uv run --no-project --with pyyaml --with jsonschema scripts/sync_profiles.py --check
uv run --no-project --with pytest --with pyyaml --with jsonschema pytest -q
```

If you change `src/colab_llm/proxy.py`, also run the loopback proxy check:

```bash
uv run --no-project --with pyyaml --with jsonschema python .agents/skills/verify-colab-run-llm/scripts/verify_proxy.py --evidence-dir "${TEMP:-/tmp}/colab-run-llm-verify/keepalive-proxy"
```

If you touch `notebooks/colab_serve.ipynb`, verify that every code cell parses and has empty outputs.

```bash
uv run --no-project python -c "
import ast, json
nb = json.load(open('notebooks/colab_serve.ipynb', encoding='utf-8'))
for i, c in enumerate(x for x in nb['cells'] if x['cell_type'] == 'code'):
    ast.parse(''.join(c['source']), filename=f'cell_{i}')
    assert c.get('outputs') == [], f'Cell {i} has non-empty outputs'
print('OK')
"
```

Local checks do not run real Colab GPU workloads such as `llama-server`, `strata`, `cloudflared`, `nvidia-smi`, Drive OAuth, or Hugging Face downloads. State those as unverified in your pull request description when you cannot test them.

## Reporting issues and benchmarks

- Open bugs and feature requests at [GitHub Issues](https://github.com/Fancazista/colab-run-llm/issues).
- Benchmark runs from L4, A100, or H100 GPUs produced by `scripts/bench_colab.py` are welcome. See [`docs/benchmarking.md`](docs/benchmarking.md).
- To report a security vulnerability, follow [`SECURITY.md`](SECURITY.md). Do not open a public issue.
