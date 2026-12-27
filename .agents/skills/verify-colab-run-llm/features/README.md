# colab-run-llm verification map

This directory is the maintained source for verifying the locally runnable behavior of `colab-run-llm`. Read this index before driving the repo, then use the matching feature file as the recipe.

## Baseline preconditions

- Run from the repository root (`colab-run-llm`).
- Have `uv` and `python` available on `PATH`.
- Use a disposable evidence directory outside the repo: `EVIDENCE_DIR="${TEMP:-/tmp}/colab-run-llm-verify-$(date -u +%Y%m%dT%H%M%SZ)"`.
- For client config verification, always use a disposable `HOME` and `--dsh-home`. Never touch real `~/.pi`, `~/.hermes`, or `~/.dsh`.
- Run the doctor commands in [SKILL.md](../SKILL.md) before driving individual features.

## Driving conventions

- Treat every command as literal. Keep quoted paths and flags unchanged.
- Do not modify upstream files (`README.md`, `notebooks/colab_serve.ipynb`, `profiles/*.yaml`) during read-only verification runs.
- Keep proof artifacts in `$EVIDENCE_DIR`. Clean up only disposable fixture directories and ephemeral server processes.
- `KeepaliveProxyServer` is driven via `scripts/verify_proxy.py` on ephemeral `127.0.0.1` ports (`0`) against a stub upstream.

## Proof and skip reporting

- Record command, stdout, stderr, and exit code for every CLI check.
- Record `report.json` and `proxy-events.jsonl` paths for `keepalive-proxy`.
- Report unverified Colab-only paths explicitly (real `llama-server`, `strata`, `cloudflared`, GPU `nvidia-smi`, Drive OAuth, Hugging Face downloads).
- Do not mark a skipped path as verified through a unit test.

## Feature entry contract

Each feature file starts with an H1 title and one paragraph describing the user-visible behavior. It then uses exactly four H2 sections in this order:

1. `Sub-features`
2. `How to get to it (user POV)`
3. `Driving it with <tool>`
4. `Gotchas`

## Features

- [Profile sync and schema validation](./profile-sync.md) covers `scripts/sync_profiles.py --check` and YAML profile guardrail tests.
- [Client config updater](./client-config.md) covers `scripts/update_clients.py` for `pi`, Hermes Agent, DeepSeek Harness, and Claude Code in a disposable home directory.
- [Keepalive SSE proxy](./keepalive-proxy.md) covers Bearer auth, SSE `: keepalive` emission, `MAX_INPUT_TOKENS` `413` guard, `/v1/colab-config` runtime config discovery, and redacted event logging.
- [Notebook integrity](./notebook-integrity.md) covers `notebooks/colab_serve.ipynb` JSON structure, Python AST validity, empty outputs, and signature alignment.
- [HF GGUF audit skill CLIs](./skill-audit-clis.md) covers `discover_hf_ecosystem.py` and `inspect_gguf_header.py` smoke checks and unit tests.
- [Colab benchmark CLI](./bench-colab.md) covers `scripts/bench_colab.py` local pre-flight validation, `--dry-run`, and mocked SSE stats parsing.
- [Strata tar safety and llama-server flag aliases](./strata-and-server-flags.md) covers adversarial tarball checks on `_safe_extract_tar()` and `llama.cpp` short and negation flag aliases via `scripts/verify_strata_tar_and_flags.py`.
