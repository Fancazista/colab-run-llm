# HF GGUF audit skill CLIs

The bundled `hf-gguf-colab-audit` skill provides two standalone Python CLIs for discovering trusted Hugging Face GGUF artifacts and inspecting GGUF v3 headers via HTTP Range requests.

## Sub-features

- `audit-discover-help` confirms `discover_hf_ecosystem.py --help` exits `0` with only `pyyaml`.
- `audit-inspect-help` confirms `inspect_gguf_header.py --help` runs on stdlib Python, prints usage to `stderr`, and exits `0`. The CLI also supports `--check-compat <mmproj|mtp|ple>`.
- `audit-unit-tests` runs `tests/test_skill_scripts.py` for offline `inspect_gguf_header.py` token resolution, progressive Range fetch, and HTTP `401` diagnostics. `discover_hf_ecosystem.py` and `check_cross_repo_compat` have no unit tests yet.

## How to get to it (user POV)

- Run `uv run --no-project --with pyyaml python .agents/skills/hf-gguf-colab-audit/scripts/discover_hf_ecosystem.py --help`.
- Run `uv run --no-project python .agents/skills/hf-gguf-colab-audit/scripts/inspect_gguf_header.py --help`.

## Driving it with uv

Preconditions:

- Working directory is the repository root.
- `uv` is available on `PATH`.

- Discover CLI smoke check. Run `uv run --no-project --with pyyaml python .agents/skills/hf-gguf-colab-audit/scripts/discover_hf_ecosystem.py --help`. The command exits `0`.
- Inspect CLI smoke check. Run `uv run --no-project python .agents/skills/hf-gguf-colab-audit/scripts/inspect_gguf_header.py --help`. The command exits `0`.
- Skill script tests. Run `uv run --no-project --with pytest --with pyyaml pytest tests/test_skill_scripts.py -v`. The command exits `0`.
- Proof. Save stdout, stderr, and exit codes to `$EVIDENCE_DIR/skill-audit-clis.txt`.

## Gotchas

- Do not run live Hugging Face Hub discovery queries during routine offline verification. Running `--help` and `tests/test_skill_scripts.py` keeps verification deterministic.
- `inspect_gguf_header.py` has no third-party dependencies. Run it without `--with` flags to confirm it uses only the standard library.
