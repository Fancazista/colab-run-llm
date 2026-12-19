# Profile sync and schema validation

Profile sync ensures every model YAML under `profiles/<owner>/<model>.yaml` conforms to `profiles/schema.json` and stays synchronized with `docs/models.md` model tables and the `MODEL_SLUG` dropdown in `notebooks/colab_serve.ipynb`.

## Sub-features

- `profile-sync-check` verifies `docs/models.md` and `notebooks/colab_serve.ipynb` match `profiles/*/*.yaml`.
- `profile-schema` validates all YAML profiles against `profiles/schema.json` (Draft 2020-12).
- `profile-audit` enforces anti-OOM VRAM margins, no hardcoded dynamic autotune flags, and Strata compatibility rules.

## How to get to it (user POV)

- Run `uv run --no-project --with pyyaml --with jsonschema scripts/sync_profiles.py --check` in a terminal.
- Run `uv run --no-project --with pytest --with pyyaml --with jsonschema pytest tests/test_profiles.py tests/test_profiles_audit.py tests/test_profiles_strata.py -v`.

## Driving it with uv

Preconditions:

- Working directory is the repository root.
- `uv` is available on `PATH`.

- **Sync check.** Run `uv run --no-project --with pyyaml --with jsonschema scripts/sync_profiles.py --check`. Exit code `0` and stdout containing `OK: <N> profiles in sync.`.
- **Schema and guardrail tests.** Run `uv run --no-project --with pytest --with pyyaml --with jsonschema pytest tests/test_profiles.py tests/test_profiles_audit.py tests/test_profiles_strata.py -v`. Exit code `0` and all tests passing.
- **Proof.** Save stdout, stderr, and exit codes to `$EVIDENCE_DIR/profile-sync.txt`.

## Gotchas

- Never run `scripts/sync_profiles.py` without `--check` during a read-only verification pass; it rewrites `docs/models.md` and `notebooks/colab_serve.ipynb`.
- Profile slugs must match `<owner>/<model>` file paths exactly.
