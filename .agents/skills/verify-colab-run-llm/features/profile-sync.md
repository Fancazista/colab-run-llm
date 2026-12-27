# Profile sync and schema validation

Profile sync checks that every model YAML under `profiles/<owner>/<model>.yaml` stays synchronized with `docs/models.md` model tables, `README.md` profile and GPU-tier counts, `notebooks/colab_serve.ipynb` (`MODEL_SLUG` and Cell 0 profile and tier counts), and `assets/social-preview.png` embedded PNG `tEXt` metadata. Schema validation runs separately in `src/colab_llm/profiles.py` and `tests/test_profiles.py`, and Pillow rendering lives in `scripts/generate_social_preview.py`.

## Sub-features

- `profile-sync-check` verifies `docs/models.md`, `README.md` counts, `notebooks/colab_serve.ipynb` (`MODEL_SLUG` and Cell 0 counts), and `assets/social-preview.png` PNG `tEXt` metadata (`colab_run_llm_profiles`, `colab_run_llm_tiers`, `colab_run_llm_render_version`) match `profiles/*/*.yaml` and tier names from `profiles/schema.json` without importing Pillow.
- `profile-schema` validates all YAML profiles against `profiles/schema.json` (Draft 2020-12).
- `profile-audit` enforces anti-OOM VRAM margins, no hardcoded dynamic autotune flags, and Strata compatibility rules.
- `social-preview` renders a `1280x640` evergreen PNG matching `samuele.lol`'s OG layout from vendored `assets/fonts/`.

## How to get to it (user POV)

- Run `uv run --no-project --with pyyaml --with jsonschema scripts/sync_profiles.py --check` in a terminal.
- Run `uv run --no-project --with pytest --with pyyaml --with jsonschema pytest tests/test_profiles.py tests/test_profiles_audit.py tests/test_profiles_strata.py tests/test_sync_profiles.py -v`.
- Run `uv run scripts/generate_social_preview.py --out "$EVIDENCE_DIR/social-preview.png"` to test PNG generation without modifying `assets/social-preview.png`.

## Driving it with uv

Preconditions:

- Working directory is the repository root.
- `uv` is available on `PATH`.

- Sync check. Run `uv run --no-project --with pyyaml --with jsonschema scripts/sync_profiles.py --check`. The command exits `0`, and stdout contains `OK: <N> profiles, <M> tiers in sync.`.
- Schema and guardrail tests. Run `uv run --no-project --with pytest --with pyyaml --with jsonschema pytest tests/test_profiles.py tests/test_profiles_audit.py tests/test_profiles_strata.py tests/test_sync_profiles.py -v`. The command exits `0`, and all tests pass.
- Social preview check. Run `uv run scripts/generate_social_preview.py --out "$EVIDENCE_DIR/social-preview.png"`. The command exits `0`, and the script writes a `1280x640` PNG to `$EVIDENCE_DIR/social-preview.png`.
- Proof. Save stdout, stderr, exit codes, and `$EVIDENCE_DIR/social-preview.png` to `$EVIDENCE_DIR/`.

## Gotchas

- Never run `scripts/sync_profiles.py` without `--check` during a read-only verification pass. It rewrites `docs/models.md`, `README.md`, `notebooks/colab_serve.ipynb`, and `assets/social-preview.png` (use `--force-social-preview` after bumping `SOCIAL_PREVIEW_RENDER_VERSION` or changing visual layout).
- Always pass `--out "$EVIDENCE_DIR/social-preview.png"` when verifying `scripts/generate_social_preview.py` so the tracked `assets/social-preview.png` is not overwritten.
- Profile slugs must match `<owner>/<model>` file paths exactly.
