# Notebook integrity

Notebook integrity confirms `notebooks/colab_serve.ipynb` is valid JSON, every code cell parses as valid Python AST, all committed cell outputs are empty, and notebook calls match `colab_llm` function signatures.

## Sub-features

- `nb-json-ast` parses `notebooks/colab_serve.ipynb` and every code cell via `ast.parse`.
- `nb-empty-outputs` asserts every code cell has `outputs == []`.
- `nb-signatures` checks notebook calls against `src/colab_llm/` signatures, undefined cross-cell names, and `SessionLogManager` methods. It also checks Cell 0 branch clone and module reload, Cell 3/4/5/7 rerun cleanup, `FALLBACK_SERVER_LOG` naming, and watchdog handoff.
- `nb-ux-defaults` verifies Cell 1 defaults to `ENGINE = "auto"`, `LOG_STORAGE = "none"`, and `ENABLE_CHAT_UI = True`; Cell 4 hides `tunnel_url` until `wait_for_server_ready()` succeeds and passes `on_progress`; and `render_ready_card_html()` escapes untrusted values and supports `reveal`/`hide` and real-key `copy` via `api_key_secret`.
- `nb-nv-cache-sync` defines `cuda_cache_dir = Path("/content/nv-cache")` in Cell 3 and Cell 4 for `start_llama_server` and Cell 5 restarts. It gates `drive_layout["nv_cache"]` sync on `USE_DRIVE and ENGINE == "llama.cpp"`. Cell 3 restores in its 4-worker `ThreadPoolExecutor`. Cell 4 starts write-back via `start_nv_cache_sync()` after `wait_for_server_ready()`. Cell 5 flushes via `sync_nv_cache()` in `finally`.

## How to get to it (user POV)

- Executed in CI by `.github/workflows/test.yml`.
- Users open `notebooks/colab_serve.ipynb` in Google Colab.

## Driving it with uv

Preconditions:

- Working directory is the repository root.
- `uv` is available on `PATH`.

- **Parse and empty-outputs check.** Run:
  `uv run --no-project python -c "import ast, json; nb = json.load(open('notebooks/colab_serve.ipynb', encoding='utf-8')); cells = [c for c in nb['cells'] if c['cell_type'] == 'code']; [ast.parse(''.join(c['source']), filename=f'cell_{i}') for i, c in enumerate(cells)]; assert all(c.get('outputs') == [] for c in cells); print(f'OK: {len(cells)} code cells parsed, all outputs empty')"`
  Exit code `0` and stdout prints `OK: <N> code cells parsed, all outputs empty`.
- **Signature alignment tests.** Run `uv run --no-project --with pytest --with pyyaml --with jsonschema pytest tests/test_notebook_signatures.py -v`. Exit code `0`.
- **Proof.** Save stdout, stderr, and exit codes to `$EVIDENCE_DIR/notebook-integrity.txt`.

## Gotchas

- AST parsing catches syntax errors only, not Colab runtime behavior (`google.colab.userdata`, Drive FUSE mount, GPU drivers).
- Do not execute notebook cells locally against a non-Colab environment.
