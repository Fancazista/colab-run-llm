# Notebook integrity

Notebook integrity confirms `notebooks/colab_serve.ipynb` is valid JSON, every code cell parses as valid Python AST, all committed cell outputs are empty, and notebook calls match `colab_llm` function signatures.

## Sub-features

- `nb-json-ast` parses `notebooks/colab_serve.ipynb` and every code cell via `ast.parse`.
- `nb-empty-outputs` asserts every code cell has `outputs == []`.
- `nb-signatures` checks notebook calls against `src/colab_llm/` signatures, undefined cross-cell names, and `SessionLogManager` methods. It verifies Cell 0 branch clone, module reload, and anonymous-first `git` using `GIT_TERMINAL_PROMPT=0` with lazy `GITHUB_TOKEN` fallback. It verifies Cell 2's single `detect_gpu_and_metrics()` probe, rerun cleanup in Cells 3, 4, 5, and 7, `FALLBACK_SERVER_LOG` naming, and watchdog handoff. In Cell 4, it checks that `_use_warmup = "--no-warmup" not in server_cmd` replaces `compute_autotune_decision`, and that `prewarm_ple_page_cache` and `ensure_strata_tokenizer` are absent.
- `nb-ux-defaults` verifies Cell 1 defaults to `ENGINE = "auto"`, `LOG_STORAGE = "none"`, and `ENABLE_CHAT_UI = True`. Cell 2 prints the active tunnel mode (`quick` or `named`) and redacts `secrets.all_redacted()`. Cells 3, 4, and 5 dispatch through `start_tunnel`, Cell 4 verifies the tunnel with `verify_or_restart_tunnel`, and Cells 4 and 5 update `proxy.set_runtime_config(build_runtime_config(...))`. Cell 4 hides `tunnel_url` until `wait_for_server_ready()` succeeds, passes `on_progress`, and computes `has_separate_config_key`. It builds `update_clients_cmd` with `--url` and `--api-key`, plus `--config-key` when `secrets.config_api_key` differs from `secrets.api_key`. `render_ready_card_html()` escapes untrusted values, supports independent `reveal` and `hide` toggles and real-key `copy` for both the `api key` row and optional `config key` row through `querySelectorAll(".cr-reveal")`, emits 2-flag `/v1/colab-config` auto-fetch no-clone commands, and renders the optional `persistent` badge for named tunnels. Both `render_ready_card_html()` and `render_chat_html()` render `Samuele Lucariello` credits and GitHub star links from `colab_llm.meta` without external shield images or `/writing/` links. `tests/test_notebook_signatures.py` covers Cell 1 defaults, Ready Card escaping, `reveal`, `copy`, separate `config_key` rows, the `persistent` badge, Cell 4 `tunnel_url` hiding, `on_progress=`, tunnel and config wiring, and `fut_tok`.
- `nb-nv-cache-sync` defines `cuda_cache_dir = Path("/content/nv-cache")` in Cell 3 and Cell 4 for `start_llama_server` and Cell 5 restarts. It gates `drive_layout["nv_cache"]` sync on `USE_DRIVE and resolved_engine == "llama.cpp"`. Cell 3 restores `nv-cache` in its `ThreadPoolExecutor` with `4` workers, or `5` workers when `fut_tok` runs `ensure_strata_tokenizer()` for native `.strata` profiles. Cell 4 starts write-back via `start_nv_cache_sync()` after `wait_for_server_ready()`. Cell 5 flushes via `sync_nv_cache()` in `finally`.

## How to get to it (user POV)

- Executed in CI by `.github/workflows/test.yml`.
- Users open `notebooks/colab_serve.ipynb` in Google Colab.

## Driving it with uv

Preconditions:

- Working directory is the repository root.
- `uv` is available on `PATH`.

- Parse and empty-outputs check. Run:
  `uv run --no-project python -c "import ast, json; nb = json.load(open('notebooks/colab_serve.ipynb', encoding='utf-8')); cells = [c for c in nb['cells'] if c['cell_type'] == 'code']; [ast.parse(''.join(c['source']), filename=f'cell_{i}') for i, c in enumerate(cells)]; assert all(c.get('outputs') == [] for c in cells); print(f'OK: {len(cells)} code cells parsed, all outputs empty')"`
  The command exits `0`, and stdout prints `OK: <N> code cells parsed, all outputs empty`.
- Signature alignment tests. Run `uv run --no-project --with pytest --with pyyaml --with jsonschema pytest tests/test_notebook_signatures.py -v`. The command exits `0`.
- Proof. Save stdout, stderr, and exit codes to `$EVIDENCE_DIR/notebook-integrity.txt`.

## Gotchas

- AST parsing catches syntax errors only, not Colab runtime behavior (`google.colab.userdata`, Drive FUSE mount, GPU drivers).
- Do not execute notebook cells locally against a non-Colab environment.
