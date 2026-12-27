# Colab benchmark CLI

`scripts/bench_colab.py` validates a model profile locally and runs one benchmark inside Google Colab with the official `google-colab-cli` (`colab run`). It returns structured JSON stats and stops the VM when the run exits.

## Sub-features

- `bench-dry-run` validates profile schema, strict GPU allowlist, tier support, and Strata compatibility locally without renting a GPU.
- `bench-missing-cli` fails fast with the official `googlecolab/google-colab-cli` install link when `colab` is not installed.
- `bench-a100-preflight` accepts `A100` if either `a100_40gb` or `a100_80gb` is supported and warns when only one is supported.
- `bench-named-session` passes `-s bench-<8-hex>` and `--timeout <seconds>` to `colab run`, and never passes `--keep`.
- `bench-sentinel-json` strips non-sentinel stdout noise such as tqdm output or warnings using `__BENCH_JSON_START__` and `__BENCH_JSON_END__`.
- `bench-streaming-cancel` streams `stderr` live, routes non-sentinel `stdout` to `stderr`, and calls `colab stop -s <session>` on `KeyboardInterrupt` or `SIGTERM`.
- `bench-stream-stats` captures `ttft_ms`, `prompt_eval_tok_s`, `eval_tok_s`, token counts, and `finish_reason` from a streaming chat completion response.
- `bench-strata-overrides` validates and applies `--strata-set KEY=VAL`, `--strata-context <N>`, and `--strata-kv {int8,k8v4,q4_0,fp16}`. It rejects those flags on `--engine llama.cpp` and replaces matching keys in `profile.strata.set_args`.
- `bench-env-and-out-dir` injects `--env KEY[=VAL]` into the remote VM and redacts secret-looking keys in `--dry-run`, logs, and final JSON. With `--out-dir`, it writes `<YYYYMMDD_HHMMSS>_<gpu>-<model>-<engine>.json` with dots stripped from the engine name, for example `llama.cpp` becomes `llamacpp`.
- `bench-version-pins` accepts `--strata-version` with default `latest` and `--llama-release-tag` with default `cached_or_latest`.

## How to get to it (user POV)

- Run `uv run scripts/bench_colab.py --profile <owner>/<model> --gpu <T4|L4|A100|H100> --dry-run`.
- Run `uv run scripts/bench_colab.py --profile <owner>/<model> --gpu <T4|L4|A100|H100> --out results/<name>.json` when `google-colab-cli` is installed and authenticated.

## Driving it with uv

Preconditions:

- Working directory is the repository root.
- `uv` is available on `PATH`.

- Dry-run validation. Run `uv run --no-project --with pyyaml --with jsonschema scripts/bench_colab.py --profile unsloth/medgemma-2-e4b-it --gpu T4 --dry-run`. The command exits `0`, and stdout prints JSON with `"dry_run": true`, `"session_name": "bench-..."`, and `"supported_tiers": ["t4_16gb"]`.
- Unit tests. Run `uv run --no-project --with pytest --with pyyaml --with jsonschema pytest tests/test_bench_colab.py -v`. The command exits `0`, and all 29 tests pass.
- Proof. Save stdout, stderr, and exit codes to `$EVIDENCE_DIR/bench-colab.txt`.

## Gotchas

- Local verification covers pre-flight validation, `--dry-run`, missing-CLI errors, command construction, sentinel extraction, mocked interrupt cancellation, and mocked SSE parsing only. Live Colab GPU runs require an installed and authenticated `google-colab-cli` and consume compute units.
- Never pass `--keep` by default. `colab run` releases the VM when the script exits or errors.
- `colab` ignores unrecognized `--gpu` names by falling back to `A100`. Keep the strict allowlist in `scripts/bench_colab.py`.
- In live runs, remote stages print `[bench 1/6 bootstrap]` through `[bench 6/6 stream]` and `[bench done]` to `stderr` with 15-second heartbeats during slow waits.
- Prompt selection supports `--prompt-preset` (`voxel-pagoda`, `medical`, `coding`), `--prompt`, and `--prompt-file`.
- Before any live `colab run`, check or unit-test the remote runner's calls against real `src/colab_llm/` signatures (`RunMetadata`, `prepare_model_for_serving`, `start_strata_server`, `write_strata_run_defaults`, and `add_external_logs`), because `--dry-run` only executes local pre-flight.
- Check `colab sessions` (default `oauth2`) versus `colab --auth=adc sessions` before launching. Keep `--timeout` at least `1800` so cold-start downloads and Strata pack preparation do not hit `google-colab-cli`'s 30-second default silence timeout.
- To detect disk-backed VRAM expert eviction in Strata benchmark JSON, compare `engine_metrics.engine.expert_slots` to `experts` and check `requests[0].file_mb`.
- Live `colab run` clones `--repo-ref`, which defaults to `main`. Push local changes or pass `--repo-ref` before running A/B experiments against edited code.
