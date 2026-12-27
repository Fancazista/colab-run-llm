# Strata tar safety and llama-server flag aliases

This check verifies that Strata Drive cache extraction rejects unsafe tar archive entries while keeping POSIX absolute symlinks created by `install.sh`. It also verifies that `build_llama_server_cmd()` respects canonical `llama.cpp` short and negation flag aliases without emitting duplicate defaults.

## Sub-features

- `strata-tar-safety` runs `_safe_extract_tar()` directly against generated tarballs. It rejects `../` traversal, nested traversal, POSIX absolute member names, character devices, FIFOs, escaping hardlinks, and escaping relative symlinks. It accepts normal files and Strata POSIX absolute symlinks.
- `llama-cpp-flag-aliases` runs `build_llama_server_cmd()` with `-no-kvu`, `--no-kv-unified`, `-lm`, `-lzm`, `-mm`, `-cram`, and `-cmoe` and asserts no conflicting long flag is appended.

## How to get to it (user POV)

- Exercised automatically when Cell 3 restores a pinned Strata version from Drive (`bin/strata/<tag>.tar.gz`) or builds a `llama-server` command for a profile with `extra_flags`.

## Driving it with verify_strata_tar_and_flags.py

- Run: `uv run --no-project --with pyyaml --with jsonschema python .agents/skills/verify-colab-run-llm/scripts/verify_strata_tar_and_flags.py`.
- Confirm exit code `0` and JSON output contains `"passed": true`, `"tar_safety": {"ok": true, ...}`, and `"llama_cpp_flag_aliases": {"ok": true, ...}`.

## Gotchas

- On Windows, `Path("/root/...").is_absolute()` is `False`, so `_safe_extract_tar()` checks `startswith("/")` directly on tar member names and symlink targets.
- Real Strata `install.sh` execution and upstream SHA-256 verification require a live network and Colab runtime, and are not exercised here.
