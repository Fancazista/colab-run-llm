# Client config updater

Client config updater writes atomic configuration updates for `pi`, Hermes Agent, DeepSeek Harness (`dsh`), and Claude Code from a tunnel URL, API key, model alias, context window, and optional profile slug.

## Sub-features

- `client-pi` creates or updates `~/.pi/agent/models.json` under `providers.<provider_name>`.
- `client-hermes` updates the managed keys under `model:` in `~/.hermes/config.yaml`.
- `client-dsh` updates `~/.dsh/.credentials.yaml` and `profiles/{web,desktop}/cordis.patch.yml` under `--dsh-home` or `$DSH_HOME`.
- `client-claude` updates `~/.claude/settings.json` or `--claude-settings` with `ANTHROPIC_BASE_URL` (without `/v1`), `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_MODEL`, and default tier model environment variables.
- `client-connect-scripts` confirms `scripts/connect.sh` and `scripts/connect.ps1` install `uv` if missing and invoke `colab-llm-connect` from the GitHub archive tarball without requiring `git`.
- `client-profile-caps` loads vision, reasoning, and per-thinking-level sampling metadata from `--profile <owner>/<model>`. It accepts optional `--engine` (`llama.cpp` or `strata`) to validate compatibility, resolve `strata.vision` via `resolve_effective_vision`, and warn on engine or control-vector mismatches. It passes `thinking_level_map` and `sampling_by_thinking_level` to `pi` through `update_pi_models_json`, and does not pass them to `dsh`.
- `client-remote-config-autofetch` fetches `GET <url>/v1/colab-config` using `--config-key` or `--api-key` when `--model` or `--ctx` is omitted. Live `remote_cfg["vision"]` takes precedence over static `--profile` YAML; explicit `--vision` overrides with a stderr warning when the server reports `vision=false`.

## How to get to it (user POV)

- Run `uv run scripts/update_clients.py --url <url> --api-key <key>` from a local checkout. It fetches model, context, vision, and reasoning from `GET <url>/v1/colab-config`. Pass `--config-key <key>` when `COLAB_CONFIG_KEY` differs from `LLM_API_KEY`, or pass `--model`, `--ctx`, or `--profile` to override.
- Run `scripts/connect.sh` on macOS or Linux, or `scripts/connect.ps1` in Windows PowerShell, from the raw GitHub URL. Both scripts install `uv` if missing and call `uvx --from https://github.com/Fancazista/colab-run-llm/archive/refs/heads/main.tar.gz colab-llm-connect`.

## Driving it with uv

Preconditions:

- Create a disposable directory `TMP_HOME="$(mktemp -d)"` so the user's real `~/.pi`, `~/.hermes`, `~/.dsh`, and `~/.claude` are never touched.
- Define `EVIDENCE_DIR` outside the repo and run commands in Git Bash or a POSIX shell. PowerShell 5.1 does not support `env -u`.
- Working directory is the repository root.

- Update all clients in an isolated home directory. Run `env -u DSH_HOME HOME="$TMP_HOME" USERPROFILE="$TMP_HOME" uv run --no-project --with pyyaml scripts/update_clients.py --url "https://example.trycloudflare.com" --api-key "verify-key-123" --model "ista-daslab/qwen4-35b-a3b-gsq-rco" --ctx 131072 --profile "ista-daslab/qwen4-35b-a3b-gsq-rco" --dsh-home "$TMP_HOME/.dsh" --claude-settings "$TMP_HOME/.claude/settings.json"`. The command exits `0`, and stdout lists updated `pi`, Hermes, DSH, and Claude Code paths inside `$TMP_HOME`.
- Inspect written files. Confirm `$TMP_HOME/.pi/agent/models.json`, `$TMP_HOME/.hermes/config.yaml`, `$TMP_HOME/.dsh/.credentials.yaml`, `$TMP_HOME/.dsh/profiles/web/cordis.patch.yml`, `$TMP_HOME/.dsh/profiles/desktop/cordis.patch.yml`, and `$TMP_HOME/.claude/settings.json` exist and contain `https://example.trycloudflare.com` and `ista-daslab/qwen4-35b-a3b-gsq-rco`.
- Unit tests. Run `uv run --no-project --with pytest --with pyyaml pytest tests/test_client_config.py -v`. The command exits `0`.
- Proof. Copy the command output and sanitized file excerpts, with `verify-key-123` redacted, to `$EVIDENCE_DIR/client-config.txt`, then delete `$TMP_HOME`.

## Gotchas

- On Windows, Python's `Path.home()` reads `USERPROFILE` rather than `HOME`. Set both `HOME` and `USERPROFILE` to `$TMP_HOME`.
- Never point `--dsh-home` at the user's real `~/.dsh`, and unset `DSH_HOME` when testing default path resolution.
- Context windows below `64000` emit an expected warning to stderr for Hermes.
