# Client configuration

Cell 4 of `notebooks/colab_serve.ipynb` prints a ready-to-run command using `scripts/update_clients.py`. It updates local client configs atomically with `.bak` backups and `0600` permissions on POSIX.

```bash
uv run scripts/update_clients.py \
  --url "https://<your-tunnel>.trycloudflare.com" \
  --api-key "<YOUR_SESSION_API_KEY>"
```

When `--model` and `--ctx` are omitted, the CLI fetches `model`, `context_window`, `max_tokens`, `vision`, and `reasoning` from `GET <url>/v1/colab-config`. Add `--config-key "<YOUR_COLAB_CONFIG_KEY>"` when `COLAB_CONFIG_KEY` differs from `LLM_API_KEY`. See [Tunnels and config discovery](tunnels.md).

## Use it like ChatGPT without a coding CLI

Consumer `chatgpt.com` and `claude.ai` web apps do not support custom API endpoints. Use either option below:

1. **Built-in Web Chat.** Leave `ENABLE_CHAT_UI = True` in Cell 1, click **Open Web Chat** in Cell 4, and paste your session API key. Messages stay in browser memory and stream through `KeepaliveProxyServer` with Bearer auth on both `llama.cpp` and `strata`. Set `ENABLE_CHAT_UI = False` in Cell 1 to skip the HTML page and print plain text in Cell 4.
2. **Desktop chat apps such as Chatbox, Cherry Studio, Jan, and Msty.** Choose **Custom OpenAI-compatible provider** and paste these 3 values from Cell 4:

| Field | Value from Cell 4 |
| :--- | :--- |
| **Base URL** | `https://<your-tunnel>.trycloudflare.com/v1` |
| **API Key** | Session key printed in Cell 4, or your `LLM_API_KEY` Colab Secret |
| **Model** | Model alias printed in Cell 4 |

## No-clone quick setup on macOS, Linux, and Windows

Use these commands without cloning the repo, installing Python, or installing `git`. Each script installs `uv` if missing and runs `colab-llm-connect` directly from the GitHub source archive. It updates all 4 clients, `claude`, `pi`, `hermes`, and `dsh`, with `.bak` backups and preserves `!!js` YAML tags.

macOS / Linux:

```bash
curl -fsSL https://raw.githubusercontent.com/Fancazista/colab-run-llm/main/scripts/connect.sh | bash -s -- \
  --url "https://<your-tunnel>.trycloudflare.com" \
  --api-key "<YOUR_SESSION_API_KEY>"
```

Windows PowerShell:

```powershell
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/Fancazista/colab-run-llm/main/scripts/connect.ps1))) `
  --url "https://<your-tunnel>.trycloudflare.com" `
  --api-key "<YOUR_SESSION_API_KEY>"
```

Append `--client claude`, `pi`, `hermes`, or `dsh` to update a single client. Append `--config-key "<YOUR_COLAB_CONFIG_KEY>"` only if `COLAB_CONFIG_KEY` differs from `LLM_API_KEY`.

## Supported CLI clients

- **`--client pi`** updates `~/.pi/agent/models.json` under `providers.colab-llm`, customizable with `--provider-name`. It sets `api: "openai-completions"`, `authHeader: true`, and `llama-server` compatibility flags: `supportsStore: false`, `supportsDeveloperRole: false`, `supportsReasoningEffort`, `supportsUsageInStreaming: true`, `maxTokensField: "max_tokens"`, `thinkingFormat`, and `thinkingTokenBudgetField: "thinking_budget_tokens"`. It also sets `reasoning`, `thinkingLevelMap`, `input` with `["text", "image"]` for vision profiles, `maxTokens` defaulting to `min(32768, max(1024, ctx // 2))`, and optional `samplingParamsByThinkingLevel`.
- **`--client hermes`** updates the 5 managed keys `default`, `provider`, `base_url`, `api_key`, and `context_length` under `model:` in `~/.hermes/config.yaml` and warns if `context_length < 64000`, defined by `HERMES_MIN_CONTEXT`.
- **`--client dsh`**, included in `--client all`, atomically updates `~/.dsh/.credentials.yaml` with `version: 1` and `refs.<PROVIDER>_API_KEY` while preserving existing `records` and `refs`. It also updates `~/.dsh/profiles/{web,desktop}/cordis.patch.yml` from `DSH_DEFAULT_PROFILES` with a default stream idle timeout of `900_000 ms` under `llm-pi-ai.config.providers.<provider_name>`, preserving other providers and `!!js` tags. Override `$DSH_HOME` with `--dsh-home`.
- **`--client claude`**, included in `--client all`, atomically updates `~/.claude/settings.json`, overridable with `--claude-settings`, with a `.bak` backup and `0600` permissions on POSIX. It preserves existing keys and unrelated `env` entries. It sets `ANTHROPIC_BASE_URL` to the tunnel root **without** `/v1`, `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_MODEL`, `ANTHROPIC_DEFAULT_SONNET_MODEL`, `ANTHROPIC_DEFAULT_OPUS_MODEL`, and `ANTHROPIC_DEFAULT_HAIKU_MODEL`. Both `llama-server` and `strata` serve Anthropic Messages at `POST /v1/messages` natively.
- **Any OpenAI-compatible SDK.** Set `base_url` to `https://<your-tunnel>.trycloudflare.com/v1`, `api_key` to your session key, and `model` to the alias printed in Cell 4.

### Claude Code notes

- Set `ANTHROPIC_BASE_URL` to the root URL without `/v1` or a trailing slash. The Anthropic SDK appends `/v1/messages` automatically. `normalize_anthropic_base_url()` handles this in `update_clients.py`.
- Use `ANTHROPIC_AUTH_TOKEN`, which sends `Authorization: Bearer <key>`, instead of `ANTHROPIC_API_KEY`, which sends `x-api-key`.
- If you previously signed in with an Anthropic subscription, run `/logout` inside Claude Code so it uses `ANTHROPIC_AUTH_TOKEN` instead of cached credentials.

## Profile capability flags

- `GET /v1/colab-config` already supplies vision, reasoning, and per-thinking-level sampling metadata automatically when `--model` or `--ctx` is omitted.
- `--profile <owner>/<model>` is only needed offline or to override fetched metadata from local `profiles/<owner>/<model>.yaml`. Live `/v1/colab-config` `vision` still takes precedence over static profile YAML so clients never advertise vision on a server started without it.
- Explicit `--vision`, `--no-reasoning`, and `--max-tokens` flags override both fetched and profile defaults. Passing `--vision` when the server reports `vision=false` emits a warning on `stderr`.

## Storage and CLI options

| Flag | Required | Purpose |
| :--- | :---: | :--- |
| `--url` | Yes | Cloudflare Tunnel URL, Quick or Named, with or without `/v1`. |
| `--api-key` | Yes | Session Bearer API key written to client configs. |
| `--config-key` | No | Dedicated Bearer key for `GET /v1/colab-config` when `COLAB_CONFIG_KEY` differs from `LLM_API_KEY`. Defaults to `--api-key`. |
| `--model` | No | Model alias exposed by `/v1/models`. Auto-fetched from `/v1/colab-config` if omitted. |
| `--ctx` | No | Per-slot context window in tokens. Auto-fetched from `/v1/colab-config` if omitted. |
| `--profile` | No | Local `<owner>/<model>` slug to load vision, reasoning, and sampling metadata. |
| `--engine` | No | `llama.cpp` or `strata`. Validates `--profile` compatibility and emits engine/control-vector warnings when omitted or mismatched. |
| `--client` | No | `pi`, `hermes`, `dsh`, `claude`, or `all`. Defaults to `all`. |
| `--provider-name` | No | Provider slug in `pi` `models.json` and DSH `cordis.patch.yml`. Defaults to `colab-llm`. |
| `--dsh-home` | No | Override DeepSeek Harness home directory. Defaults to `$DSH_HOME` or `~/.dsh`. |
| `--claude-settings` | No | Override Claude Code `settings.json` path. Defaults to `~/.claude/settings.json`. |
| `--vision` | No | Force `input: ["text", "image"]` in `pi`. |
| `--no-reasoning` | No | Disable reasoning support in `pi`. |
| `--max-tokens` | No | Override `maxTokens` for `pi`. |

## Testing safely

When running `scripts/update_clients.py` for verification, always pass a disposable `HOME`, `USERPROFILE` on Windows, and `--dsh-home` so real client configs are untouched.

## Related docs

- [Models and GPU profiles](models.md)
- [Inference engines and notebook cells](engines.md)
