# Tunnels and Runtime Config Discovery

`colab-run-llm` exposes your Colab GPU over HTTPS using Cloudflare Tunnel (`cloudflared`). Normal users need zero setup. Power users can optionally bind a fixed domain with a remotely-managed Cloudflare Named Tunnel and let agents discover the active model settings automatically.

## Default: Quick Tunnel (zero setup)

If you do not set `CF_TUNNEL_TOKEN` or `CF_TUNNEL_URL`, the notebook starts a Cloudflare Quick Tunnel (`https://<random>.trycloudflare.com`).

- No Cloudflare account, domain, or DNS setup required.
- Generates a random URL every session (and a random `LLM_API_KEY` if unset).
- Works immediately with the Web Chat UI, desktop apps, and `connect.sh` / `connect.ps1`.

## Optional: Persistent Named Tunnel (fixed URL)

Use a remotely-managed Cloudflare Named Tunnel when you want to turn Colab on and off while keeping the exact same HTTPS URL and API key in Claude Code, `pi`, Hermes, DeepSeek Harness, or custom apps.

### One-time Cloudflare setup

1. Create a free Cloudflare account and add a domain managed by Cloudflare DNS.
2. Open **Zero Trust → Networks → Tunnels** and create a new **Cloudflared** tunnel (remotely-managed).
3. Add a **Public Hostname** route (for example `llm.yourdomain.com`) pointing to:
   - Service type: `HTTP`
   - URL: `127.0.0.1:18081` (the `KeepaliveProxyServer` port, **not** `18080`)
4. Copy the tunnel token shown by Cloudflare.

> **Port invariant:** Point Cloudflare at `127.0.0.1:18081` (`PROXY_PORT` in Cell 1). Pointing directly at `18080` bypasses SSE keepalives, Bearer auth on streaming routes, the Web Chat UI, and `/v1/colab-config`.

### Colab Secrets

Add these secrets in Colab (**key icon** in the left sidebar) and enable **Notebook access** for each:

| Secret | Required? | Purpose |
| :--- | :---: | :--- |
| `CF_TUNNEL_TOKEN` | Named tunnel only | Remotely-managed tunnel token. Passed only via `TUNNEL_TOKEN` env var (never CLI flags) and redacted from logs. |
| `CF_TUNNEL_URL` | Named tunnel only | Fixed HTTPS URL (for example `https://llm.yourdomain.com`). Trailing slashes are stripped; non-`https://` values fail fast. |
| `LLM_API_KEY` | Recommended | Fixed Bearer API key for inference (otherwise generated randomly every run). |
| `COLAB_CONFIG_KEY` | Optional | Separate Bearer key for `GET /v1/colab-config`. Defaults to `LLM_API_KEY` when unset. |

Mode selection is automatic:

- **Neither** `CF_TUNNEL_TOKEN` nor `CF_TUNNEL_URL` set → Quick Tunnel (`Tunnel mode: quick`).
- **Both** set → Named Tunnel (`Tunnel mode: named (https://...)`).
- **Only one** set → Fails fast with `ValueError` naming the missing secret.

When Colab is **stopped**, Cloudflare returns HTTP `530` (Error 1033, tunnel offline). When Colab starts again, the same URL and API key resume automatically.

> **Single active notebook per token:** Do not run two Colab notebooks simultaneously with the same `CF_TUNNEL_TOKEN`. Cloudflare load-balances traffic across all connected replicas, which splits KV caches and can route requests to different models.

## Runtime config endpoint (`GET /v1/colab-config`)

`KeepaliveProxyServer` serves `GET` and `HEAD /v1/colab-config` directly (never forwarded upstream) on both Quick Tunnels and Named Tunnels.

### Authentication

Send `Authorization: Bearer <token>`, where `<token>` is:

- `COLAB_CONFIG_KEY` if set in Colab Secrets, otherwise
- the session `LLM_API_KEY` (or generated key).

Requests with a missing/wrong token receive HTTP `401`. If both keys are empty, the route fails closed with HTTP `401`. Responses include `Cache-Control: no-store`, `X-Content-Type-Options: nosniff`, and `Referrer-Policy: no-referrer`.

### Response schema

Contains only non-secret runtime metadata (never API keys, `HF_TOKEN`, or tunnel tokens):

```json
{
  "schema_version": 1,
  "status": "ready",
  "base_url": "https://llm.yourdomain.com",
  "openai_base_url": "https://llm.yourdomain.com/v1",
  "model": "ista-daslab/qwen4-35b-a3b-gsq-rco",
  "engine": "strata",
  "gpu_tier": "t4_16gb",
  "mode": "single",
  "context_window": 131072,
  "parallel": 1,
  "max_tokens": 32768,
  "vision": false,
  "reasoning": {
    "supported": true,
    "thinking_format": "openai",
    "level_map": { "off": "none", "minimal": null },
    "budget_field": "thinking_budget_tokens",
    "sampling_by_thinking_level": {}
  },
  "sampling": { "temperature": 0.6, "top_p": 0.95 },
  "chat_ui_enabled": true
}
```

### Auto-syncing clients from `/v1/colab-config`

When using `colab-llm-connect` (or `scripts/update_clients.py`), omit `--model` and `--ctx` to auto-fetch them (along with `max_tokens`, `vision`, and `reasoning` settings) from `/v1/colab-config`:

```bash
uvx --from https://github.com/Fancazista/colab-run-llm/archive/refs/heads/main.tar.gz \
  colab-llm-connect --url "https://llm.yourdomain.com" --api-key "<YOUR_LLM_API_KEY>"
```

Pass `--config-key "<YOUR_COLAB_CONFIG_KEY>"` if `COLAB_CONFIG_KEY` differs from `LLM_API_KEY`. Explicit `--model` or `--ctx` flags override fetched values.
