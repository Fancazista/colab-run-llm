# Tunnels and runtime config discovery

`colab-run-llm` exposes your Colab GPU over HTTPS through `cloudflared`. The default setup needs no Cloudflare account or domain. If you own a domain on Cloudflare DNS, you can add a remotely managed Named Tunnel to keep one fixed URL and API key across sessions.

## Default Quick Tunnel

If you leave `CF_TUNNEL_TOKEN` and `CF_TUNNEL_URL` unset, the notebook starts a Cloudflare Quick Tunnel at a random `https://<random>.trycloudflare.com` URL.

- You need no Cloudflare account, domain, or DNS setup.
- Each session gets a new URL, and a new `LLM_API_KEY` if you did not set one.
- The Web Chat UI, desktop apps, and `connect.sh` or `connect.ps1` work without extra configuration.

## Optional persistent Named Tunnel

Use a remotely managed Cloudflare Named Tunnel when you want to stop and restart Colab while keeping the same HTTPS URL and API key in Claude Code, `pi`, Hermes, DeepSeek Harness, or custom apps.

### One-time Cloudflare setup

1. Create a free Cloudflare account and add a domain managed by Cloudflare DNS.
2. Open Zero Trust, then Networks, then Tunnels, and create a remotely managed `cloudflared` tunnel.
3. Add a Public Hostname route such as `llm.yourdomain.com` pointing to service type `HTTP` and URL `127.0.0.1:18081`.
4. Copy the tunnel token shown by Cloudflare.

Point Cloudflare at `127.0.0.1:18081`, which is `PROXY_PORT` in Cell 1. Pointing directly at `18080` bypasses SSE keepalives, Bearer auth on streaming routes, the Web Chat UI, and `/v1/colab-config`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/visuals/tunnels-dark.png">
  <img alt="Cloudflare Quick and Named Tunnel routing to KeepaliveProxyServer on port 18081" src="../assets/visuals/tunnels-light.png">
</picture>

### Colab secrets

Open the key icon in the Colab left sidebar, add these secrets, and enable Notebook access for each one.

| Secret | Required | Purpose |
| :--- | :---: | :--- |
| `CF_TUNNEL_TOKEN` | Named tunnel only | Remotely managed tunnel token. Passed through the `TUNNEL_TOKEN` env var, never on the command line, and redacted from logs. |
| `CF_TUNNEL_URL` | Named tunnel only | Fixed HTTPS URL such as `https://llm.yourdomain.com`. The loader strips trailing slashes and fails fast on non-`https://` values. |
| `LLM_API_KEY` | Recommended | Fixed Bearer API key for inference. If unset, each run generates a random key. |
| `COLAB_CONFIG_KEY` | Optional | Separate Bearer key for `GET /v1/colab-config`. Defaults to `LLM_API_KEY` when unset. |

The notebook selects the tunnel mode from those two secrets.

- When neither `CF_TUNNEL_TOKEN` nor `CF_TUNNEL_URL` is set, the notebook starts a Quick Tunnel and prints `Tunnel mode: quick`.
- When both secrets are set, the notebook starts a Named Tunnel and prints `Tunnel mode: named (<url>)`.
- When only one secret is set, `load_session_secrets()` raises `ValueError` and names the missing secret.

While Colab is stopped, Cloudflare returns HTTP `530` with Error `1033`. When you start Colab again, the same URL and API key resume.

Run only one active Colab notebook per `CF_TUNNEL_TOKEN`. Cloudflare load-balances requests across every connected replica, which splits KV caches and can route requests to different models.

## Runtime config endpoint

`KeepaliveProxyServer` serves `GET /v1/colab-config` and `HEAD /v1/colab-config` directly on both Quick Tunnels and Named Tunnels. It never forwards those requests upstream.

### Authentication

Send `Authorization: Bearer <token>`. The accepted token is `COLAB_CONFIG_KEY` when set in Colab Secrets, or the session `LLM_API_KEY` otherwise.

A missing or wrong token returns HTTP `401`. If both keys are empty, the route also returns HTTP `401`. Responses include `Cache-Control: no-store`, `X-Content-Type-Options: nosniff`, and `Referrer-Policy: no-referrer`.

Custom Cloudflare zones with Browser Integrity Check enabled block Python's default `urllib` user agent with HTTP `403` and Error `1010`. `colab-run-llm` sends `User-Agent: colab-run-llm/1.0` on tunnel auth checks and `colab-llm-connect` config fetches.

### Response schema

The response holds non-secret runtime metadata. It never includes API keys, `HF_TOKEN`, or tunnel tokens.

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

### Auto-syncing clients

When you run `colab-llm-connect` or `scripts/update_clients.py`, omit `--model` and `--ctx` to fetch them from `/v1/colab-config`. That also loads `max_tokens`, `vision`, and `reasoning` settings.

```bash
uvx --from https://github.com/Fancazista/colab-run-llm/archive/refs/heads/main.tar.gz \
  colab-llm-connect --url "https://llm.yourdomain.com" --api-key "<YOUR_LLM_API_KEY>"
```

Pass `--config-key "<YOUR_COLAB_CONFIG_KEY>"` when `COLAB_CONFIG_KEY` differs from `LLM_API_KEY`. Explicit `--model` and `--ctx` flags override the fetched values.
