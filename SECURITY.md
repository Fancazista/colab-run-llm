# Security policy

## Supported versions

Only the latest commit on the `main` branch, version `0.1.0` in [`pyproject.toml`](pyproject.toml), receives security fixes. Older snapshots and forks do not receive fixes.

## Reporting a vulnerability

Do not report security vulnerabilities in public GitHub issues, discussions, or pull requests.

Report them privately through [GitHub Security Advisories](https://github.com/Fancazista/colab-run-llm/security/advisories/new).

Include enough detail to reproduce the issue:

- Affected file, module, or endpoint
- Steps to reproduce or a minimal proof of concept
- Expected behavior and actual behavior
- Potential impact, such as secret exposure, auth bypass, or remote code execution

Never attach live `LLM_API_KEY`, `COLAB_CONFIG_KEY`, `HF_TOKEN`, or `CF_TUNNEL_TOKEN` values. If you accidentally expose a secret, rotate it first.

A single author maintains this project on a best-effort basis with no fixed SLA. Expect an acknowledgement after the author reviews the report.

## Security model and known boundaries

`colab-run-llm` exposes a Colab-hosted inference backend over HTTPS through Cloudflare Tunnels. Keep these boundaries in mind when operating or auditing it:

- **Secrets stay in environment variables.** Subprocess launches pass `LLAMA_API_KEY`, `STRATA_API_KEY`, and `TUNNEL_TOKEN` through environment variables, never CLI flags. `SessionSecrets` and `TunnelConfig` mask values in `__repr__`.
- **Proxy authentication.** `KeepaliveProxyServer` checks `Authorization: Bearer <token>` on streaming SSE routes `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, and `/v1/messages`. `GET` and `HEAD /v1/colab-config` fail closed with HTTP `401` if the token is missing, wrong, or unconfigured. Non-streaming transparent routes, including `GET /v1/models`, forward directly and rely on the upstream engine, `llama-server` or `strata`, for authentication.
- **Tunnel routing.** Quick Tunnels use a random `trycloudflare.com` hostname. Named Tunnels require both `CF_TUNNEL_TOKEN` and `CF_TUNNEL_URL`. Setting only one raises `ValueError`. Cloudflare ingress must target `PROXY_PORT` at `127.0.0.1:18081`, not `18080`, or requests bypass the proxy, SSE auth checks, and `/v1/colab-config`.
- **Config discovery metadata.** `GET /v1/colab-config` returns non-secret runtime metadata only and sets `Cache-Control: no-store`, `X-Content-Type-Options: nosniff`, and `Referrer-Policy: no-referrer`. It never returns `LLM_API_KEY`, `HF_TOKEN`, or `CF_TUNNEL_TOKEN`.
- **Log redaction.** `SessionLogManager` redacts known session secrets from exported logs and `.zip` bundles. Still review logs before sharing them publicly.
- **Browser chat UI.** `src/colab_llm/web_ui.py` is a single-file HTML page with no external CDNs and no embedded API key. Set `ENABLE_CHAT_UI = False` in Cell 1 to disable it.
- **Remote connect launchers.** `scripts/connect.sh` and `scripts/connect.ps1` bootstrap `uv` if missing and run `colab-llm-connect` from the `main` tarball URL. If you prefer not to execute remote scripts directly, inspect those files first or clone the repository and run `scripts/update_clients.py`.

## Out of scope

Report vulnerabilities in upstream or third-party systems directly to their maintainers:

- Google Colab runtime and Google Drive
- Cloudflare Tunnel (`cloudflared`) and DNS
- Hugging Face Hub and third-party model weights
- `llama.cpp` / `llama-server`
- Strata
