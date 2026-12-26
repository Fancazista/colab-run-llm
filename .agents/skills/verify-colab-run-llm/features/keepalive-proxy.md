# Keepalive SSE proxy

Keepalive SSE proxy sits between `cloudflared` and the inference engine on `127.0.0.1`, enforcing Bearer authentication, emitting SSE `: keepalive` comments during long prefills, enforcing `MAX_INPUT_TOKENS`, and redacting secrets from event logs.

## Sub-features

- `proxy-auth-sse` rejects unauthenticated streaming `POST /v1/chat/completions`, `POST /v1/completions`, `POST /v1/responses`, and `POST /v1/messages` with HTTP `401` (failing closed when `api_key` is empty) and emits an `auth_failed` event.
- `proxy-body-and-stream-limits` routes `GET`/`HEAD` `/`, `/chat`, and `/v1/colab-config` before reading bodies, enforces `max_body_bytes` (default `32 MiB`, HTTP `413`), rejects invalid/negative `Content-Length` (`400`) and `Transfer-Encoding: chunked` (`501`), caps active SSE streams at `max_concurrent_streams` (default `32`, HTTP `503`), and streams non-metric transparent responses via `resp.read1(16384)`.
- `proxy-openai-responses` streams `/v1/responses` with `: keepalive` comments, parses Responses API SSE TTFT deltas and terminal `response.completed`/`response.incomplete`/`response.failed` usage (`input_tokens`, `output_tokens`, `input_tokens_details.cached_tokens`) and status, and never injects `stream_options.include_usage`.
- `proxy-anthropic-messages` streams `/v1/messages` with `: keepalive` comments, parses Anthropic SSE usage/stop_reason, and never injects `stream_options.include_usage`.
- `proxy-transparent-models` forwards `GET /v1/models` transparently to the upstream engine (which enforces auth for non-streaming requests in production).
- `proxy-sse-keepalive` returns `200 text/event-stream` immediately and emits `: keepalive` comments while the upstream delays before sending `[DONE]`.
- `proxy-max-input-tokens` rejects oversized POST bodies (`len(body) // 4 > max_input_tokens`) with HTTP `413` before Bearer auth. This applies to `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, and `/v1/messages` whether `stream` is `true` or `false`.
- `proxy-log-redaction` writes `proxy-events.jsonl` without leaking the Bearer token.
- `proxy-sse-upstream-error` emits a `data: {"error": {"message": "...", "type": "upstream_error"}}` SSE event before closing when the upstream fails or refuses connection, instead of returning an empty `200 OK` stream.
- `proxy-abort-before-connect` checks `abort_event.is_set()` before `conn.request()` in `_fetch_upstream` and re-checks before and after `socket.create_connection()` inside `_AbortableHTTPConnection.connect()`. Disconnecting before the worker connects skips upstream completely without leaking a socket. Formally checked by `.agents/skills/formal-verify-sse-proxy/`.
- `proxy-chat-ui` serves the optional zero-dependency HTML chat page on `GET`/`HEAD` `/` and `/chat` with `Cache-Control: no-store`, `Referrer-Policy: no-referrer`, `X-Content-Type-Options: nosniff`, strict CSP (`connect-src 'self'`), and no embedded API key. Setting `ENABLE_CHAT_UI = False` in Cell 1 passes `chat_ui_html=None`, leaving `/` transparent to the upstream engine.
- `proxy-colab-config` serves `GET`/`HEAD /v1/colab-config` directly from `KeepaliveProxyServer` (never forwarded upstream) with fail-closed Bearer auth (`COLAB_CONFIG_KEY` or `api_key`), `Cache-Control: no-store`, `Referrer-Policy: no-referrer`, `X-Content-Type-Options: nosniff`, and atomic updates via `set_runtime_config()`.

## How to get to it (user POV)

- Started automatically by Cell 4 of `notebooks/colab_serve.ipynb` on `127.0.0.1:18081`.
- Driven locally in isolation via `.agents/skills/verify-colab-run-llm/scripts/verify_proxy.py`.

## Driving it with verify_proxy.py

Preconditions:

- Working directory is the repository root.
- `uv` is available on `PATH`.
- `EVIDENCE_DIR` is created outside the repo.

- **Run isolated proxy harness.** Run `uv run --no-project --with pyyaml --with jsonschema python .agents/skills/verify-colab-run-llm/scripts/verify_proxy.py --evidence-dir "$EVIDENCE_DIR/keepalive-proxy"`. Exit code `0` and stdout prints JSON with `"passed": true`.
- **Verify doctor and checks.** Confirm `report.json` shows `doctor.ok: true` and all 14 `checks.*` entries passing: `checks.auth_unauthenticated_sse.status: 401`, `checks.transparent_models.status: 200`, `checks.sse_keepalive` (`keepalive_count >= 1`, `has_done: true`), `checks.responses_sse` (`unauth_status: 401`, `status: 200`, `keepalive_count >= 1`, `has_response_completed: true`, `stream_options_absent: true`), `checks.anthropic_messages_sse` (`unauth_status: 401`, `status: 200`, `keepalive_count >= 1`, `has_message_stop: true`, `stream_options_absent: true`), `checks.colab_config` (`unauth_status: 401`, `wrong_key_status: 401`, `status: 200`, `head_status: 200`, `updated_base_url: "https://updated.example.com"`, `secret_leaked: false`), `checks.max_input_tokens_413.status: 413`, `checks.log_redaction.api_key_leaked: false`, `checks.chat_ui_root.ok: true`, `checks.upstream_refused_sse_error.ok: true`, `checks.empty_key_sse_401.status: 401`, `checks.body_limits_413_400_501` (`413`, `400`, `501`), `checks.sse_concurrency_503` (`first_status: 200`, `second_status: 503`), and `checks.transparent_large_stream` (`40960` bytes intact).
- **Confirm cleanup.** Verify `report.json` and `proxy-events.jsonl` remain in `$EVIDENCE_DIR/keepalive-proxy` after the script exits, and no listener remains on `report.proxy_port` or `report.upstream_port`.

## Gotchas

- `KeepaliveProxyServer` enforces Bearer auth directly on streaming SSE requests (`_handle_sse_stream`). Non-streaming transparent routes (`_handle_transparent`, including `GET /v1/models`) rely on the upstream engine (`llama-server` or `strata`) for auth, so the stub upstream returns `200`.
- This harness uses a local stub upstream, not `llama-server`, `strata`, or `cloudflared`. Real GPU prefill cancellation and Cloudflare tunnel timeouts are not exercised locally.
- The script picks ephemeral ports (`0`), so concurrent runs do not collide.
- Never pass a real `LLM_API_KEY` or `HF_TOKEN`; the script generates a disposable key per run.
