---
name: formal-verify-sse-proxy
description: "Formally verify concurrency, auth ordering, cancellation, and error-propagation invariants of _ProxyHandler._handle_sse_stream, _stream_sse_response, and _fetch_upstream in src/colab_llm/proxy.py using TLA+ / TLC. Use whenever editing SSE streaming, chunk_queue, abort_event, Bearer auth, or request metrics in src/colab_llm/proxy.py."
---

# Formal verification: SSE Keepalive Proxy

Checks every interleaving of the handler thread (`_ProxyHandler._handle_sse_stream` / `_stream_sse_response`) and worker thread (`_fetch_upstream`) in `src/colab_llm/proxy.py` using **TLA+ with TLC**.

Read every TLC result with the pstack `/statechart` skill so invariant violations appear as shortest paths in plain words and passing checks draw the state-transition chart.

## Coverage record

- **Spec:** `.agents/skills/formal-verify-sse-proxy/specs/SseStreamProxy.tla`
- **Configs:** `SseStreamProxy.cfg` (passing invariants + liveness), `SseStreamProxy_abort_race.cfg` (open finding)
- **Runner:** `.agents/skills/formal-verify-sse-proxy/scripts/check_proxy_spec.py`
- **Covered file:** `src/colab_llm/proxy.py`
  - `_is_valid_bearer` (lines 52-58)
  - `_AbortableHTTPConnection` (lines 424-443)
  - `_ProxyHandler._handle_sse_stream` (lines 714-728)
  - `_ProxyHandler._stream_sse_response` (lines 739-861)
  - `_abort_upstream` (lines 763-770)
  - `_fetch_upstream` (lines 772-794)
- **Tool:** TLC 2.19 (`tla2tools.jar`, default `~/.local/share/tlaplus/tla2tools.jar` or `$TLA2TOOLS_JAR`) on OpenJDK 25
- **sync_commit:** `d5a4c378426b4b9dbb78568e4625f9fc70fa5c83`

Move `sync_commit` forward **only** after confirming that `SseStreamProxy.tla` still matches `src/colab_llm/proxy.py` at the new commit and re-running the check.

## When to run

Run this skill when a change touches:
- Bearer auth checks on streaming SSE endpoints
- `chunk_queue` producer/consumer handling or sentinel values (`None`, `Exception`)
- `abort_event`, `conn.close()`, `sock.shutdown()`, or `worker.join()`
- `client_disconnected` / `upstream_failed` precedence in request metrics

Start with the sync check:

```bash
uv run --no-project python .agents/skills/formal-verify-sse-proxy/scripts/check_proxy_spec.py --check-sync
```

If it prints `DRIFT`, inspect `git diff d5a4c378426b4b9dbb78568e4625f9fc70fa5c83..HEAD -- src/colab_llm/proxy.py` and confirm whether the changed lines affect any modeled step before running TLC.

## Commands

Run the baseline check (must exit 0; ~1 second):

```bash
uv run --no-project python .agents/skills/formal-verify-sse-proxy/scripts/check_proxy_spec.py
```

Prove every safety invariant still catches its broken variant:

```bash
uv run --no-project python .agents/skills/formal-verify-sse-proxy/scripts/check_proxy_spec.py --mutate
```

Check `NoRequestAfterAbort` directly (exits 0 while `CheckAbortBeforeReq = TRUE`):

```bash
uv run --no-project python .agents/skills/formal-verify-sse-proxy/scripts/check_proxy_spec.py --check-finding
```

## Properties and harms

| Property | Plain-sentence guarantee | Harm if broken |
| :--- | :--- | :--- |
| `AuthBeforeUpstream` | Unauthenticated SSE requests never start `_fetch_upstream` or call `conn.request()`. | Unauthorized callers trigger GPU inference and consume the Colab session. |
| `WorkerTerminalOrAborted` | `_fetch_upstream` never exits without either sending a terminal sentinel (`None` or `Exception`) or observing `abort_event`. | The handler loops waiting on `chunk_queue.get()` and hangs the request until client disconnect. |
| `AbortEventSetOnHandlerDone` | Whenever an authenticated handler finishes, `abort_event` has been set. | The background worker keeps reading from `llama-server`/`strata` after the HTTP response ends. |
| `NoFalseSuccessOnUpstreamError` | An upstream error without client disconnect reports `status_code = 502` and `finish_reason = "upstream_error"`. | Failed generations are mislogged as HTTP 200 successes in session metrics. |
| `ClientDisconnectPrecedence` | When `client_disconnected` is true, `finish_reason` is `"client_disconnect"`. | Client aborts are misattributed to upstream errors. |
| `NoLeakedConn` | After both handler and worker finish, no upstream socket stays open. | Exhausted sockets / wedged upstream slots on long Colab sessions. |
| `NoHang` (liveness) | The handler always reaches `"done"` under weak fairness. | Streaming requests stall indefinitely behind Cloudflare Quick Tunnel. |
| `WorkerAlwaysFinishes` (liveness) | Once started, `_fetch_upstream` always reaches `"w_done"` under weak fairness. | Orphaned daemon threads accumulate on the proxy. |
| `NoRequestAfterAbort` | `_fetch_upstream` does not call `conn.request()` after `_abort_upstream()` sets `abort_event`. | Wasted upstream generation after the client already disconnected. |

## Resolved finding

`NoRequestAfterAbort` failed at `77044d0d5252a19a2edd8a0940d3a915ec04cb7f`. `test_sse_client_disconnect_before_worker_request_skips_upstream` in `tests/test_proxy.py` reproduced the failure.
1. The request passes `_is_valid_bearer()` (line 521).
2. The handler calls `worker.start()` for `_fetch_upstream` (line 644).
3. Before the worker executes `conn.request()`, the handler detects a closed client socket and enters `finally`.
4. `_abort_upstream()` sets `abort_event` (line 610), finds `conn.sock` is `None`, and calls `conn.close()` as a no-op.
5. Before the fix, `_fetch_upstream` did not check `abort_event.is_set()` before `conn.request()`, so it opened a new upstream connection.

The fix returns early in `_fetch_upstream` when `abort_event.is_set()`. `_AbortableHTTPConnection.connect()` re-checks `abort_event` before and after `socket.create_connection()`. Both `.cfg` files set `CheckAbortBeforeReq = TRUE`, and `SseStreamProxy.cfg` checks `NoRequestAfterAbort` on every run.

## Real bug vs modeling error

1. Open the TLC counterexample with `/statechart` to read the shortest path.
2. Map each TLA+ action back to the exact line in `src/colab_llm/proxy.py` named in the spec comment.
3. Ask two questions:
   - **Can the real Python code actually execute that transition order?** If yes, it is a real bug (or intentional tradeoff to document). Do not weaken the invariant.
   - **Is the transition blocked by a lock, guard, or ordering in Python that the model omitted?** If yes, it is a modeling error: tighten the action guard in `SseStreamProxy.tla`, add a comment citing the exact Python line, and re-run both base and `--mutate`.

## Updating the verification

When changing `src/colab_llm/proxy.py` intentionally:
1. Update the corresponding action or invariant in `specs/SseStreamProxy.tla`.
2. Re-run `check_proxy_spec.py` (must pass) and `check_proxy_spec.py --mutate` (every mutation must print `CAUGHT`).
3. Update line citations in this file and in `SseStreamProxy.tla`.
4. Advance `sync_commit` in this file to the new commit only after confirming the spec matches the code.

## Scope and limitations

Verified within these bounds:
- Single concurrent SSE request (2 threads: 1 handler, 1 worker)
- `MaxChunks = 2` upstream data chunks (315 generated / 214 distinct states)
- Unbounded FIFO `queue.Queue` (matches stdlib default)
- Weak fairness on handler and worker actions

Not covered:
- Multiple simultaneous requests contending on `llama-server` slots or `_log_lock`
- OS-level TCP/socket semantics (`select.select`, `MSG_PEEK`, `sock.shutdown` raising/blocking during `conn.request`)
- Actual Python `worker.join(timeout=1.0)` timing behavior or `cloudflared` buffering
- Non-streaming transparent routes (`_handle_transparent`), `/v1/colab-config` (`_send_runtime_config`), and `_SseMetricsCollector` byte parsing
