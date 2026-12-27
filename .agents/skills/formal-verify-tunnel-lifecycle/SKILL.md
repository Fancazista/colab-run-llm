---
name: formal-verify-tunnel-lifecycle
description: "Formally verify tunnel mode selection, TUNNEL_TOKEN handling, Named Tunnel URL stability, watchdog recovery, and /v1/colab-config auth and URL convergence using TLA+ / TLC. Use whenever editing src/colab_llm/secrets_mgr.py, src/colab_llm/tunnel.py, _send_runtime_config in src/colab_llm/proxy.py, or watchdog tunnel restart callbacks in notebooks/colab_serve.ipynb."
---

# Formal verification of tunnel lifecycle and runtime config

Checks every combination of Colab Secrets, crashes, verification failures, and `/v1/colab-config` requests across `secrets_mgr.py`, `tunnel.py`, and `proxy.py` with TLA+ and TLC.

Read every TLC result with the pstack `/statechart` skill. Invariant violations appear as shortest paths in plain words, and passing checks draw the state-transition chart.

## Coverage record

- Spec: `.agents/skills/formal-verify-tunnel-lifecycle/specs/TunnelLifecycle.tla`
- Config: `.agents/skills/formal-verify-tunnel-lifecycle/specs/TunnelLifecycle.cfg`
- Runner: `.agents/skills/formal-verify-tunnel-lifecycle/scripts/check_tunnel_spec.py`
- Covered files:
  - `src/colab_llm/secrets_mgr.py`: `_resolve_tunnel_config`, `_normalize_tunnel_url`, `load_session_secrets`
  - `src/colab_llm/tunnel.py`: `build_named_tunnel_cmd`, `build_named_tunnel_env`, `start_tunnel`, `verify_or_restart_tunnel`, `SessionWatchdog`
  - `src/colab_llm/proxy.py`: `KeepaliveProxyServer.set_runtime_config`, `_send_runtime_config`
- Tool: TLC 2.19 (`tla2tools.jar`, default `~/.local/share/tlaplus/tla2tools.jar` or `$TLA2TOOLS_JAR`) on OpenJDK 25
- sync_commit: `da050263da84b1e5555f3708a33522468d83aa9a`

Move `sync_commit` forward only after you confirm `TunnelLifecycle.tla` matches the code at the new commit and re-run the check.

## When to run

Run this skill when a change touches:
- `CF_TUNNEL_TOKEN`, `CF_TUNNEL_URL`, or `COLAB_CONFIG_KEY` loading/validation
- `build_named_tunnel_cmd`, `build_named_tunnel_env`, or `start_tunnel` dispatch
- `verify_or_restart_tunnel` retry rules or `SessionWatchdog` recovery
- `KeepaliveProxyServer.set_runtime_config` or `_send_runtime_config` auth checks

Start with the sync check:

```bash
uv run --no-project python .agents/skills/formal-verify-tunnel-lifecycle/scripts/check_tunnel_spec.py --check-sync
```

## Commands

Run the baseline check. It takes about 1 second and exits 0:

```bash
uv run --no-project python .agents/skills/formal-verify-tunnel-lifecycle/scripts/check_tunnel_spec.py
```

Prove every safety invariant still catches its broken variant:

```bash
uv run --no-project python .agents/skills/formal-verify-tunnel-lifecycle/scripts/check_tunnel_spec.py --mutate
```

## Properties and harms

| Property | Plain-sentence guarantee | Harm if broken |
| :--- | :--- | :--- |
| `NoPartialNamedTunnelConfig` | Named tunnel mode starts only when both `CF_TUNNEL_TOKEN` and an `https://` `CF_TUNNEL_URL` are present. | Misconfigured notebooks start broken or insecure tunnels instead of failing fast. |
| `NoTokenInArgv` | Tunnel commands never pass `TUNNEL_TOKEN` on the `cloudflared` command line. | Tunnel credentials leak via process listings (`ps`) and logs. |
| `NamedTunnelUrlImmutable` | Restarting a named tunnel keeps the fixed hostname and never falls back to a random Quick Tunnel. | Transient tunnel restarts break persistent client URLs without warning. |
| `QuickTunnelConfigMatchesActiveUrl` | Whenever a Quick Tunnel is ready or recovered, `/v1/colab-config` returns the active tunnel URL. | Clients auto-configuring from `/v1/colab-config` receive a dead URL after watchdog recovery. |
| `NoSecurityFailureRestart` | `verify_or_restart_tunnel` never restarts `cloudflared` on an auth or security failure (`unauth_status != 401`). | Retries hide or repeat security misconfigurations instead of failing fast. |
| `ConfigAuthAlwaysFailClosed` | Unauthenticated requests to `/v1/colab-config` never receive HTTP `200`, even when both `COLAB_CONFIG_KEY` and `LLM_API_KEY` are empty. | Runtime model config leaks publicly. |
| `WatchdogEventuallyRecovers` (liveness) | After a server or tunnel crash under weak fairness, the watchdog returns the session to `ready`. | Sessions stay permanently down after a recoverable process crash. |

## Real bug vs modeling error

1. Open the TLC counterexample with `/statechart` to read the shortest path.
2. Map each TLA+ action back to the corresponding Python function in the coverage record above.
3. If the real Python code can execute that transition sequence, it is a real bug. Do not weaken the invariant.
4. If Python blocks that transition with a guard omitted from `TunnelLifecycle.tla`, tighten the model guard, cite the exact Python line, and re-run both the baseline check and `--mutate`.

## Scope and limitations

Verified within these bounds:
- Models an abstract single-session state machine with two Quick Tunnel URL generations: `quick1` and `quick2`.
- Applies weak fairness on `RecoverServer` and `RecoverTunnel`.
- Models boolean gating for validation, environment-only token passing, restart guards, config refresh, and fail-closed authentication.

Not covered:
- Does not model live Cloudflare Zero Trust edge routing, DNS propagation, or HTTP `1010` and `1033` responses.
- Does not model concurrent server and tunnel crashes happening within one tick.
- Does not model `subprocess.Popen` timing or `google.colab.userdata` access toggles.
