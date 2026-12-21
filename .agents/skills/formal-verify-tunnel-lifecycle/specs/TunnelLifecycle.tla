--------------------------- MODULE TunnelLifecycle ---------------------------
(*
 * TLA+ model of Colab tunnel selection, startup auth verification, watchdog
 * recovery, and /v1/colab-config auth + URL convergence.
 *
 * Sync targets:
 *   - src/colab_llm/secrets_mgr.py: _resolve_tunnel_config, _normalize_tunnel_url
 *   - src/colab_llm/tunnel.py: build_named_tunnel_cmd, build_named_tunnel_env,
 *                              start_tunnel, verify_or_restart_tunnel, SessionWatchdog
 *   - src/colab_llm/proxy.py: _send_runtime_config, set_runtime_config
 *   - notebooks/colab_serve.ipynb: Cell 4 (_on_tunnel_restart / verify) & Cell 5 (watchdog)
 *)

EXTENDS TLC

CONSTANTS
    EnforcePartialCheck,     \* _resolve_tunnel_config raises ValueError on partial/http
    TokenEnvOnly,            \* build_named_tunnel_cmd omits TUNNEL_TOKEN from argv
    KeepNamedUrlOnRestart,   \* start_tunnel keeps fixed URL in named mode
    RefreshConfigOnRestart,  \* _on_tunnel_restart calls proxy.set_runtime_config
    GuardSecurityRestart,    \* verify_or_restart_tunnel skips restart on unauth != 401
    FailClosedConfigAuth     \* _send_runtime_config returns 401 when expected_key empty

VARIABLES
    hasToken,
    hasUrl,
    urlHttps,
    tunnelMode,              \* "unset" | "failed" | "quick" | "named"
    tokenInArgv,
    activeUrl,               \* "none" | "fixed" | "quick1" | "quick2"
    configUrl,               \* "none" | "fixed" | "quick1" | "quick2"
    serverState,             \* "up" | "down"
    tunnelState,             \* "up" | "down"
    restartedOnSecurityErr,
    configKeyEmpty,
    apiKeyEmpty,
    unauthConfigStatus,      \* 0 | 200 | 401
    phase                    \* "init" | "ready" | "recover_tunnel" | "recover_server" | "done"

vars == <<
    hasToken, hasUrl, urlHttps, tunnelMode, tokenInArgv,
    activeUrl, configUrl, serverState, tunnelState,
    restartedOnSecurityErr, configKeyEmpty, apiKeyEmpty,
    unauthConfigStatus, phase
>>

Init ==
    /\ hasToken \in BOOLEAN
    /\ hasUrl \in BOOLEAN
    /\ urlHttps \in BOOLEAN
    /\ tunnelMode = "unset"
    /\ tokenInArgv = FALSE
    /\ activeUrl = "none"
    /\ configUrl = "none"
    /\ serverState = "up"
    /\ tunnelState = "up"
    /\ restartedOnSecurityErr = FALSE
    /\ configKeyEmpty \in BOOLEAN
    /\ apiKeyEmpty \in BOOLEAN
    /\ unauthConfigStatus = 0
    /\ phase = "init"

ResolveSecrets ==
    /\ phase = "init"
    /\ IF hasToken /\ hasUrl /\ (~EnforcePartialCheck \/ urlHttps)
       THEN /\ tunnelMode' = "named"
            /\ tokenInArgv' = ~TokenEnvOnly
            /\ activeUrl' = "fixed"
            /\ configUrl' = "fixed"
            /\ phase' = "ready"
       ELSE IF (~hasToken /\ ~hasUrl)
       THEN /\ tunnelMode' = "quick"
            /\ tokenInArgv' = FALSE
            /\ activeUrl' = "quick1"
            /\ configUrl' = "quick1"
            /\ phase' = "ready"
       ELSE IF EnforcePartialCheck
       THEN /\ tunnelMode' = "failed"
            /\ tokenInArgv' = FALSE
            /\ activeUrl' = "none"
            /\ configUrl' = "none"
            /\ phase' = "done"
       ELSE /\ tunnelMode' = "named"
            /\ tokenInArgv' = ~TokenEnvOnly
            /\ activeUrl' = "fixed"
            /\ configUrl' = "fixed"
            /\ phase' = "ready"
    /\ UNCHANGED <<
        hasToken, hasUrl, urlHttps, serverState, tunnelState,
        restartedOnSecurityErr, configKeyEmpty, apiKeyEmpty, unauthConfigStatus
       >>

CheckUnauthConfigRequest ==
    /\ phase = "ready"
    /\ tunnelMode \in {"quick", "named"}
    /\ IF FailClosedConfigAuth
       THEN unauthConfigStatus' = 401
       ELSE IF configKeyEmpty /\ apiKeyEmpty
            THEN unauthConfigStatus' = 200
            ELSE unauthConfigStatus' = 401
    /\ UNCHANGED <<
        hasToken, hasUrl, urlHttps, tunnelMode, tokenInArgv,
        activeUrl, configUrl, serverState, tunnelState,
        restartedOnSecurityErr, configKeyEmpty, apiKeyEmpty, phase
       >>

VerifySecurityFailure ==
    /\ phase = "ready"
    /\ tunnelMode \in {"quick", "named"}
    /\ IF GuardSecurityRestart
       THEN /\ restartedOnSecurityErr' = FALSE
            /\ phase' = "done"
       ELSE /\ restartedOnSecurityErr' = TRUE
            /\ phase' = "recover_tunnel"
    /\ UNCHANGED <<
        hasToken, hasUrl, urlHttps, tunnelMode, tokenInArgv,
        activeUrl, configUrl, serverState, tunnelState,
        configKeyEmpty, apiKeyEmpty, unauthConfigStatus
       >>

ServerCrash ==
    /\ phase = "ready"
    /\ serverState = "up"
    /\ serverState' = "down"
    /\ phase' = "recover_server"
    /\ UNCHANGED <<
        hasToken, hasUrl, urlHttps, tunnelMode, tokenInArgv,
        activeUrl, configUrl, tunnelState,
        restartedOnSecurityErr, configKeyEmpty, apiKeyEmpty, unauthConfigStatus
       >>

RecoverServer ==
    /\ phase = "recover_server"
    /\ serverState = "down"
    /\ serverState' = "up"
    /\ phase' = "ready"
    /\ UNCHANGED <<
        hasToken, hasUrl, urlHttps, tunnelMode, tokenInArgv,
        activeUrl, configUrl, tunnelState,
        restartedOnSecurityErr, configKeyEmpty, apiKeyEmpty, unauthConfigStatus
       >>

TunnelCrash ==
    /\ phase = "ready"
    /\ tunnelState = "up"
    /\ tunnelState' = "down"
    /\ phase' = "recover_tunnel"
    /\ UNCHANGED <<
        hasToken, hasUrl, urlHttps, tunnelMode, tokenInArgv,
        activeUrl, configUrl, serverState,
        restartedOnSecurityErr, configKeyEmpty, apiKeyEmpty, unauthConfigStatus
       >>

RecoverTunnel ==
    /\ phase = "recover_tunnel"
    /\ LET nextUrl ==
               IF tunnelMode = "named"
               THEN IF KeepNamedUrlOnRestart THEN "fixed" ELSE "quick2"
               ELSE "quick2"
       IN /\ tunnelState' = "up"
          /\ activeUrl' = nextUrl
          /\ configUrl' = IF RefreshConfigOnRestart THEN nextUrl ELSE configUrl
          /\ phase' = "ready"
    /\ UNCHANGED <<
        hasToken, hasUrl, urlHttps, tunnelMode, tokenInArgv,
        serverState, restartedOnSecurityErr, configKeyEmpty,
        apiKeyEmpty, unauthConfigStatus
       >>

Finish ==
    /\ phase = "done"
    /\ UNCHANGED vars

Next ==
    \/ ResolveSecrets
    \/ CheckUnauthConfigRequest
    \/ VerifySecurityFailure
    \/ ServerCrash
    \/ RecoverServer
    \/ TunnelCrash
    \/ RecoverTunnel
    \/ Finish

Spec ==
    Init /\ [][Next]_vars
    /\ WF_vars(RecoverServer)
    /\ WF_vars(RecoverTunnel)

NoPartialNamedTunnelConfig ==
    tunnelMode = "named" => (hasToken /\ hasUrl /\ urlHttps)

NoTokenInArgv ==
    ~tokenInArgv

NamedTunnelUrlImmutable ==
    tunnelMode = "named" => activeUrl = "fixed"

QuickTunnelConfigMatchesActiveUrl ==
    (phase = "ready" /\ tunnelMode = "quick") => configUrl = activeUrl

NoSecurityFailureRestart ==
    ~restartedOnSecurityErr

ConfigAuthAlwaysFailClosed ==
    unauthConfigStatus # 200

WatchdogEventuallyRecovers ==
    (phase \in {"recover_server", "recover_tunnel"}) ~> (phase = "ready")

=============================================================================
