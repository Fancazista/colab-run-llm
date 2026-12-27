--------------------------- MODULE TunnelLifecycle ---------------------------
EXTENDS TLC

CONSTANTS
    EnforcePartialCheck,
    TokenEnvOnly,
    KeepNamedUrlOnRestart,
    RefreshConfigOnRestart,
    GuardSecurityRestart,
    FailClosedConfigAuth

VARIABLES
    hasToken,
    hasUrl,
    urlHttps,
    tunnelMode,
    tokenInArgv,
    activeUrl,
    configUrl,
    serverState,
    tunnelState,
    restartedOnSecurityErr,
    configKeyEmpty,
    apiKeyEmpty,
    unauthConfigStatus,
    phase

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
