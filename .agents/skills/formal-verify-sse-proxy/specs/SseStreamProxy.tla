--------------------------- MODULE SseStreamProxy ---------------------------
(*
 * TLA+ model of _ProxyHandler._handle_sse_stream / _stream_sse_response and its
 * _fetch_upstream worker thread in src/colab_llm/proxy.py.
 *
 * Sync target: src/colab_llm/proxy.py (lines 47-53, 519-707).
 * Keep bounds small (MaxChunks <= 2) so TLC explores every interleaving
 * in under a second.
 *)

EXTENDS Naturals, Sequences

CONSTANTS
    MaxChunks,           \* Max upstream data chunks per stream (e.g. 2)
    \* Mutation switches for proving invariants can fail (all TRUE = matches code):
    CheckAuth,           \* line 521: _is_valid_bearer check before starting worker
    CatchWorkerExc,      \* line 609: except Exception puts exc on chunk_queue
    CallAbortInFinally,  \* line 676: finally calls _abort_upstream()
    CloseConnInWorker,   \* line 614: worker finally calls conn.close()
    CheckAbortBeforeReq  \* NOT in proxy.py (FALSE = matches current code; TRUE = guarded)

VARIABLES
    authValid,           \* BOOLEAN: result of _is_valid_bearer()
    handlerPc,           \* Handler thread program counter
    workerPc,            \* _fetch_upstream thread program counter
    workerStarted,       \* BOOLEAN: worker thread was started
    abortEvent,          \* BOOLEAN: abort_event.set() called
    connOpen,            \* BOOLEAN: upstream TCP socket currently open
    upstreamTouched,     \* BOOLEAN: conn.request() was called
    requestAfterAbort,   \* BOOLEAN: conn.request() executed while abortEvent = TRUE
    chunksSent,          \* 0..MaxChunks: chunks produced by upstream
    queue,               \* Sequence of "chunk" | "eof" | "err"
    terminalSent,        \* BOOLEAN: worker enqueued "eof" or "err"
    workerCrashed,       \* BOOLEAN: worker exited via uncaught exception (no sentinel)
    clientDisconnected,  \* BOOLEAN: handler saw BrokenPipe/Reset or closed client socket
    upstreamFailed,      \* BOOLEAN: handler dequeued "err"
    metricEmitted,       \* BOOLEAN: _emit_request_metrics() called
    metricStatus,        \* 0 | 200 | 401 | 502
    metricFinish         \* "none" | "stop" | "client_disconnect" | "upstream_error"

vars == <<
    authValid, handlerPc, workerPc, workerStarted, abortEvent,
    connOpen, upstreamTouched, requestAfterAbort, chunksSent, queue,
    terminalSent, workerCrashed, clientDisconnected, upstreamFailed,
    metricEmitted, metricStatus, metricFinish
>>

QueueItems == {"chunk", "eof", "err"}

TypeOK ==
    /\ authValid \in BOOLEAN
    /\ handlerPc \in {
        "auth", "start_worker", "wait_queue",
        "finally_abort", "finally_join", "done"
       }
    /\ workerPc \in {
        "w_idle", "w_request", "w_read", "w_finally_close", "w_done"
       }
    /\ workerStarted \in BOOLEAN
    /\ abortEvent \in BOOLEAN
    /\ connOpen \in BOOLEAN
    /\ upstreamTouched \in BOOLEAN
    /\ requestAfterAbort \in BOOLEAN
    /\ chunksSent \in 0..MaxChunks
    /\ queue \in Seq(QueueItems)
    /\ terminalSent \in BOOLEAN
    /\ workerCrashed \in BOOLEAN
    /\ clientDisconnected \in BOOLEAN
    /\ upstreamFailed \in BOOLEAN
    /\ metricEmitted \in BOOLEAN
    /\ metricStatus \in {0, 200, 401, 502}
    /\ metricFinish \in {"none", "stop", "client_disconnect", "upstream_error"}

Init ==
    /\ authValid \in BOOLEAN
    /\ handlerPc = "auth"
    /\ workerPc = "w_idle"
    /\ workerStarted = FALSE
    /\ abortEvent = FALSE
    /\ connOpen = FALSE
    /\ upstreamTouched = FALSE
    /\ requestAfterAbort = FALSE
    /\ chunksSent = 0
    /\ queue = <<>>
    /\ terminalSent = FALSE
    /\ workerCrashed = FALSE
    /\ clientDisconnected = FALSE
    /\ upstreamFailed = FALSE
    /\ metricEmitted = FALSE
    /\ metricStatus = 0
    /\ metricFinish = "none"

\* ---------------------------------------------------------------------------
\* Handler thread actions (_ProxyHandler._handle_sse_stream / _stream_sse_response, lines 714-849)
\* ---------------------------------------------------------------------------

\* Line 521-524: Bearer auth gate before starting worker thread
HandlerAuth ==
    /\ handlerPc = "auth"
    /\ IF CheckAuth /\ ~authValid
       THEN /\ handlerPc' = "done"
            /\ metricStatus' = 401
       ELSE /\ handlerPc' = "start_worker"
            /\ metricStatus' = metricStatus
    /\ UNCHANGED <<
        authValid, workerPc, workerStarted, abortEvent, connOpen,
        upstreamTouched, requestAfterAbort, chunksSent, queue,
        terminalSent, workerCrashed, clientDisconnected, upstreamFailed,
        metricEmitted, metricFinish
       >>

\* Line 619-628: start _fetch_upstream thread and send SSE 200 headers
HandlerStartWorker ==
    /\ handlerPc = "start_worker"
    /\ handlerPc' = "wait_queue"
    /\ workerStarted' = TRUE
    /\ workerPc' = "w_request"
    /\ UNCHANGED <<
        authValid, abortEvent, connOpen, upstreamTouched, requestAfterAbort,
        chunksSent, queue, terminalSent, workerCrashed, clientDisconnected,
        upstreamFailed, metricEmitted, metricStatus, metricFinish
       >>

\* Line 636: chunk_queue.get() returns a chunk, None (eof), or Exception (err)
HandlerDequeueChunk ==
    /\ handlerPc = "wait_queue"
    /\ Len(queue) > 0
    /\ Head(queue) = "chunk"
    /\ queue' = Tail(queue)
    /\ \/ handlerPc' = "wait_queue"                  \* line 665: forwarded to client
          /\ clientDisconnected' = clientDisconnected
       \/ handlerPc' = "finally_abort"               \* line 667: BrokenPipe/Reset on write
          /\ clientDisconnected' = TRUE
    /\ UNCHANGED <<
        authValid, workerPc, workerStarted, abortEvent, connOpen,
        upstreamTouched, requestAfterAbort, chunksSent, terminalSent,
        workerCrashed, upstreamFailed, metricEmitted, metricStatus, metricFinish
       >>

HandlerDequeueEof ==
    /\ handlerPc = "wait_queue"
    /\ Len(queue) > 0
    /\ Head(queue) = "eof"
    /\ queue' = Tail(queue)
    /\ handlerPc' = "finally_abort"
    /\ UNCHANGED <<
        authValid, workerPc, workerStarted, abortEvent, connOpen,
        upstreamTouched, requestAfterAbort, chunksSent, terminalSent,
        workerCrashed, clientDisconnected, upstreamFailed, metricEmitted,
        metricStatus, metricFinish
       >>

HandlerDequeueErr ==
    /\ handlerPc = "wait_queue"
    /\ Len(queue) > 0
    /\ Head(queue) = "err"
    /\ queue' = Tail(queue)
    /\ upstreamFailed' = TRUE
    /\ \/ handlerPc' = "finally_abort"               \* line 662: wrote SSE error, break
          /\ clientDisconnected' = clientDisconnected
       \/ handlerPc' = "finally_abort"               \* line 667: client broke during error write
          /\ clientDisconnected' = TRUE
    /\ UNCHANGED <<
        authValid, workerPc, workerStarted, abortEvent, connOpen,
        upstreamTouched, requestAfterAbort, chunksSent, terminalSent,
        workerCrashed, metricEmitted, metricStatus, metricFinish
       >>

\* Line 639-646: queue.Empty branch — detect closed client socket or send keepalive
HandlerClientGone ==
    /\ handlerPc = "wait_queue"
    /\ Len(queue) = 0
    /\ clientDisconnected' = TRUE
    /\ handlerPc' = "finally_abort"
    /\ UNCHANGED <<
        authValid, workerPc, workerStarted, abortEvent, connOpen,
        upstreamTouched, requestAfterAbort, chunksSent, queue,
        terminalSent, workerCrashed, upstreamFailed, metricEmitted,
        metricStatus, metricFinish
       >>

\* Line 676: finally -> _abort_upstream()
HandlerFinallyAbort ==
    /\ handlerPc = "finally_abort"
    /\ handlerPc' = "finally_join"
    /\ IF CallAbortInFinally
       THEN /\ abortEvent' = TRUE
            /\ connOpen' = FALSE
       ELSE /\ abortEvent' = abortEvent
            /\ connOpen' = connOpen
    /\ UNCHANGED <<
        authValid, workerPc, workerStarted, upstreamTouched, requestAfterAbort,
        chunksSent, queue, terminalSent, workerCrashed, clientDisconnected,
        upstreamFailed, metricEmitted, metricStatus, metricFinish
       >>

\* Line 677-697: worker.join(timeout=1.0) and _emit_request_metrics()
HandlerFinallyJoinAndEmit ==
    /\ handlerPc = "finally_join"
    /\ handlerPc' = "done"
    /\ metricEmitted' = TRUE
    /\ metricStatus' = IF upstreamFailed THEN 502 ELSE 200
    /\ metricFinish' =
        IF clientDisconnected THEN "client_disconnect"
        ELSE IF upstreamFailed THEN "upstream_error"
        ELSE "stop"
    /\ UNCHANGED <<
        authValid, workerPc, workerStarted, abortEvent, connOpen,
        upstreamTouched, requestAfterAbort, chunksSent, queue,
        terminalSent, workerCrashed, clientDisconnected, upstreamFailed
       >>

\* ---------------------------------------------------------------------------
\* Worker thread actions (_fetch_upstream, lines 597-617)
\* ---------------------------------------------------------------------------

\* Line 599-601: conn.request() + conn.getresponse()
WorkerRequest ==
    /\ workerPc = "w_request"
    /\ IF CheckAbortBeforeReq /\ abortEvent
       THEN /\ workerPc' = "w_finally_close"
            /\ connOpen' = connOpen
            /\ upstreamTouched' = upstreamTouched
            /\ requestAfterAbort' = requestAfterAbort
            /\ queue' = queue
            /\ terminalSent' = terminalSent
            /\ workerCrashed' = workerCrashed
       ELSE \* Normal request succeeds and opens upstream socket, or raises exception
            \/ /\ connOpen' = TRUE
               /\ upstreamTouched' = TRUE
               /\ requestAfterAbort' = (requestAfterAbort \/ abortEvent)
               /\ workerPc' = "w_read"
               /\ queue' = queue
               /\ terminalSent' = terminalSent
               /\ workerCrashed' = workerCrashed
            \/ /\ connOpen' = FALSE
               /\ upstreamTouched' = TRUE
               /\ requestAfterAbort' = (requestAfterAbort \/ abortEvent)
               /\ workerPc' = "w_finally_close"
               /\ IF CatchWorkerExc
                  THEN /\ IF ~abortEvent
                          THEN /\ queue' = Append(queue, "err")
                               /\ terminalSent' = TRUE
                          ELSE /\ queue' = queue
                               /\ terminalSent' = terminalSent
                       /\ workerCrashed' = workerCrashed
                  ELSE /\ queue' = queue
                       /\ terminalSent' = terminalSent
                       /\ workerCrashed' = TRUE
    /\ UNCHANGED <<
        authValid, handlerPc, workerStarted, abortEvent, chunksSent,
        clientDisconnected, upstreamFailed, metricEmitted, metricStatus,
        metricFinish
       >>

\* Line 602-608: loop reading chunks while not abort_event.is_set()
WorkerRead ==
    /\ workerPc = "w_read"
    /\ IF abortEvent
       THEN /\ workerPc' = "w_finally_close"
            /\ chunksSent' = chunksSent
            /\ queue' = queue
            /\ terminalSent' = terminalSent
            /\ workerCrashed' = workerCrashed
       ELSE \/ /\ chunksSent < MaxChunks
               /\ chunksSent' = chunksSent + 1
               /\ queue' = Append(queue, "chunk")
               /\ workerPc' = "w_read"
               /\ terminalSent' = terminalSent
               /\ workerCrashed' = workerCrashed
            \/ /\ queue' = Append(queue, "eof")      \* line 608: chunk_queue.put(None)
               /\ terminalSent' = TRUE
               /\ workerPc' = "w_finally_close"
               /\ chunksSent' = chunksSent
               /\ workerCrashed' = workerCrashed
            \/ /\ IF CatchWorkerExc                  \* line 609: except Exception
                  THEN /\ queue' = Append(queue, "err")
                       /\ terminalSent' = TRUE
                       /\ workerCrashed' = workerCrashed
                  ELSE /\ queue' = queue
                       /\ terminalSent' = terminalSent
                       /\ workerCrashed' = TRUE
               /\ workerPc' = "w_finally_close"
               /\ chunksSent' = chunksSent
    /\ UNCHANGED <<
        authValid, handlerPc, workerStarted, abortEvent, connOpen,
        upstreamTouched, requestAfterAbort, clientDisconnected,
        upstreamFailed, metricEmitted, metricStatus, metricFinish
       >>

\* Line 612-614: finally -> conn.close()
WorkerFinallyClose ==
    /\ workerPc = "w_finally_close"
    /\ workerPc' = "w_done"
    /\ IF CloseConnInWorker
       THEN connOpen' = FALSE
       ELSE connOpen' = connOpen
    /\ UNCHANGED <<
        authValid, handlerPc, workerStarted, abortEvent, upstreamTouched,
        requestAfterAbort, chunksSent, queue, terminalSent, workerCrashed,
        clientDisconnected, upstreamFailed, metricEmitted, metricStatus,
        metricFinish
       >>

Next ==
    \/ HandlerAuth
    \/ HandlerStartWorker
    \/ HandlerDequeueChunk
    \/ HandlerDequeueEof
    \/ HandlerDequeueErr
    \/ HandlerClientGone
    \/ HandlerFinallyAbort
    \/ HandlerFinallyJoinAndEmit
    \/ WorkerRequest
    \/ WorkerRead
    \/ WorkerFinallyClose

Fairness ==
    /\ WF_vars(HandlerAuth)
    /\ WF_vars(HandlerStartWorker)
    /\ WF_vars(HandlerDequeueChunk)
    /\ WF_vars(HandlerDequeueEof)
    /\ WF_vars(HandlerDequeueErr)
    /\ WF_vars(HandlerFinallyAbort)
    /\ WF_vars(HandlerFinallyJoinAndEmit)
    /\ WF_vars(WorkerRequest)
    /\ WF_vars(WorkerRead)
    /\ WF_vars(WorkerFinallyClose)

Spec == Init /\ [][Next]_vars /\ Fairness

\* ---------------------------------------------------------------------------
\* Safety Invariants
\* ---------------------------------------------------------------------------

\* Unauthenticated SSE requests never start the worker or touch upstream.
AuthBeforeUpstream ==
    ~authValid => (~workerStarted /\ ~upstreamTouched)

\* Worker never exits without either sending a terminal sentinel (eof/err)
\* or observing abort_event.
WorkerTerminalOrAborted ==
    workerPc = "w_done" => (terminalSent \/ abortEvent)

\* Whenever an authenticated handler finishes, abort_event has been set.
AbortEventSetOnHandlerDone ==
    (handlerPc = "done" /\ workerStarted) => abortEvent

\* Upstream error without client disconnect must report 502 / "upstream_error".
NoFalseSuccessOnUpstreamError ==
    (handlerPc = "done" /\ upstreamFailed /\ ~clientDisconnected)
        => (metricStatus = 502 /\ metricFinish = "upstream_error")

\* Client disconnect takes precedence over upstream error in finish_reason.
ClientDisconnectPrecedence ==
    (handlerPc = "done" /\ clientDisconnected)
        => (metricFinish = "client_disconnect")

\* After both threads finish, no upstream socket remains open.
NoLeakedConn ==
    (handlerPc = "done" /\ workerPc \in {"w_idle", "w_done"}) => ~connOpen

\* Candidate invariant: conn.request() should not run after _abort_upstream().
\* On current proxy.py (CheckAbortBeforeReq = FALSE), this finds a real race!
NoRequestAfterAbort ==
    ~requestAfterAbort

\* ---------------------------------------------------------------------------
\* Liveness Properties
\* ---------------------------------------------------------------------------

\* Handler always reaches "done" without waiting forever on chunk_queue.
\* (Note: without HandlerClientGone fairness, an uncaught worker exception
\* leaves queue empty forever and violates NoHang.)
NoHang ==
    <>(handlerPc = "done")

\* Once started, the worker always finishes and closes its connection.
WorkerAlwaysFinishes ==
    workerStarted => <>(workerPc = "w_done")

=============================================================================
