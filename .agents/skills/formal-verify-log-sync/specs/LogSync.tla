---------------------------- MODULE LogSync ----------------------------
EXTENDS Naturals

CONSTANTS UseStateLock, UseAtomicMirror

VARIABLES
    w1_pc, w2_pc,
    w1_tmp, w2_tmp,
    counter,
    lock_held,
    appending,
    interleaved,
    mirror_state

vars == <<w1_pc, w2_pc, w1_tmp, w2_tmp, counter, lock_held, appending, interleaved, mirror_state>>

Init ==
    /\ w1_pc = "idle"
    /\ w2_pc = "idle"
    /\ w1_tmp = 0
    /\ w2_tmp = 0
    /\ counter = 0
    /\ lock_held = "none"
    /\ appending = 0
    /\ interleaved = FALSE
    /\ mirror_state = "clean"

W1AcquireCounter ==
    /\ w1_pc = "idle"
    /\ IF UseStateLock THEN lock_held = "none" ELSE TRUE
    /\ lock_held' = IF UseStateLock THEN "w1" ELSE lock_held
    /\ w1_tmp' = counter
    /\ w1_pc' = "read"
    /\ UNCHANGED <<w2_pc, w2_tmp, counter, appending, interleaved, mirror_state>>

W1WriteCounter ==
    /\ w1_pc = "read"
    /\ counter' = w1_tmp + 1
    /\ lock_held' = IF UseStateLock THEN "none" ELSE lock_held
    /\ w1_pc' = "ev_start"
    /\ UNCHANGED <<w2_pc, w2_tmp, w1_tmp, appending, interleaved, mirror_state>>

W1AppendStart ==
    /\ w1_pc = "ev_start"
    /\ IF UseStateLock THEN lock_held = "none" ELSE TRUE
    /\ lock_held' = IF UseStateLock THEN "w1" ELSE lock_held
    /\ interleaved' = (interleaved \/ appending > 0)
    /\ appending' = appending + 1
    /\ w1_pc' = "ev_end"
    /\ UNCHANGED <<w2_pc, w2_tmp, w1_tmp, counter, mirror_state>>

W1AppendEnd ==
    /\ w1_pc = "ev_end"
    /\ appending' = appending - 1
    /\ lock_held' = IF UseStateLock THEN "none" ELSE lock_held
    /\ w1_pc' = "done"
    /\ UNCHANGED <<w2_pc, w2_tmp, w1_tmp, counter, interleaved, mirror_state>>

W2AcquireCounter ==
    /\ w2_pc = "idle"
    /\ IF UseStateLock THEN lock_held = "none" ELSE TRUE
    /\ lock_held' = IF UseStateLock THEN "w2" ELSE lock_held
    /\ w2_tmp' = counter
    /\ w2_pc' = "read"
    /\ UNCHANGED <<w1_pc, w1_tmp, counter, appending, interleaved, mirror_state>>

W2WriteCounter ==
    /\ w2_pc = "read"
    /\ counter' = w2_tmp + 1
    /\ lock_held' = IF UseStateLock THEN "none" ELSE lock_held
    /\ w2_pc' = "ev_start"
    /\ UNCHANGED <<w1_pc, w1_tmp, w2_tmp, appending, interleaved, mirror_state>>

W2AppendStart ==
    /\ w2_pc = "ev_start"
    /\ IF UseStateLock THEN lock_held = "none" ELSE TRUE
    /\ lock_held' = IF UseStateLock THEN "w2" ELSE lock_held
    /\ interleaved' = (interleaved \/ appending > 0)
    /\ appending' = appending + 1
    /\ w2_pc' = "ev_end"
    /\ UNCHANGED <<w1_pc, w1_tmp, w2_tmp, counter, mirror_state>>

W2AppendEnd ==
    /\ w2_pc = "ev_end"
    /\ appending' = appending - 1
    /\ lock_held' = IF UseStateLock THEN "none" ELSE lock_held
    /\ w2_pc' = "done"
    /\ UNCHANGED <<w1_pc, w1_tmp, w2_tmp, counter, interleaved, mirror_state>>

SyncWriteStart ==
    /\ mirror_state = "clean"
    /\ mirror_state' = IF UseAtomicMirror THEN "clean" ELSE "partial"
    /\ UNCHANGED <<w1_pc, w2_pc, w1_tmp, w2_tmp, counter, lock_held, appending, interleaved>>

SyncWriteFinish ==
    /\ mirror_state = "partial"
    /\ mirror_state' = "clean"
    /\ UNCHANGED <<w1_pc, w2_pc, w1_tmp, w2_tmp, counter, lock_held, appending, interleaved>>

Next ==
    \/ W1AcquireCounter \/ W1WriteCounter \/ W1AppendStart \/ W1AppendEnd
    \/ W2AcquireCounter \/ W2WriteCounter \/ W2AppendStart \/ W2AppendEnd
    \/ SyncWriteStart \/ SyncWriteFinish

Spec == Init /\ [][Next]_vars

NoLostCounterIncrement ==
    (w1_pc \in {"ev_start", "ev_end", "done"} /\ w2_pc \in {"ev_start", "ev_end", "done"})
        => counter = 2

NoInterleavedEventLine ==
    ~interleaved

NoPartialMirrorFile ==
    mirror_state # "partial"

========================================================================
