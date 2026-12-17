---- MODULE ContextGuardStateMachine ----
(*
  Formal specification of Context Guard's Dual-Layer Context Health
  Guardrail & Adaptive State-Ledger State Machine.

  Models:
    - Layer 1: DeterministicEvaluator penalty aggregation & status transitions
    - Layer 2: ContextCompressor turn preservation & RED intervention injection
*)

EXTENDS Integers, Sequences

CONSTANTS
    MaxPenalty,          \* 100
    YellowThreshold,     \* 25
    RedThreshold,        \* 60
    PreserveRecentTurns  \* >= 0

VARIABLES
    turnCount,           \* Nat: number of non-system conversation turns
    rawPenalty,          \* Int: sum of detected failure mode penalties (>= 0)
    penaltyScore,        \* 0..100: saturated penalty score
    status,              \* {"GREEN", "YELLOW", "RED"}
    compressed,          \* BOOLEAN: whether Layer 2 compression ran
    interventionInjected,\* BOOLEAN: whether RED intervention directive was injected
    preservedTurns       \* Nat: number of recent raw turns retained verbatim

vars == <<turnCount, rawPenalty, penaltyScore, status, compressed, interventionInjected, preservedTurns>>

ClampPenalty(p) ==
    IF p < 0 THEN 0
    ELSE IF p > MaxPenalty THEN MaxPenalty
    ELSE p

ClassifyStatus(score) ==
    IF score < YellowThreshold THEN "GREEN"
    ELSE IF score <= RedThreshold THEN "YELLOW"
    ELSE "RED"

ExpectedPreserved(n) ==
    IF PreserveRecentTurns <= 0 THEN 0
    ELSE IF n <= PreserveRecentTurns THEN n
    ELSE PreserveRecentTurns

TypeInvariant ==
    /\ turnCount \in Nat
    /\ rawPenalty \in Nat
    /\ penaltyScore \in 0..MaxPenalty
    /\ status \in {"GREEN", "YELLOW", "RED"}
    /\ compressed \in BOOLEAN
    /\ interventionInjected \in BOOLEAN
    /\ preservedTurns \in Nat

SafetyInvariants ==
    /\ penaltyScore = ClampPenalty(rawPenalty)
    /\ status = ClassifyStatus(penaltyScore)
    /\ (status = "GREEN") => (~compressed /\ ~interventionInjected)
    /\ (status = "YELLOW") => (compressed /\ ~interventionInjected)
    /\ (status = "RED") => (compressed /\ interventionInjected)
    /\ preservedTurns <= turnCount
    /\ compressed => (preservedTurns = ExpectedPreserved(turnCount))

Init ==
    /\ turnCount = 0
    /\ rawPenalty = 0
    /\ penaltyScore = 0
    /\ status = "GREEN"
    /\ compressed = FALSE
    /\ interventionInjected = FALSE
    /\ preservedTurns = 0

EvaluateAndAct(newTurns, addedPenalty) ==
    /\ newTurns \in Nat
    /\ addedPenalty \in Nat
    /\ LET nextTurns == turnCount + newTurns
           nextRaw == rawPenalty + addedPenalty
           nextScore == ClampPenalty(nextRaw)
           nextStatus == ClassifyStatus(nextScore)
       IN
        /\ turnCount' = nextTurns
        /\ rawPenalty' = nextRaw
        /\ penaltyScore' = nextScore
        /\ status' = nextStatus
        /\ compressed' = (nextStatus # "GREEN")
        /\ interventionInjected' = (nextStatus = "RED")
        /\ preservedTurns' = IF nextStatus = "GREEN"
                             THEN nextTurns
                             ELSE ExpectedPreserved(nextTurns)

Next ==
    \E t \in 1..5, p \in {0, 25, 35, 40, 45} : EvaluateAndAct(t, p)

StateConstraint ==
    /\ turnCount <= 12
    /\ rawPenalty <= 160

Spec == Init /\ [][Next]_vars

THEOREM Spec => [](TypeInvariant /\ SafetyInvariants)
====
