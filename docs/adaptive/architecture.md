# Adaptive EvoMDT: architecture and modules

## Execution of one plan case

```mermaid
sequenceDiagram
  participant E as engine.run_case
  participant L as BudgetLedger (SRB)
  participant S as Scheduler
  participant G as LLMGateway
  participant A as AuditLog
  E->>A: run_start (commit, config/KB/rules hashes, budget)
  E->>E: profile, score (C/R/U), select team, build DAG
  E->>L: admit_case(mandatory caps)
  alt reserve > budget
    E->>A: defer  →  DEFERRED (no tokens spent)
  else admitted
    E->>S: run(DAG)
    S->>G: retrieve → constraints → [Diagnostic] → Treatment
    S->>G: Safety review (sees Treatment's plan) ∥ Monitoring ∥ support check
    G->>L: resize at dispatch, charge every attempt
    G->>A: llm_attempt (tokens, timing, status), egress
    S->>E: gate (four conditions) → remedies through SRB
    S->>G: Coordinator (compact handoff)
    S->>G: barrier-3 Safety review of the final plan hash
    E->>E: release.finalize  →  RELEASED / HUMAN_REVIEW / DEFERRED
    E->>A: release (status, hashes, tokens)
  end
```

Task DAG for a Standard case (blueprint Figure 4). Solid arrows are hard dependencies, dotted are soft; optional tasks are marked.

```mermaid
flowchart LR
  profile --> retrieve --> constraints --> treatment
  profile --> constraints
  retrieve --> diagnostic["diagnostic (optional)"]
  diagnostic -.-> treatment
  treatment --> safety_review
  treatment --> monitoring["monitoring (optional)"]
  monitoring -.-> safety_review
  treatment --> support_check["support_check (optional)"]
  safety_review --> gate
  monitoring -.-> gate
  support_check -.-> gate
  gate --> coordinator --> safety_release --> release
```

Mandatory LLM tasks (reserved at intake): `treatment`, `safety_review`, `coordinator`, `safety_release`. Remedy tasks are added to the DAG when the gate fails (add-only, recorded in `dag.patches`), are funded through the same ledger, and are executed inline by the gate (`Task.external`). `safety_release` always runs the rules on the final plan; its LLM call is skipped when `coordinator_diff` finds no clinical change (`release_review = "if_changed"`, D31).

## Modules (`evomdt/orchestration/`)

| Module | Algorithm | Main entry points | Notes |
|---|---|---|---|
| `engine.py` | blocks 1-6 | `AdaptiveEvoMDT.run_case` | Plan tasks only. The single path to RELEASED goes through `release.finalize` |
| `profiling.py` | A1 | `build_profile`, `merge_llm_facts`, `dossier_text` | Facts kept only with a verbatim quote; NegEx-style negation; missing = unknown |
| `lexicon.py` | A1/A8 | `Lexicon.match`, `find_conditions` | Drug/regimen/procedure concepts with exclusion cues; dossier conditions |
| `scoring.py` | A2 | `score_case`, `RiskRatchet` | Blueprint formulas; pathway rules; risk only rises |
| `selection.py` | A3 | `select_team`, `need_flags` | Exhaustive minimum-cost subset; reasons for every role |
| `dag.py` | A4 | `Task`, `TaskDAG`, `build_plan_dag`, `upward_ranks` | Soft dependencies; add-only patches; acyclic check |
| `scheduler.py` | A6 | `BudgetLedger`, `next_tasks`, `Scheduler` | SRB with attempt charging, envelope accounting, resize, deadline |
| `gateway.py` | A6/A5/A12 | `LLMGateway.call` | Every attempt audited and charged; egress; privacy guard |
| `resources.py` | A6 | `RequestPacer`, `Deadline`, `ResourceMonitor` | Pacer moved from `run_paper_eval.py` |
| `router.py` | A5 | `TierRouter`, `privacy_payload` | Tier table; Safety/Coordinator never downgraded |
| `evidence.py` | A7 | `EvidenceEngine`, `EvidenceLedger`, `evidence_coverage` | Raw cosine and τ; MMR; need-gap and plan-gap rounds; rendered characters per consumer |
| `safety.py` | A8 | `classify_intent`, `normalize_action`, `RuleSet`, `barrier1_constraints`, `build_verdict`, `apply_structured_guardrail`, `coordinator_diff`, `release_check` | Only give/conditional blockable; verdict bound to plan hash; carried agent blocks |
| `gate.py` | A9 | `evaluate_gate`, `action_agreement`, `calibrated_confidence` | Conjunctive; thresholds by ratcheted risk level |
| `calibration.py` | A9 | `fit_calibrator`, `select_threshold`, `clopper_pearson_upper` | Logistic/beta; Learn-then-Test |
| `remediation.py` | A10 | `next_remedy`, `max_llm_calls` | Ladder from the blueprint listing |
| `handoff.py` | A11 | `compact_handoff`, `pac_scores` | PAC normalized over roles that ran; Safety is a veto, not a vote |
| `audit.py` | A12 | `AuditLog`, `plan_hash` | Thread-safe, hash-chained JSONL |
| `release.py` | Prop. 2 | `finalize` | Only constructor of a RELEASED outcome |
| `schemas.py` | A8 contracts | `StructuredAction`, `SafetyVerdict`, `GateReport`, `RunOutcome` ... | |
| `prompting.py` | | structured schemas, plan-aware Safety, release review, re-consultation | Personas reused from `evomdt/prompts.py` |
| `fixed_adapter.py` | | structured guardrail and compact handoff inside the fixed pipeline | For arms B3-L+ and guardrail ablations |
| `mock_backend.py` | | `MockServer`, `MockScenario`, `mock_provider_factory` | OpenAI-compatible mock behind the real provider |

## Audit events

`run_start`, `profile`, `score`, `team`, `plan_dag`, `admit`/`defer`, `sched_dispatch`/`sched_complete`/`sched_abandon`/`sched_task_failed`/`sched_defer`, `constraints`, `retrieval`, `route`, `egress`, `llm_attempt`, `estimate_violation`, `agent_output` (full specialist output), `safety_verdict`, `guardrail`, `support_check`, `gate`, `risk_escalation`, `remediation`, `budget_refused`, `reconsult_unexplained`, `handoff`, `release_review`, `fallback`, `release`. Each event carries `seq`, `ts`, `prev` and `hash`; `AuditLog.verify_events` detects any edit, reorder or deletion.
