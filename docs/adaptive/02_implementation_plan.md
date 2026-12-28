# Adaptive EvoMDT: implementation plan

Follows the blueprint's build order (Section 5.6). Each phase ends with its tests passing, the 25 original tests still passing, and an entry in `docs/adaptive/03_phase_reports.md`.

The reference listings in the blueprint (A4, A6, A9, A10, A12) are used as the starting logic. Any departure is recorded in `docs/adaptive/04_deviations.md`.

## Ground rules

* `orchestration.mode = "fixed"` (the default) runs `EvoMDTSystem` exactly as before. `"adaptive"` runs `AdaptiveEvoMDT`.
* Every algorithm module is pure where possible and is tested against `MockLLM` with no network.
* Thresholds, weights, red flags and rules are starting values. None is validated clinically.
* Nothing in this plan opens the held-out test split. Phase 7 prepares the run; starting it is the project lead's decision.

## Phases

| Phase | Deliverables | Acceptance (automated unless marked) |
|---|---|---|
| **0 Measure** | `llm.py` attempt loop with `AttemptRecord`, `max_tokens`, per-attempt queue wait and service time, `finish_reason`, truncation charged as failure, `LLMCallError` carrying attempts; disk response cache; `orchestration/audit.py` (hash-chained JSONL, `plan_hash`); `RequestPacer` moved to `orchestration/resources.py`; `build_kb.py` exempts safety sections and writes `data/kb_v2/` with embedding reuse; new config sections with defaults | I9 at provider level: every attempt, including failures and truncations, is recorded with tokens. Audit tamper test. Contraindication atoms present for every label that has the section (measured on the rebuilt KB). Baseline tests unchanged and passing |
| **1 Safety path** | `orchestration/schemas.py` (A8 contracts, intents extended to the brief's nine); `orchestration/safety.py` (intent validator, concept lexicon, sourced rules, barrier 1 constraints, barrier 2 deterministic check + verdict bound to plan hash, barrier 3 release check, structured guardrail); `data/rules/` with sourced label rules marked pending clinician review; plan-aware Safety prompt via `peer_context`; `guardrail` switch; 108-item regression fixture extracted from archived runs | I1, I3, I4, I6. Every protective item in the regression set survives the structured guardrail. Blocked concept reintroduced by the Coordinator stops release. Legacy guardrail still reproduces the old removals |
| **2 Scheduler** | `orchestration/dag.py` (Task, template, upward ranks, soft deps, patch-only-adds); `orchestration/scheduler.py` (BudgetLedger, `next_tasks`, async dispatch with concurrency, deadline, pacer, failed-attempt charging, reservation restore); `orchestration/mock_backend.py` with failure, latency, 429 and overrun injection | I2 and I10 on generated traces (hypothesis, thousands of cases). Concurrent optional holds cannot breach the reserve. Deadline expiry ends DEFERRED. No API calls |
| **3 Adaptivity** | `profiling.py` (structured fields, lexicon, NegEx, quote check, critical missing, red flags, evidence needs); `scoring.py` (C/R/U, pathway, risk ratchet); `selection.py` (minimum safe team, reasons); `handoff.py` (compact payload, PAC); action-level agreement; Section 5.4 fixes; `engine.py` first end-to-end on the mock | I5. All 2^k need-flag combinations keep mandatory roles and meet every flagged need. Compact handoff smaller than full on archived runs (measured) |
| **4 Evidence** | `evidence.py` (needs → queries by source type, depth by risk, MMR, coverage with raw cosine and τ, need-gap and plan-gap rounds, ledger with rendered chars and consumers, support check) | I8 with injected fabricated IDs. Deleting a source class lowers coverage and triggers a remedy. Sufficient first round does not retrieve again. *Manual:* hand check of 50 support judgements |
| **5 Gate** | `gate.py` (four conditions, monotone thresholds validated at load); `calibration.py` (logistic and beta calibration, Clopper-Pearson, fixed-sequence threshold selection); `remediation.py` (ladder, targeted re-consultation with conformity guard, DAG patches); evolution guard | I7, I12. Ladder terminates within the call bound for every failure combination. Calibration fitted on the calibration split only (script refuses test IDs) |
| **6 Tier 1** | Ollama entry in config behind `router.cascade = false`; `router.py` tier table, escalation, privacy filter, egress record; `ResourceMonitor` (psutil, pynvml if present); `scripts/tier1_pilot.py` | I11 with canary strings. *Manual:* pilot run and go/no-go recorded before any test data is used |
| **7 Freeze** | `scripts/make_splits.py`, `freeze.py` (code, config, rules, KB hashes), `build_mutations.py`, `run_adaptive_eval.py` (six arms, resumable, mock mode), `budget_shock.py`, `analyse_adaptive.py`; README and module docs | Tables regenerate from audit logs without API calls (shown on mock runs). *Decision for the project lead:* when to open the test split |

## Implementation decisions taken now

1. **Intents.** The brief's nine intents are used. Only `give` and `conditional` can be blocked. A protective action (`avoid`, `hold`, `verify_first`, `monitor`, `test`, `prophylaxis`, `mitigate`) that conflicts with a rule is never removed: it raises an unresolved flag, which fails the Safety condition and sends the case to remediation or human review.
2. **New KB location.** The corrected KB is written to `data/kb_v2/`; `data/kb/` stays for the frozen B3-L arm. Existing atoms keep their IDs and embeddings; only new atoms are embedded.
3. **Evolution.** The legacy update rule stays the default for the baseline arm. Adaptive mode forces `safety` into `protected_roles` and runs with evolution frozen.
4. **Fallback.** `deterministic_coordinator` stays for the baseline. In adaptive mode its output is always HUMAN_REVIEW.
5. **Dev dependency.** `hypothesis` is added to a dev dependency group for property-based tests.
