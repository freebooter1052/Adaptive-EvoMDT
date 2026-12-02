# Phase acceptance reports

Each entry records what was built, what was verified and how, and what is still open. "Verified" means an automated test passes. It does not mean the method is clinically validated.

## Phase 0: measurement

**Built**
* `evomdt/llm.py`: explicit attempt loop replacing the tenacity decorator (same three attempts, same 1-8 s backoff bounds). Every attempt becomes an `AttemptRecord` with status (`ok`, `truncated`, `parse_error`, `rate_limited`, `timeout`, `error`), prompt/completion tokens, queue wait, service time, `finish_reason` and `max_tokens`. Truncation (`finish_reason == "length"`) is a charged failure. `LLMCallError` carries all attempts when every one fails. Optional `ResponseCache` (off by default).
* `LLMConfig`: `max_tokens` (default None, so the baseline stays uncapped), `timeout`, `max_attempts`, `sdk_max_retries`, `tier`, `local`.
* `AgentExecutionTrace.attempts` and `wall_seconds`, populated by the baseline pipeline too.
* `evomdt/orchestration/audit.py`: hash-chained JSONL `AuditLog` and `plan_hash` (blueprint A12 listing, plus a timestamp in the hashed body and incremental file writes).
* `RequestPacer` moved to `evomdt/orchestration/resources.py`; `run_paper_eval.py` imports it.
* `scripts/build_kb.py`: safety sections exempt from `MIN_WORDS`, `--out`, `--legacy-min-words`, `--reuse-embeddings`, manifest records an atom hash.
* New config sections with defaults that keep `mode = "fixed"`.
* `evaluation.py`: `guardrail_consistency_rate` added next to `safety_violation_rate` (kept for archived runs; documented as not a safety result). `monitoring_gap` only when Monitoring ran.

**Verified**
* I9 at provider level: rate-limited, truncated, unparseable and successful attempts are all recorded with their tokens, and the callback sees each one (`test_every_attempt_is_recorded_with_tokens_including_failures`). Exhausted attempts raise with all attempts attached.
* Audit tampering (edit, deletion) breaks `verify`; a reloaded file verifies.
* KB reproduction: `build_kb.py --legacy-min-words --reuse-embeddings data/kb` regenerates `data/kb` with identical IDs, order and embeddings (4,860 atoms).
* KB fix: `data/kb_v2` has 4,895 atoms (35 new: 29 contraindication, 4 interaction, 2 boxed warning). Contraindication atoms now exist for **41 of 41** labels (was 12). All earlier IDs and vectors are unchanged.
* Old run artifacts load (`test_old_run_artifacts_still_load`). The 25 original tests pass unchanged.

**Open**
* "Costs reconcile with provider totals" needs a live run against NIM; not run (no API spend without the project lead's go-ahead). The provider-side counter test is done with a scripted client.
* `sdk_max_retries` stays at the SDK default (2) for the baseline, so SDK-internal retries remain invisible there. The adaptive config sets it to 0.

## Phase 1: safety path

**Built**
* `data/rules/lexicon.json` (`scripts/build_safety_lexicon.py`): 48 drugs from label name fields, 17 regimens, 16 procedures, 7 requirement concepts, 30 dossier conditions. Hand-curated parts marked pending clinician review.
* `data/rules/safety_rules.json` (`scripts/build_safety_rules.py`): 44 rules (31 block, 7 verify, 6 boxed-warning requirements) plus 1 blueprint design rule. Each label rule stores an exact quote, and the builder resolves its `evidence_id` by finding the quote in `data/kb_v2`; a missing quote fails the build. No NCCN text.
* `data/rules/red_flags.json`: the blueprint's prototype list mapped to lexicon conditions.
* `evomdt/orchestration/lexicon.py`, `profiling.py` (A1, built early because barrier 1 needs it), `schemas.py`, `safety.py`, `release.py`, `prompting.py`, `fixed_adapter.py`.
* Nine intents; only `give` and `conditional` are blockable. Intent validator with exclusion cues. Rule engine; barrier 1 constraints; verdicts bound to plan hash; agent blocks carried forward within a run; structured guardrail; release check; `finalize` as the only constructor of RELEASED.
* `orchestration.guardrail = "structured"` works in the fixed pipeline too (ablation). `apply_safety_guardrail` gained an optional `vetoes` argument; `None` is the old behaviour.
* Baseline Coordinator prompt excludes the new optional fields (`legacy_output_dump`), so the frozen B3-L prompt text is unchanged.
* Regression fixture `tests/data/guardrail_removals.json` (`scripts/extract_guardrail_removals.py`): 108 removals from 71 of 252 archived runs, with each run's plan and Safety output.

**Verified**
* I4: all **105** protective items survive the structured guardrail on replay (`test_structured_guardrail_keeps_all_105_protective_items`), and a 300-case randomized test with adversarial blocks never removes a protective action. 104 of 105 are classified with a protective intent; the exception, "Perform preoperative portal vein embolization (PVE) if FLR <30%", is read as a conditional procedure and survives because nothing blocks it.
* The legacy guardrail still removes all 108 (the frozen arm reproduces).
* I1/I3: property test over random plans and edits; any change to a reviewed plan prevents RELEASED. Reintroduced blocked concepts (rule-based and carried agent blocks) stop release.
* I6: fallback output is HUMAN_REVIEW even with a valid verdict.
* Every rule quote is verbatim in its cited atom.

**Open**
* Class labels for the 108 were made from the action text by Claude (prohibition 44, protective 61, active 3; the blueprint reported 45/60/3, with the same 105 total). **An oncologist must confirm them**, and the rules, before any claim.
* Of the 3 active-therapy items, 2 are still removed on replay because Safety's alert names the therapy itself. No assertion is made about them.
* The mutation suite is built in Phase 7, once the engine can run cases end to end.

## Phase 2: scheduler

**Built:** `dag.py` (Task, upward ranks, soft dependencies, add-only patches, acyclic check, external remedy tasks), `scheduler.py` (BudgetLedger with per-attempt charging and envelope accounting, reservation resize at dispatch, `next_tasks`, async `Scheduler` with concurrency, deadline, cancellation charging), `gateway.py`, `mock_backend.py`.

**Verified:** I2 and I10 on 5,000 seeded traces and 200 hypothesis examples, no API calls. Two optional tasks in one tick cannot breach the reserve; a refused optional input does not block its soft dependent; deadline expiry defers and charges cancelled calls at their cap.

**Found and fixed by the tests:** (1) tokens already charged by a running task were counted twice, once as spent and again in its reservation; (2) an optional task whose retry was unaffordable kept its hold until the scheduler processed its exception. Both are in deviation D14.

**Open:** a "retry reserve" (funding one retry per mandatory task at intake) is not implemented; without it, a failed mandatory attempt can defer a case (the budget-shock chaos condition shows how often).

## Phase 3: adaptivity

**Built:** `scoring.py`, `selection.py`, `handoff.py` (compact handoff, PAC), `router.py`, `engine.py`; compact handoff in the fixed pipeline (arm B3-L+); Section 5.4 fixes in `consensus.py` and `evaluation.py`.

**Verified:** I5; all 64 need-flag combinations keep mandatory roles and meet every flagged need with nothing extra; compact payload is 33.4% of full on 247 archived runs (replay, `scripts/measure_handoff.py`).

**Open:** "replay reproduces the token estimates to within a stated tolerance" needs the live Adaptive-L run.

## Phase 4: evidence

**Built:** `evidence.py` (needs, sufficiency loop with MMR, need-gap and plan-gap rounds, ledger with rendered characters and consumers, LLM and lexical support checks), raw cosine in `retrieval.py`, source disabling for E4.

**Verified:** I8 with fabricated IDs; deleting a source class lowers coverage and sends the case to remediation and HUMAN_REVIEW with no citations; a sufficient first round does not retrieve again.

**Open:** hand check of 50 support judgements; τ from ~50 hand-labelled pairs.

## Phase 5: gate

**Built:** `gate.py`, `calibration.py`, `remediation.py`, evolution guard; `scripts/fit_calibration.py` with a test-split guard.

**Verified:** I7, I12; ladder termination; replace-blocked-action remedy produces a reviewed plan without the blocked drug; re-consultation without new evidence is recorded as unexplained and not counted. Calibration on the calibration split only (results in the status document).

**Found and fixed:** a risk re-evaluation consumed a remediation round, so no remedy ever ran when risk rose.

## Phase 6: Tier 1

**Built:** Tier 1 config entry (off), router with resource floors and escalation, privacy payload and gateway guard, `scripts/tier1_pilot.py`.

**Verified:** I11 with canaries and a positive control; cascade routing on the mock keeps Safety and Coordinator on Tier 2 and logs no egress for local calls.

**Not done:** the pilot. Ollama is not installed here, and the pass marks must be agreed with the guide first.

## Phase 7: freeze and evaluation infrastructure

**Built:** `make_splits.py` (dev 40, calibration 148, test 200; test SHA-256 3a1ff803aee1...), `run_adaptive_eval.py` (six arms, nine ablations, mutants, held-out rules, rules-off, mock mode, test-split guard), `build_mutations.py`, `budget_shock.py`, `analyse_adaptive.py`, `freeze.py`.

**Verified:** every arm runs end to end in mock mode; analysis regenerates tables from stored outputs and audit logs with no API calls; the runner refuses the test split without a verified freeze.

**Not done (needs your decision and API quota):** the freeze itself, pre-registration, live runs, judging, the held-out evaluation.
