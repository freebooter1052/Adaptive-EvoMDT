# Implementation report: findings F1-F19

Each blueprint finding, what was done about it, where, and how it is checked. "Fixed in adaptive path" means the baseline keeps its original behaviour for the frozen B3-L arm.

| # | Finding | Change | Where | Verified by |
|---|---|---|---|---|
| F1 | Safety cannot see the plan | Task DAG makes Safety review depend on Treatment; Safety and Monitoring receive Treatment's action list (`peer_context`) | `dag.build_plan_dag`, `engine._safety_review`, `prompts.build_user_prompt(peer_context=)` | `test_plan_aware_order_puts_safety_after_treatment_and_parallel_with_monitoring`; I1 tests |
| F2 | Guardrail removes protective items | Nine typed intents; only give/conditional blockable, by concept; exclusion cues; legacy `related_actions` handled by a stricter rule | `safety.py`, `lexicon.py`; legacy guardrail kept as `guardrail = "legacy_string"` | All 105 protective items of the 108-item regression set survive; the legacy guardrail still removes all 108; randomized adversarial-block test |
| F3 | Safety metric cannot fail | `guardrail_consistency_rate` added and documented as not a safety result; safety measured by the mutation suite | `evaluation.py`, `scripts/build_mutations.py`, `scripts/analyse_adaptive.py` | Mutation scoring uses an independent deterministic concept matcher, not the runtime rules |
| F4 | Short contraindication sections dropped | Safety sections exempt from `MIN_WORDS`; new KB `data/kb_v2` with embedding reuse | `scripts/build_kb.py` | Contraindication atoms 41 of 41 labels (was 12); old KB reproduced byte for byte with `--legacy-min-words` |
| F5 | Self-reported confidence does not predict quality | Gate uses a calibrated model on specialist signals; Coordinator confidence excluded | `gate.py`, `calibration.py`, `scripts/fit_calibration.py` | Calibration split: Coordinator confidence AUROC 0.528 (n=115), reproducing the blueprint's 0.52. See status document for the agreement-definition result |
| F6 | Consensus does nothing on plans | Action-level agreement by concept with polarity conflicts; quorum scales with roles that ran | `gate.action_agreement`, `consensus.quorum_min_votes` | `test_i7_*`, reconsult test; original consensus tests pass |
| F7 | Coordinator takes most tokens | Compact handoff (adaptive path and arm B3-L+) | `handoff.py`, `fixed_adapter.compact_coordinator_prompt` | Replay on 247 archived runs: compact payload median 33.4% of full (`scripts/measure_handoff.py`); quality effect untested |
| F8 | Dossiers lack PS/organ function/stage | Profiler reads free text; missing critical fields recorded as unknown; unknown organ function becomes a verify-first requirement | `profiling.py`, design rule in `safety_rules.json` | `test_missing_critical_information_is_unknown_never_normal`, `test_unknown_organ_function_becomes_verify_first` |
| F9 | "Simple" cases scored lowest | Light pathway keeps Monitoring (downgraded, not dropped); pathway reported per stratum | `selection.py`, `analyse_adaptive.py` | All 64 need-flag combinations; needs the live run for the stratum analysis |
| F10 | Failed attempts not recorded | Explicit attempt loop; `AttemptRecord` per attempt; `LLMCallError` carries attempts; gateway audits and charges each | `llm.py`, `gateway.py` | `test_every_attempt_is_recorded_with_tokens_including_failures`; I9 end to end |
| F11 | No `max_tokens` | `LLMConfig.max_tokens` and per-call caps from `[budget.max_tokens]`; truncation is a charged failure | `llm.py`, `config.py` | Phase 0 tests |
| F12 | No per-call timing | Queue wait and service time per attempt; wall time per trace | `llm.py`, `models.AgentExecutionTrace` | Phase 0 tests; analysis reports them separately |
| F13 | `asyncio.gather` without isolation | Scheduler isolates tasks; optional failures abandon, mandatory failures go to the engine (fallback or DEFERRED) | `scheduler.py`, `engine.py` | `test_mandatory_failure_is_reported_not_hidden`, `test_i2_mandatory_safety_failure_defers_never_skips` |
| F14 | Fallback reports max confidence | `fallback_used` flag; fallback output is always HUMAN_REVIEW in adaptive mode | `consensus.py`, `release.finalize` | `test_i6_*`, `test_fallback_output_is_never_released` |
| F15 | Min-max hybrid score | `EvidenceSnippet.dense_cosine`; coverage uses raw cosine and τ | `retrieval.py`, `evidence.py` | `test_coverage_uses_raw_cosine_and_tau` |
| F16 | Evidence truncated when shown | Ledger records characters rendered per consumer | `evidence.EvidenceLedger.render` | `test_ledger_records_rendered_characters_and_consumers` |
| F17 | Any citation counts | Support check (LLM or lexical); coverage counts only supported/partial; a give action without support fails | `evidence.py`, `engine._support_check` | `test_a_citation_alone_is_not_support`, `test_i7_high_confidence_cannot_offset_missing_evidence` |
| F18 | Weights only rise | `frozen`, `update_rule = "bidirectional"` with decay, `protected_roles` (Safety always in adaptive mode) | `evolution.py`, `config.py` | `test_i12_*` |
| F19 | Substring routing tests | Tokenized PS/ECOG/Karnofsky parsing and lexicon conditions in the profiler (legacy modifiers left for the baseline) | `profiling.py` | `test_performance_status_parsed_with_word_boundaries_not_substrings` |

Also fixed, found during implementation:

* Monitoring-gap feedback no longer fires when Monitoring did not run (Section 5.4).
* `score_plan_items` normalizes over roles that ran (Section 5.4).
* The audit log was not thread-safe: retrieval appends from worker threads. Found by the I10 property test; fixed with a lock and a dedicated test.
* `LLMConfig` printed the API key in its repr (visible in test failure output); the key is now excluded from repr.
