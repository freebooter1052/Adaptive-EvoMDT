# Test report: invariants I1-I12

Run: `pytest -q` on 2026-12-29, Python 3.12, Windows 11. **291 passed**, run as four parallel shards (2026-12-27: 252; 2026-11-08: 218). All tests are offline: a scripted OpenAI-compatible mock server stands behind the real provider, so the real attempt loop, gateway, scheduler and engine run.

A passing invariant test shows the code enforces the property on the generated traces. It does not show the method is clinically valid.

| ID | Invariant | Tests | Method | Result |
|---|---|---|---|---|
| I1 | RELEASED implies a Safety verdict on the exact released plan hash. The verdict comes from an LLM release review or, with `release_review = "if_changed"` (D31), is carried over when a deterministic check finds the clinical content unchanged | `test_i1_*`; `test_released_implies_verdict_on_exact_plan_hash` (150 random plans/edits); I10 property; budget shock (480 runs) | End to end; hypothesis | Pass. 0 releases without an exact-hash verdict in every trace |
| I2 | Resource limits never drop a mandatory task: it completes or the run is DEFERRED | `test_srb_reference_traces_5000`; `test_mandatory_tasks_complete_or_case_defers_property` (200 examples); `test_i2_*` (intake deferral, tight budget, deadline, mandatory failure) | 5,000 seeded traces with budgets 0 to 2x caps, random completion order and failed attempts; end to end | Pass. Proposition 1 holds on every failure-free trace; when a failed attempt breaks the reserve the run defers |
| I3 | Any change to a plan invalidates its verdict; a new one is bound to the new hash, by LLM review or by the D31 check for unchanged clinical content | `test_i3_*` (Coordinator rewording, reintroduced blocked combination); `test_agent_block_carries_forward_to_the_release_check`; property test | End to end; unit | Pass |
| I4 | Protective intents are never removed | `test_structured_guardrail_keeps_all_105_protective_items`; `test_protective_items_never_removed_property` (300 random plans, adversarial blocks); `test_i4_*` | Regression on archived runs; randomized | Pass. 105/105 survive; 104/105 classified protective (one conditional procedure) |
| I5 | Red flags take the Full pathway; risk never falls | `test_i5_*` (4 flags, negation); `test_i5_risk_level_and_pathway_never_decrease` (200 examples) | End to end; hypothesis | Pass |
| I6 | Fallback output is never RELEASED | `test_i6_coordinator_failure_falls_back_to_human_review`; `test_fallback_output_is_never_released` | End to end; unit | Pass |
| I7 | Gate is conjunctive; thresholds rise with risk | `test_i7_each_condition_alone_blocks_release`; `test_i7_high_confidence_cannot_offset_missing_evidence`; config validator test | Unit; end to end | Pass |
| I8 | Every released citation resolves to the evidence ledger | `test_i8_fabricated_evidence_ids_never_reach_the_released_plan`; `finalize(ledger_ids=)`; evidence-deletion test | Injected fabricated IDs | Pass |
| I9 | Every LLM attempt, including failures, is in the audit log with tokens | `test_i9_audit_attempts_reconcile_with_the_provider_counter`; Phase 0 provider tests | 429, timeout, parse error, truncation injected; audit count equals server request count; charged tokens equal outcome total | Pass |
| I10 | Exactly one status within bounded rounds | `test_i10_every_run_ends_with_one_status_within_the_call_bound` (40 generated scenarios x budgets x chaos per run) | Hypothesis; call count bounded by `remediation.max_llm_calls` | Pass (after fixing the audit-log thread race the test found) |
| I11 | In privacy mode, no raw dossier text reaches Tier 2 | `test_i11_canary_in_free_text_never_reaches_tier2` (positive control included); `test_i11_gateway_refuses_a_leaking_hosted_payload` | Canary strings in three free-text fields; scan of every outgoing payload | Pass. Privacy mode is data minimization, not de-identification |
| I12 | Evolution cannot change rules, thresholds or Safety's weight | `test_i12_*` | Hash comparison of rules and gate config; weight check; frozen state | Pass |

## Other required tests

| Requirement | Test |
|---|---|
| 108 guardrail removals / 105 protective items | `tests/test_phase1_safety.py` (fixture `tests/data/guardrail_removals.json`) |
| Missing and conflicting information | `test_missing_critical_information_is_unknown_never_normal`, `test_conflicting_information_is_detected` |
| Optional agent execution, task dependencies | `test_refused_optional_input_does_not_block_its_soft_dependent`, `test_i2_tight_budget_drops_optional_monitoring_and_says_so`, DAG tests |
| Concurrent optional reservations | `test_two_optional_tasks_in_one_tick_cannot_breach_the_reserve` |
| Failed API calls and retry accounting | `test_every_attempt_is_recorded_*`, `test_failed_attempt_that_makes_the_retry_unaffordable_defers_the_case`, I9 |
| Fabricated evidence IDs | I8 test |
| Coordinator plan modification | I3 and I4 tests (reword, add blocked, drop protective) |
| Model escalation | `test_cascade_routes_low_risk_monitoring_to_tier1_*`, `test_escalation_moves_a_role_to_tier2_once` |
| Deadline expiry | `test_deadline_expiry_defers_and_charges_cancelled_calls`, `test_i2_deadline_expiry_defers` |
| Every need-flag combination | `test_all_need_combinations_keep_mandatory_roles_and_meet_every_need` (64 combinations) |

## Decisions of 2026-11-08

`tests/test_decisions_2026_11_08.py`: text agreement equals the Appendix A definition and is what the gate logs (with D = 1 − agreement); the repository config records the 80,000 budget and Tier 2 only; the clinician-review flow blocks until complete, keeps "modify" blocking, never overwrites reviewer decisions, and drops rejected rules at load; a dry-run freeze manifest cannot open the test split.

## Fixes before the experiments (2026-12-27)

`tests/test_pre_experiment_fixes.py`: when the release review may and may not be skipped, the compact evidence check, the comparison systems, no leak of hidden sources between mutant cases, the added safety endpoints, and the H2/H3 tests.
