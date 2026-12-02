# Adaptive EvoMDT: repository audit

Audited 2026-11-07/08 on branch `Adaptive-EvoMDT` (HEAD `7e58802`, which merges `baseline-evoMDT` at `3f342bc`, the commit the blueprint analysed). No code was changed before this audit was written.

Line numbers below are from the current files. Where they differ from the blueprint's, the blueprint's number is given in brackets.

## 1. Existing architecture

```
main.py ──► EvoMDTSystem (evomdt/pipeline.py)
              │
              ├─ retrieve_for_role ─► KnowledgeBase.search      (retrieval.py; data/kb/, 4,860 atoms, bge-m3 + BM25)
              ├─ 4 specialists, asyncio.gather, no dependencies (pipeline.py:174-180)
              │     each: build_system_prompt + build_user_prompt(dossier, own evidence) (prompts.py:361-393)
              │           OpenAIChatProvider.generate_structured  (llm.py:68-99, tenacity 3 tries, no max_tokens)
              │           normalize_agent_output_payload           (normalization.py)
              │           _bind_citations (drops IDs not retrieved) (pipeline.py:37-58)
              ├─ Coordinator: full specialist JSON + all evidence (600 chars each) (pipeline.py:123-161, prompts.py:413)
              ├─ apply_safety_guardrail: string vetoes            (consensus.py:182-313)
              │     on exception ─► deterministic_coordinator      (consensus.py:316-369)
              ├─ evaluate_case                                    (evaluation.py)
              └─ save_case_run                                    (artifacts.py)
EvoMDTSystem.evolve ─► apply_feedback                             (evolution.py:91-135)
scripts/run_paper_eval.py   resumable runs, adaptive RequestPacer, case-level retries
scripts/score_paper_eval.py LLM judges, tables and figures from the run JSON
scripts/build_kb.py         KB builder (licence-filtered: no NCCN, no RECIST 1.1)
```

Configuration is one TOML file (`config.toml`) loaded into `AppConfig` (`config.py:118-143`). Every section model uses `extra="forbid"`, and `AppConfig.load` lists sections by hand, so a new section needs a Pydantic class and a line in `load`.

## 2. Working features worth keeping

| Feature | Where | Notes |
|---|---|---|
| OpenAI-compatible provider with JSON mode | `llm.py:58-99` | Reusable for Ollama by changing `base_url` |
| Tolerant JSON extraction | `llm.py:36-55` | |
| Output normalization that coerces messy agent JSON | `normalization.py` | Reuse for the new structured fields |
| Hybrid retrieval with provenance triplet and content-hash IDs | `retrieval.py`, `build_kb.py:90-106` | IDs must never be rewritten |
| Citation binding that drops unretrieved IDs | `pipeline.py:37-58` | Correct; the blueprint says keep it |
| Weighted consensus for MCQ | `consensus.py:79-107` | Works for enum answers |
| Conflict severity score | `consensus.py:55-64` | |
| Licence-aware KB build | `build_kb.py:1-11` | NCCN and RECIST 1.1 excluded, correctly |
| Resumable evaluation runner and adaptive pacer | `scripts/run_paper_eval.py:57-85, 167-229` | Pacer moves into the library (A6) |
| 25 offline tests with fake providers | `tests/` | All pass (measured: 25 passed, 2.0 s) |

## 3. Findings F1-F19 mapped to the current code

| # | Finding | Current location [blueprint] | Confirmed? | Fix (phase) |
|---|---|---|---|---|
| F1 | Safety cannot see the plan | `pipeline.py:174-180`; `prompts.py:379-393` gives each specialist only dossier + own evidence | Yes, by reading | Task DAG Treatment→Safety review, `peer_context` in prompts (P1, P2) |
| F2 | Guardrail removes protective items | `consensus.py:131-149` builds vetoes from `related_actions` of major/absolute alerts and every `avoid` action; `:198-218` drops plan items whose normalized text matches | Yes, by reading | Structured actions with intents; only `give`/`conditional` blockable; concept matching (P1) |
| F3 | Safety-violation metric cannot fail | `evaluation.py:99-116` recomputes the guardrail's veto set | Yes | Keep key for old artifacts, add `guardrail_consistency_rate` and document that it is not a safety result; mutation testing replaces it (P0, P1) |
| F4 | Short contraindication sections dropped from KB | `build_kb.py:87` (`MIN_WORDS = 40`, line 51) | Yes, measured: contraindication atoms exist for 12 of 41 labels | Exempt safety sections; rebuild to a new KB dir, reusing embeddings (P0) |
| F5 | Self-reported confidence does not predict quality | `CoordinatorOutput.final_confidence` used as-is | Blueprint measurement (n=118); not re-measured here | Calibrated three-signal gate (P5) |
| F6 | Weighted consensus does nothing on plans | `consensus.py:89-106` votes on exact `answer_candidate` | Yes, by reading | Action-level agreement by concept (P3/P5) |
| F7 | Coordinator takes 46.6% of tokens | `prompts.py:420-438` dumps full specialist JSON | Blueprint measurement | Compact handoff (P3) |
| F8 | Dossier rarely has PS/organ function/stage | data property | Blueprint measurement | Profiler reads free text, missing = UNKNOWN (P3) |
| F9 | "Simple" cases scored lowest | data property | Blueprint measurement | Light pathway treated as a hypothesis; Monitoring kept (P3) |
| F10 | Failed-attempt tokens not recorded | `llm.py:68` (tenacity decorator discards failed attempts); `run_paper_eval.py:192-208` | Yes | Explicit attempt loop, `AttemptRecord` per try, `LLMCallError` carries attempts (P0) |
| F11 | No `max_tokens` | `llm.py:79-84` | Yes | `max_tokens` on `LLMConfig` and per call; truncation = charged failure (P0) |
| F12 | No per-call timing | `models.py:181-188`; `pipeline.py:171` | Yes | Queue wait and service time per attempt (P0) |
| F13 | `asyncio.gather` without isolation | `pipeline.py:175` | Yes | Scheduler isolates tasks; baseline unchanged (fails closed) (P2) |
| F14 | Fallback confidence = max of specialists | `consensus.py:366` | Yes | `fallback_used` flag; adaptive fallback can only be HUMAN_REVIEW (P1) |
| F15 | Hybrid score min-max normalized per query | `retrieval.py:127-131, 169-171` | Yes | Return raw `dense_cosine` beside the hybrid score (P0/P4) |
| F16 | Evidence cut to 600/900 chars | `pipeline.py:133`; `retrieval.py:235-243` | Yes | Ledger records `rendered_chars` (P4) |
| F17 | Traceability counts any citation | `evaluation.py:133-140` | Yes | Support check + supported-item metric (P4) |
| F18 | Evolution weights only rise | `evolution.py:108-114` | Yes | Bidirectional rule with decay, frozen flag, protected Safety weight (P5/P7) |
| F19 | Substring routing tests | `consensus.py:35-42` (`"2" in performance_status`, `"met" in question`) | Yes | Profiler with tokenized patterns; legacy modifiers left for the baseline (P3) |

## 4. Other defects found in this audit

* `.gitignore` ignores `data/*`, so the planned `data/rules/` would not be versioned. Needs an exception.
* `pyproject.toml` lists `pytest` as a runtime dependency and has no dev group; `hypothesis` is not installed.
* The baseline's `run_case` has no per-run identifier besides a timestamp, and nothing records git commit, config hash or KB manifest hash next to results.
* `score_paper_eval.py:588-591` assumes a five-trace run shape (Section 5.4 of the blueprint).
* `evaluation.py:249-252` emits `monitoring_gap` whenever Monitoring has no actions, which would fire on every case where Monitoring is skipped on purpose.
* `consensus.py:118` divides by the weight of all four roles; harmless today because all four always run.

## 5. Reuse, modify, add

**Reuse unchanged:** `normalization.py` helpers, `contracts.py`, `io.py`, `artifacts.py`, BM25 and `Embedder`, `_bind_citations`, `actions_match` (for the legacy path and evaluation).

**Modify, keeping legacy behaviour as the default:**

| File | Change | Baseline effect |
|---|---|---|
| `llm.py` | attempt loop, `max_tokens`, timing, `finish_reason`, optional disk cache, `on_attempt` callback | Same retries and outputs; failed attempts now recorded |
| `models.py` | optional fields: `attempts`, timings, action `intent/concepts/condition`, `safety_blocks`, `fallback_used` | Old artifacts still load (all fields have defaults) |
| `config.py` | new sections `orchestration`, `budget`, `gate`, `router`, `evidence`, `profiler`, `cache`; `LLMConfig.max_tokens`, `timeout` | Defaults keep `mode = "fixed"` |
| `retrieval.py` | `dense_cosine` on `EvidenceSnippet`, `source_types` queries, MMR helper | Ranking unchanged |
| `prompts.py` | `peer_context` argument; Coordinator told which roles ran | No change when the argument is absent |
| `consensus.py` | active-role normalization, team-size quorum, `fallback_used` | Identical numbers with four roles |
| `evaluation.py` | `guardrail_consistency_rate`, role guards, supported-item metric | Old keys kept |
| `evolution.py` | `frozen`, `update_rule`, `protected_roles` | Legacy rule stays the default |
| `build_kb.py` | safety sections exempt from `MIN_WORDS`, `--out`, embedding reuse | `data/kb/` left in place for the frozen B3-L arm |
| `run_paper_eval.py` | import `RequestPacer` from the library | Same behaviour |

**New:** `evomdt/orchestration/` (engine, profiling, scoring, selection, dag, router, resources, scheduler, evidence, safety, gate, calibration, remediation, handoff, audit, schemas, gateway, mock backend, prompting), `data/rules/`, and scripts for mutations, splits, calibration, the adaptive evaluation, analysis, the Tier 1 pilot and freezing.

## 6. Dependencies between tasks

```
P0 attempts/max_tokens/timing ─┬─► P2 SRB (needs caps and charged retries)
P0 audit log ──────────────────┼─► every later phase logs into it
P0 KB fix ─────────────────────┼─► P1 rules (need contraindication atoms and evidence IDs)
P1 structured actions ─────────┼─► P3 agreement, P4 support check, P5 gate
P1 plan hash + verdicts ───────┼─► P5 gate safety condition, P1 release check
P2 DAG + scheduler ────────────┼─► P3 team selection (DAG built from the team), P5 remediation (DAG patches)
P3 profiler ───────────────────┴─► P3 scoring, P4 evidence needs, P6 privacy filter
P5 calibration ── needs ── calibration split (118 judged cases), archived runs
P6 Tier 1 pilot ── needs ── Ollama + a model, and pass marks agreed with the guide
P7 held-out run ── needs ── freeze, pre-registration, and the project lead's go-ahead
```

## 7. Risks of breaking existing behaviour

| Risk | Mitigation |
|---|---|
| Baseline numbers drift after shared files change | All baseline-affecting behaviour behind config, defaults reproduce today's path; the 25 existing tests stay unchanged and must pass |
| Old run JSON no longer loads | Every new model field is optional with a default; a test loads an archived-shape run |
| Overwriting `data/kb/` breaks the frozen B3-L reproduction | The fixed KB goes to `data/kb_v2/`; `data/kb/` is never written |
| Fake providers in `tests/conftest.py` do not accept new keyword arguments | The gateway checks the provider signature and falls back to the old call |
| Tenacity removal changes retry timing | Same attempt count and exponential backoff bounds |
| Archived runs and judge scores are git-ignored and exist only on this machine | Regression fixtures derived from them are copied into `tests/data/`; scripts record the source paths |

## 8. Things this project cannot do alone

* Clinician review of the rules, red flags, the 108-item classification, the mutation suite and the non-inferiority margin.
* The Tier 1 pilot pass marks, which the blueprint says to agree with the project guide first.
* Opening the held-out test split, which is a once-only methodological step for the project lead to authorise.
