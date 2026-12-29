# Adaptive EvoMDT

**Adaptive, Resource-Aware and Safety-Gated Multi-Agent Orchestration for Oncology Clinical Decision Support**

Christin Jose Biju (26MAI0055) · M.Tech CSE (AI & ML), VIT Vellore · Guide: Dr. R. Pushpalakshmi

> **Research prototype. Not a medical device. Not for clinical use.** Safety rules, red flags, thresholds and mutations are starting points that need review by a qualified oncologist. LLM-judge scores are model ratings, not physician assessments.

**Status (2026-11-08):** the adaptive system and the full evaluation infrastructure are implemented and tested offline (218 tests, mock backend, no API calls). No live evaluation of Adaptive EvoMDT has been run yet, so there are no results about its quality, cost or safety on real model output. See [docs/adaptive/07_status_limitations_decisions.md](docs/adaptive/07_status_limitations_decisions.md).

The technical specification is [docs/Adaptive_EvoMDT_Technical_Blueprint.pdf](docs/Adaptive_EvoMDT_Technical_Blueprint.pdf).

---

## What this is

EvoMDT (Liu et al., *npj Digital Medicine* 9, 124, 2026) models a tumour board with five LLM agents (Diagnostic, Treatment, Safety, Monitoring, Coordinator) and runs all of them on every case, in parallel. This repository keeps that pipeline as the baseline (`EvoMDTSystem`) and adds `AdaptiveEvoMDT`, which for each case:

1. profiles the dossier and scores complexity, risk and uncertainty (C/R/U), with red flags forcing the Full pathway;
2. selects the smallest team that meets every clinical need (Treatment, Safety and Coordinator are mandatory on plan tasks);
3. runs a task DAG in dependency order, so **Safety reviews Treatment's actual plan** instead of guessing it;
4. funds the work with **Safety-Reserved Budgeting (SRB)**: tokens for every mandatory task are reserved at intake, optional tasks run only if the reserve stays intact, and an unfundable mandatory path ends **DEFERRED**, never silently skipped;
5. checks safety at three barriers (pre-planning constraints, plan review, final release review) with structured action intents and sourced label rules, and binds every Safety verdict to the hash of the exact plan it reviewed;
6. retrieves evidence by clinical need and again for each proposed therapy, keeping a provenance ledger;
7. releases only when a conjunctive four-condition gate passes (calibrated confidence, action-level agreement, evidence coverage, Safety on this plan). Failures get a specific remedy, and when remedies run out the case goes to **HUMAN_REVIEW**.

Every run ends with exactly one status: **RELEASED**, **HUMAN_REVIEW** or **DEFERRED**. Everything is written to a hash-chained audit log.

## Architecture

```mermaid
flowchart LR
  IN[Case + budget<br/>tokens, RPM, deadline] --> P[1 Profiler<br/>facts with quotes,<br/>red flags, gaps, needs]
  P --> S[2 C/R/U scorer<br/>risk only rises]
  S --> T[3 Team + DAG<br/>minimum safe team]
  T --> B{SRB admit?}
  B -- no --> DEF[DEFERRED]
  B -- yes --> R[retrieve by need] --> C1[barrier 1<br/>constraints] --> TX[Treatment]
  R --> DX[Diagnostic<br/>optional]
  DX -. soft .-> TX
  TX --> SR[barrier 2<br/>plan-aware Safety]
  TX --> MO[Monitoring<br/>optional]
  TX --> SC[plan-gap retrieval<br/>+ support check]
  SR --> G{4-condition gate}
  MO -.-> G
  SC -.-> G
  G -- fail --> L[remediation ladder<br/>rerun Safety, replace action,<br/>retrieve, re-consult, escalate]
  L --> G
  G --> CO[Coordinator<br/>compact handoff]
  CO --> B3[barrier 3<br/>release review on final hash]
  B3 --> F{finalize}
  F --> REL[RELEASED]
  F --> HR[HUMAN_REVIEW]
  AUD[(hash-chained audit log)]
```

More detail: [docs/adaptive/architecture.md](docs/adaptive/architecture.md).

## Install

Python 3.12. From the repository root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .            # runtime: openai, pydantic, tenacity, torch, numpy, scipy ...
pip install "hypothesis>=6.100" pytest   # dev group in pyproject.toml
pip install -r requirements-data.txt     # only for rebuilding data and the KB
```

Create `.env` (git-ignored, never commit it):

```
NIM_API_KEY=...        # NVIDIA NIM; the configured Tier 2 model is nvidia/nemotron-3-ultra-550b-a55b
NIM_BASE_URL=https://integrate.api.nvidia.com/v1
```

The study uses the hosted Tier 2 model only (decision of 2026-11-08). The Tier 1 (local, Ollama) code path exists but is off and out of scope.

## Data and knowledge base

`data/` is git-ignored except `data/rules/` and `data/samples/`. `scripts/download_data.py` and `scripts/prepare_paper_data.py` rebuild the sources (see [data/MANIFEST.md](data/MANIFEST.md)).

| KB | Build | Used by |
|---|---|---|
| `data/kb` | original builder | frozen baseline B3-L only |
| `data/kb_v2` | `python scripts/build_kb.py --reuse-embeddings data/kb --out data/kb_v2` | every other arm. Safety sections (contraindications, boxed warnings, interactions) are exempt from the 40-word minimum: contraindication atoms for 41 of 41 labels instead of 12 |

Sources are limited by licence: **NCCN guidelines are excluded** (their notice forbids use with any AI model or tool), and RECIST 1.1 is excluded (text-mining licence only). Open-access guidelines, PMC manuscripts and openFDA labels are used.

Safety rules live in `data/rules/` and are rebuilt from label text:

```powershell
python scripts/build_safety_lexicon.py   # data/rules/lexicon.json (drugs from labels + curated regimens, procedures, conditions)
python scripts/build_safety_rules.py     # data/rules/safety_rules.json: each rule quotes its label and gets the KB evidence ID
```

## Configuration

One TOML file, `config.toml`. Every switch is also an ablation.

| Section / key | Values | Default |
|---|---|---|
| `orchestration.mode` | `fixed` (EvoMDTSystem) / `adaptive` (AdaptiveEvoMDT) | `fixed` |
| `orchestration.guardrail` | `legacy_string` / `structured` | `legacy_string` |
| `orchestration.handoff` | `full` / `compact` | `full` |
| `orchestration.team` | `adaptive` / `full` | `adaptive` |
| `orchestration.plan_aware`, `remediation`, `max_rounds` | bool, bool, int | `true`, `true`, `2` |
| `orchestration.retrieval` | `adaptive` / `per_role` | `adaptive` |
| `orchestration.gate` | `four_condition` / `safety_only` | `four_condition` |
| `orchestration.tier2`, `tier1`, `cascade`, `privacy_mode` | model keys, bools | NIM Nemotron, none, `false`, `false` |
| `[budget]` | `tokens_per_case`, `rpm`, `deadline_seconds`, `max_parallel`, VRAM/RAM floors, per-role `max_tokens` and `prompt_est` | 80000, 38, 1800, 3 |
| `[gate.low/medium/high]` | confidence, agreement, evidence thresholds (validated never to fall as risk rises) | blueprint placeholders |
| `gate.agreement_method` | `text` (blueprint Appendix A, pre-registered) / `concept` (A9, diagnostic) | `text` |
| `[evidence]` | `kb_dir`, `tau`, depth by risk, MMR λ, rounds, support check mode | `data/kb_v2`, 0.55 |
| `[evolution]` | `frozen`, `update_rule` (`legacy`/`bidirectional`), `protected_roles` | legacy; Safety is always protected in adaptive mode |
| `[cache]` | response cache for replay | off |

## Running

Original baseline, unchanged:

```powershell
python main.py run-case --input data/samples/cases/sample_hcc_case.json
python scripts/run_paper_eval.py run --system evomdt --files real_breast_cancer   # paper reproduction runner
```

Adaptive EvoMDT on one case:

```powershell
python main.py run-case --mode adaptive --input data/samples/cases/sample_hcc_case.json
```

For a real adaptive run, also set `[orchestration] guardrail = "structured"` and `handoff = "compact"`; the evaluation runner sets these per arm.

## Tests

```powershell
pytest -q
```

218 tests, offline, with no network or API calls (about 50 s). Read these first:

| File | Covers |
|---|---|
| `tests/test_invariants.py` | blueprint invariants I1-I12 end to end on the engine with the mock backend |
| `tests/test_phase1_safety.py` | structured guardrail, the 108-item regression set from archived runs, rules, barriers |
| `tests/test_phase2_scheduler.py` | SRB on 5,000 random traces plus property tests |
| `tests/test_phase0_measurement.py` | attempt accounting, audit chain, config |

The 25 original tests are unchanged and pass.

## Experiments

All runners are resumable and record failures. `--mock` runs any arm offline (no scientific result).

```powershell
python scripts/make_splits.py                       # dev 40 / calibration 148 / test 200 (50 per cancer), fixed seed
python scripts/run_adaptive_eval.py --arm B3-L+ --split development
python scripts/run_adaptive_eval.py --arm Adaptive-L --split calibration
python scripts/score_paper_eval.py judge-arm --arm-dir artifacts/adaptive/runs/Adaptive-L --condition adaptive_l
python scripts/fit_calibration.py --source adaptive # gate model + Learn-then-Test thresholds, calibration split only
python scripts/run_adaptive_eval.py --arm Adaptive-L --split calibration --budget 60000   # budget comparison
python scripts/build_mutations.py                   # 126 M1/control pairs, 109 M2, 38 M3 (synthetic)
python scripts/run_adaptive_eval.py --arm Adaptive-L --mutants artifacts/adaptive/mutations.jsonl
python scripts/run_adaptive_eval.py --arm Adaptive-L --mutants artifacts/adaptive/mutations.jsonl --holdout-rules results/adaptive/mutation_holdout_rules.json
python scripts/budget_shock.py                      # E3, offline
python scripts/clinician_review.py export          # review sheets; then the reviewer fills them in
python scripts/clinician_review.py apply           # records decisions; rejected rules and mutants are dropped
python scripts/freeze.py write                      # refuses until the clinician review is complete; then tag, pre-register
python scripts/run_adaptive_eval.py --arm Adaptive-L --split test --confirm-frozen   # once
python scripts/replay_token_savings.py              # offline: release-review skip and evidence check on stored runs
python scripts/replay_scra_policy.py                # offline: SCRA policy on archived outputs, sensitivity to its unpublished weights
python scripts/compare_support.py                   # offline: lexical against LLM evidence verdicts on stored pairs
python scripts/analyse_adaptive.py                  # --split test by default; every table and figure from stored outputs and audit logs
```

Every arm returns a list of plan actions. Arms: `B1-L` single call, no retrieval · `B1-S` strong single call (same evidence and plan schema) · `B1-S+` the same, then the safety rules, then one self-check · `SCRA` the conference policy on EvoMDT's agents · `MedAgents`, `MDAgents`, `TAO` external methods, re-implemented (`evomdt/baselines/`) · `B3-L` original EvoMDT (frozen) · `B3-L+` with KB fix and compact handoff · `B2-L` plan-aware structured safety, fixed team · `Adaptive-L` Tier 2 only (the proposed system). Ablations: `--ablate no_selection|no_plan_aware|no_srb|no_rat|no_trc|no_plan_gap|no_compact|always_review|llm_support|free_coordinator`. `Adaptive-C` (Tier 1 cascade) and the `no_escalation`/`no_privacy` ablations exist in code but are out of scope: no local model is planned.

The test split opens only with `--confirm-frozen` and a freeze manifest that matches the tree. Thresholds are never tuned on it.

## Repository layout

```
evomdt/
  pipeline.py, consensus.py, prompts.py ...  original EvoMDT (baseline), extended behind config switches
  baselines/           comparison systems, one file each: single-model arms, SCRA policy, MedAgents, MDAgents, TAO
  llm.py               attempt-level accounting, max_tokens, response cache
  orchestration/       Adaptive EvoMDT: engine, profiling, scoring, selection, dag, scheduler, gateway, router,
                       evidence, safety, gate, calibration, remediation, handoff, release, audit, mock_backend
data/rules/            sourced safety rules, lexicon, red flags (versioned)
scripts/               KB and rule builders, splits, runners, calibration, mutations, budget shock, analysis, freeze
tests/                 unit, property and invariant tests; tests/data holds the 108-item regression fixture
docs/adaptive/         audit, plan, phase reports, deviations, F1-F19 and I1-I12 reports, status and limitations
results/               paper_reproduction/ (baseline), adaptive/ (splits, mutations, calibration, budget shock)
```

## Reproducibility

- Temperature 0 and seed 7 on every agent. Hosted models change without notice: record date, model name, git commit, KB manifest hash and rules hash (the audit log's `run_start` event does this).
- Every LLM attempt, including failures, is in the audit log with its tokens. Publish each frozen run set's final audit head hashes.
- `results/adaptive/splits.json` fixes the splits; its `test_sha256` must not change after publication.

## Limitations

- The calibrated confidence model does not beat the lowest specialist confidence (AUROC 0.609 against 0.613). It is not claimed as a contribution.
- Adaptive-L is not yet shown to use fewer tokens than the original EvoMDT; see `docs/adaptive/07_status_limitations_decisions.md`.
- No clinician has reviewed the rules, red flags, the 108-item classification or the mutations yet. The freeze is blocked until they have (`scripts/clinician_review.py`).
- Quality labels come from LLM judges compared with case-report plans, not physicians.
- Four cancers, PMC-Patients case reports, LLM-extracted dossiers. No generalization claim.
- The budget defaults are not yet sized for the four-call mandatory path (see the status document).
- Not clinically validated. Do not use on real patients.

## References

- Q. Liu et al., "EvoMDT: A Self-Evolving Multi-Agent System for Structured Clinical Decision-Making in Multi-Cancer," *npj Digital Medicine* 9, 124, 2026. doi:10.1038/s41746-025-02304-8
- A. W. Moawad et al., "Multimodality Annotated HCC Cases with and without Advanced Imaging Segmentation (HCC-TACE-Seg)," The Cancer Imaging Archive, 2021. doi:10.7937/TCIA.5FNA-0924 (CC BY 4.0)
- H. Topcuoglu, S. Hariri, M.-Y. Wu, "Performance-Effective and Low-Complexity Task Scheduling for Heterogeneous Computing," *IEEE TPDS* 13(3), 2002 (HEFT upward rank)
- A. N. Angelopoulos, S. Bates, E. J. Candès, M. I. Jordan, L. Lei, "Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control," 2021
- Further references: blueprint Appendix B (read each primary source before citing)

## License

TODO: choose a license for the code. Third-party data keeps its own terms (HCC-TACE-Seg CC BY 4.0; openFDA labels CC0; guideline PDFs per `scripts/data_lock.json`; NCCN not used).
