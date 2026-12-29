# Status, measured results so far, open decisions and limitations

As of 2026-11-08. Nothing here is an evaluation of Adaptive EvoMDT on real model output: no live adaptive run has been made, and no API quota was spent during implementation.

## Update of 2026-12-29: modules 7-9

All work was offline. The agent model was tried again on this date and still returns 404 for this account, so **no comparison system has run on a real model yet**.

| Module | State | Still open |
|---|---|---|
| 7 Comparison systems | `evomdt/baselines/`, one file per system. New: `B1-S+`, `SCRA`, `TAO`; `B1-L` now returns a typed plan (D38-D41). All 11 arms ran through the runner on the 20 real development cases against the mock server without a failure; every arm except B2-L, which defers every case (below), returned a plan | The same 20 cases on a real model. Confirm the SCRA disagreement weights with the guide |
| 8 Safety test set | 126 M1/control pairs, 109 M2, 38 M3; results per drug (D42) | All 399 rows of `mutations.csv` need a clinician. Decide on the eight stale rows first (below) |
| 9 Statistics | Paired bootstrap, Wilcoxon and harmful drafts were already in place. Added: release share and over-blocking in every safety table, test row and harm figure | Judge files and live runs |

**SCRA weights.** Replayed on 146 archived development and calibration cases, the released share is 49% with the default weights 0.3/0.5/0.2, 85% with equal weights, 73% with 0.5/0.3/0.2 and 29% with an unweighted sum (`results/adaptive/scra_policy_replay.json`). The choice therefore changes what the paper says about SCRA; fix it before any live run.

**Eight stale mutants.** `build_mutations.py` now gives 391 records, not the stored 399. The stored suite predates fix D29 (2026-11-08). The baseline plan of `pmc-7886563-1` only named ABVD inside a multidisciplinary review; it did not give it. The code no longer counts that as treatment, so its two M1/control pairs, M2 and M3 disappear, as do M2 and M3 of `pmc-3654885-1`. The held-out rules do not change. The stored file was left as it is. Rebuild it and export the sheet again before the review starts (124 pairs, 107 M2, 36 M3), or have the eight rows rejected.

## Update of 2026-12-28: modules 1-6

No live run was made. The agent model of the baseline and of Adaptive-L (`nvidia/nemotron-3-ultra-550b-a55b`) now returns 404 for this account, and the second judge (`mistralai/mistral-large-4-1t-a52b`) returns 410, end of life. The 49.7k baseline median was measured on that agent model, so a replacement means running the baseline again too.

| Module | State | Still open |
|---|---|---|
| 1 Profiler and scoring | Unchanged; score weights not tuned | `red_flags.csv` (8 rows) needs a clinician |
| 2 Team and task order | Unchanged | - |
| 3 Budget | ID selection, lexical evidence check, shorter release review (D36, D37). Projection from seven stored runs: median 42.2k tokens if the review is never needed, 53.3k if it is always needed (baseline 49.7k). **The target depends on how often the review is skipped, which only live runs can show** | Live median on 10-20 development cases |
| 4 Evidence | tau now decides evidence support alone, so the 0.55 placeholder matters more than before. It is fitted on need/text pairs but also applied to action/text pairs: check the second use with `support-export` | 50 labels in `artifacts/adaptive/annotation/tau_pairs.csv`, then `tau-fit` |
| 5 Safety | Tools ready | `rules.csv` (44) and `removal_classes.csv` (108) need a clinician; the freeze also needs `mutations.csv` (399) and `margin.csv` (1) |
| 6 Gate and audit | The runner refuses to resume over results made with other settings. `artifacts/adaptive/runs/Adaptive-L` holds six from 2026-11-08: move the folder or use `--out` | 148 calibration runs, judging, refit. The claim that the gate beats lowest confidence stays **not supported** (0.609 against 0.613) |

**Open problem: B2-L defers every case.** All five agents are mandatory in that arm, so its reserve is 92,000 tokens, above the 80,000 budget (found in an offline run; the caps predate 2026-12-28). Give B2-L a budget of at least 92,000 or drop it.

Order that avoids paying twice: choose the model, label tau, finish the clinician review, check the development median, and only then run the 148 calibration cases. A change of tau, rules or model after that run invalidates it.

## Update of 2026-12-27: fixes before the experiments

All work was offline. No API call was made, so none of the changes below has a live measurement yet.

| Problem | State now | Still open |
|---|---|---|
| Adaptive runs may cost more than the baseline (49.7k median) | Release review skipped when nothing clinical changed (D31); cheaper evidence check (D32) | **H3 is still at risk.** Replayed on the seven stored runs that reached the Coordinator, the skip fires in only 1: the Coordinator usually changed or reworded a treatment. It is now told to copy wording exactly, which only a live run can test (`results/adaptive/token_savings_replay.json`) |
| No external baselines | MedAgents and MDAgents arms | Live runs. MDAgents can make many calls, so check its cost on development cases first |
| A single call may be as good | B1-S: same model, evidence and plan schema in one call | Live runs. If B1-S matches Adaptive-L on quality and pair success, the paper must say so |
| Safety test won by releasing nothing | Harmful drafts, release share, withheld controls and pair success reported and tested (D34) | Live mutant runs |
| Weak confidence gate (AUROC 0.609 against 0.613) | `fit_calibration.py` writes `contribution_claim`, currently **not supported**; H6 is conditional on it | Refit on Adaptive-L outputs |
| Missing H2 and H3 tests | Paired bootstrap and Wilcoxon in `analyse_adaptive.py`, one data split at a time, with DEFERRED sensitivity analyses | Judge files for both arms |
| Empty clinician sheets | Sheets now survive a round trip through Excel (UTF-8 BOM) | **A clinician has to fill them in.** The freeze still refuses |

Also fixed: M2 mutants hid the drug labels in the shared knowledge base and never restored them, so 250 of the 252 M1 and control cases would have run without label evidence. No mutant run had been made with real models, so no result is affected.

## What exists and works

* Baseline `EvoMDTSystem`, unchanged by default, reproducing the archived runs' prompts (verified for the Coordinator payload).
* `AdaptiveEvoMDT` with all twelve blueprint algorithms, behind configuration switches.
* 218 offline tests including I1-I12 end to end and the 2026-11-08 decisions (`tests/test_decisions_2026_11_08.py`).
* Evaluation tooling: splits, six arms and nine ablations, mutation suite, calibration, budget shock, Tier 1 pilot, freeze, analysis.

## Measured so far (archived data or offline runs)

| What | Value | Source | Nature |
|---|---|---|---|
| Contraindication atoms in KB | 41/41 labels (was 12/41) | `data/kb_v2/kb_manifest.json` | Measured |
| Legacy guardrail removals | 108 in 71 of 252 runs; 105 protective (44 prohibition, 61 monitoring/test/prophylaxis/mitigation), 3 active therapy | `tests/data/guardrail_removals.json` | Measured; classes by Claude from text, **need oncologist check** |
| Structured guardrail on those 108 | 105/105 protective items kept; 2 of 3 active-therapy items still removed | Phase 1 tests | Replay |
| Compact handoff size | median 33.4% of the full specialist payload (247 runs); about 10.7k tokens saved per Coordinator call | `results/adaptive/handoff_replay.json` | Replay; quality effect untested |
| Coordinator confidence vs judge "low" plans | AUROC 0.528 (n=115) | `results/adaptive/calibration_report.json` | Calibration split; reproduces blueprint F5 |
| Three-signal gate model (A9 concept agreement) | cross-fitted AUROC 0.541; lowest specialist confidence alone 0.613; difference 95% CI [-0.135, -0.016] | same | Calibration split, baseline outputs |
| Same model with the blueprint pilot's text agreement | 0.609 | same | Diagnostic |
| Certifiable risk-controlling threshold (targets 0.20-0.30) | none at n=118 | same | As the blueprint predicted |
| SRB under budget shock (480 runs, mock content, archived token costs; rerun 2026-12-27 with the current caps) | 0 releases without an exact-hash Safety verdict; mandatory path complete or DEFERRED in 100%; all audit chains valid. The mandatory reserve is 68,100 tokens, so every case is DEFERRED at intake up to 1.2x (59.7k). At 1.5x (74.6k), clean: 10% DEFERRED, Diagnostic funded in 0% and Monitoring in 60%; with 20% injected failures: 35% DEFERRED. At the chosen budget of 80,000 (separate run, 40 cases, not in the file), clean: 7.5% DEFERRED, Diagnostic 72.5%, Monitoring 57.5%; with failures: 32.5%, 60% and 37.5%. The earlier table (Diagnostic 70% at 1.5x) predated the cap increases after the live runs; the code before the 2026-12-27 changes gives the same shares as now at 1.2x and almost the same at 80,000. **Release share is 0% at every budget: a mock artifact** (the mock Safety lists no actions, so text agreement halves and the gate fails) | `results/adaptive/budget_shock.json`, `figures/fig_budget_shock.png` | Design check of funding and the safety property, not of release rates |
| Mutation suite | 126 M1/control pairs (23 rules, 6 held out), 109 M2, 38 M3 | `artifacts/adaptive/mutations.jsonl` | Synthetic, **needs clinician check**; cyclophosphamide is 37 of 126 pairs |

## Decisions taken (2026-11-08) and how they are implemented

| # | Decision | Implementation |
|---|---|---|
| 1 | Gate agreement uses **text matching** (blueprint Appendix A) | `gate.agreement_method = "text"` (default and `config.toml`); `gate.text_agreement` computed on first-round outputs, identical to the calibration features. The gate tests agreement ≥ t, which is the PPT's D = 1 − agreement ≤ δ with δ = 1 − t; D is logged in every gate report. The recommend-versus-avoid polarity check stays concept-based (a safety signal). The concept version is still computed and logged as a diagnostic |
| 2 | Budget **80,000** tokens per case (75,000 revised after the live smoke runs); 60,000 run as a comparison | `budget.tokens_per_case = 80000`. With measured caps the mandatory reserve is 68,100 tokens (14,300 Treatment + 14,100 Safety + 23,600 Coordinator + 16,100 release review; first recorded as 64,600) and Diagnostic needs 11,000 at intake, so 75,000 could never fund Diagnostic (needed in 74% of calibration cases). Safety remedies (about 26k) are still mostly unaffordable at 80,000, so a blocked plan usually ends HUMAN_REVIEW. Comparison: `run_adaptive_eval.py --arm Adaptive-L --budget 60000` (separate output tag). **Open problem (2026-12-27): 60,000 is below the reserve, so that arm DEFERS every case before any LLM call; pick a budget above 68,100 or drop the arm.** Behaviour when the budget is short is unchanged: an unfundable mandatory path ends **DEFERRED** (the brief's terminal state for resource limits); a selected optional role that cannot be funded makes the case **HUMAN_REVIEW**. Mandatory checks are never skipped |
| 3 | **Mandatory clinician review** before the freeze | `scripts/clinician_review.py export/apply/status` (sheets in `results/adaptive/clinician_review/`). `freeze.py write` refuses while anything is unreviewed or marked "modify"; a dry-run freeze (`--allow-unreviewed`) is recorded and cannot open the test split. Rejected rules are not loaded; rejected mutants are excluded from scoring; relabelled removals and the approved margin are recorded |
| 4 | **Tier 2 only** (no local LLM planned) | Adaptive-L is the proposed system. `cascade` stays off; Adaptive-C, the Tier 1 pilot and the `no_escalation`/`no_privacy` ablations are out of scope. The code remains but is not part of the study |
| 5 | **Refit calibration on Adaptive-L** outputs | Blocker removed: `score_paper_eval.py judge-arm` judges any arm folder (HUMAN_REVIEW drafts included, DEFERRED recorded as no plan, mutants excluded). `fit_calibration.py --source adaptive` reads the arm's first gate report and those judge files. The provisional calibrator was refitted with text agreement (cross-fitted AUROC 0.609 on baseline outputs) and remains provisional |
| 6 | **Freeze, tag, OSF, one test run** | Unchanged guard: the runner opens the test split only with `--confirm-frozen` and a manifest that matches the tree and was written after a complete review |

### First live runs (development cases, 2026-11-08)

Three live Adaptive-L runs on two development cases (about 63-71k tokens and 9-12 minutes each) exercised the real path end to end and found six problems the mock could not: wrong removals of a timing-context action, of conditional actions under "major" objections, of an MDT discussion, and of everything surgical via a generic block; a release-review cap that truncated every review; and a remedy that repeated an identical call. All are fixed (deviations D25-D30) with tests. The evidence-support placeholder τ = 0.55 sits near the bottom of the observed raw cosines (0.52-0.73 for need/atom pairs), so the coverage condition is weak until τ is set from hand labels.

### Run sequence that follows

```powershell
python scripts/run_adaptive_eval.py --arm Adaptive-L --split calibration          # API: ~148 cases
python scripts/score_paper_eval.py judge-arm --arm-dir artifacts/adaptive/runs/Adaptive-L --condition adaptive_l
python scripts/fit_calibration.py --source adaptive                               # then set gate.calibration_path
python scripts/clinician_review.py export   # -> reviewer fills the sheets -> python scripts/clinician_review.py apply
python scripts/annotation_sheets.py tau-export        # (done) a person labels artifacts/adaptive/annotation/tau_pairs.csv
python scripts/annotation_sheets.py tau-fit           # then set [evidence] tau
python scripts/annotation_sheets.py support-export    # after the Adaptive-L run; a person hand-checks 50 judgements
python scripts/annotation_sheets.py support-score
python scripts/freeze.py write              # refuses until the review is complete
git tag <freeze-tag>; pre-register on OSF (draft: docs/adaptive/08_preregistration_draft.md)
python scripts/run_adaptive_eval.py --arm <arm> --split test --confirm-frozen      # once per arm
python scripts/score_paper_eval.py judge-arm --arm-dir artifacts/adaptive/runs/<arm>   # every arm, B3-L included: H2 needs both
python scripts/analyse_adaptive.py                 # --split test by default
```

Threshold values (`[gate.*]`) are placeholders until the refit: choose them on the calibration split with `select_threshold` and record them before the freeze.

### Points to raise with the guide

* **Agreement is not independent in the plan-aware design.** Safety and Monitoring see Treatment's plan before they answer, unlike the blind baseline the text-agreement signal was measured on. In addition, the plan-aware Safety prompt asks for blocks and required actions, so Safety may list few candidate actions and contribute a share near zero, which pulls the mean down. The Adaptive-L calibration refit will show the real distribution; set the agreement threshold from it, not from the placeholders.
* **The PPT's confidence formula** (weighted mean of agent confidences against θ) differs from the blueprint's gate, which uses P(acceptable) from a logistic model on the lowest confidence, the spread and agreement. The code implements the blueprint version. If the PPT form should be pre-registered instead, that has to be decided before the freeze.

## Not done / incomplete

* No live runs of any new arm (needs API quota and your go-ahead; about 4.5 hours per five-agent arm on 200 cases at the measured NIM rate).
* LLM-based gap extraction in the profiler (`profiler.llm_extraction`) is a config flag with a verified merge function (`merge_llm_facts`), but the engine does not call an extraction model yet; the deterministic profiler runs alone.
* MCQ and short-answer tasks run only on the fixed pipeline (deviation D13).
* τ (raw-cosine support threshold) is a placeholder; the blueprint asks for ~50 hand-labelled pairs.
* Hand check of 50 support judgements (Phase 4 acceptance) needs live runs.
* Measurement scripts behind the blueprint's figures (Appendix A) are only partly in the repo. Now present: handoff-size replay (`measure_handoff.py`), the 108 removals (`extract_guardrail_removals.py`) and the confidence/agreement signals (`fit_calibration.py`). Not yet present: token share by role (Figure 2), the pathway replay on 252 dossiers, and the Monte Carlo budget simulation (Figure 5; `budget_shock.py` replaces it with real-engine runs).
* Nothing is committed (per the standing instruction).

## Known risks and limitations

* With the release review skipped, new monitoring, test or verification items from the Coordinator are checked by code only (concepts and treatment wording), not by the Safety agent. A drug missing from the lexicon and phrased without treatment wording would pass.
* The structured guardrail's protection of protective items is only as good as intent classification; the safety net is that blocking needs a give/conditional intent *and* a non-excluded blocked concept. Misclassifying a give as protective would keep a blocked drug in the plan; the barrier-3 rule re-check and release review then fail the case rather than release it, but this has been tested only on the mock.
* Timeouts are charged at the full cap (conservative), which raises deferrals under failure-heavy conditions.
* Lexicon and condition patterns are small and hand-curated; regex negation misfires in both directions.
* Mock tests exercise control flow, not model behaviour. Real models may produce intents, concepts and blocks that the normalizers handle less well.
* All results will rest on LLM-judge proxy labels and synthetic mutants. No claim of clinical benefit, physician equivalence, deployment readiness, or a guarantee about patient harm.
