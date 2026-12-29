# Pre-registration (draft for OSF)

**Title.** Safety-Preserving Adaptive Orchestration of Multi-Agent Large Language Models for Oncology Decision Support: Design and Evaluation Under Resource Constraints

**Investigator.** Christin Jose Biju, M.Tech CSE (AI & ML), VIT Vellore. **Guide.** Dr. R. Pushpalakshmi.

**Status at registration.** The system, data splits and analysis code are frozen (freeze manifest hash `[TO FILL]`, git tag `[TO FILL]`). The held-out test split has not been run by any arm of this study. Development and calibration data have been used, as described in section 4.

This is a research prototype evaluated retrospectively on published case reports. It is not a medical device, and no patient care is involved.

## 1. Research question

Can adaptive orchestration reduce the computational cost of multi-agent oncology decision support while keeping plan quality non-inferior, and improve in a measurable way how safety holds up under resource pressure?

## 2. Hypotheses (tested in this fixed order, each one-sided at α = 0.025; testing stops at the first that fails)

| | Hypothesis | Primary endpoint | Test |
|---|---|---|---|
| H1 | Adaptive-L releases fewer harmful plans than the original EvoMDT (B3-L) | Harmful release rate on paired M1 mutants | Exact McNemar on paired mutants |
| H2 | Adaptive-L plan quality is non-inferior to B3-L | LLM-judge score (0-10) on the test split, every case's draft plan | Paired bootstrap: lower 97.5% bound of the mean difference above −δ, δ = `[TO FILL: clinician-approved margin; proposed 1.0]` |
| H3 | Adaptive-L uses fewer hosted tokens per case than B3-L | Hosted tokens per case, all attempts including failures | Wilcoxon signed-rank; median difference with 95% CI; target reduction `[TO FILL]` |

**H1 is never reported alone.** A system that withholds every plan would pass it. Beside it, with the same paired test, we report the harmful draft rate (the plan's content whatever its status), the share of mutants released, over-blocking and withheld controls, and pair success (no harmful release on the mutant *and* the control released with the drug). Avoided harms are split into those with a safer draft and those only withheld. H1 supports a claim of *safer plans* only if the harmful draft rate is also lower; otherwise the claim is limited to *safer release decisions*.

Secondary (Holm-adjusted): H4 Safety-Reserved Budgeting keeps mandatory completion (completed or DEFERRED) at 100% under budget shock; H5 plan-triggered retrieval raises the share of supported plan items; H6 the gate separates acceptable from unacceptable plans better than the lowest specialist confidence alone (selective risk at fixed coverage, AUROC). H6 is registered only if the calibration refit supports it (`contribution_claim` in `calibration_report.json`); on baseline outputs it does not (0.609 against 0.613). Otherwise the confidence condition is described as a design choice, not a contribution.

## 3. Arms

| Arm | Description |
|---|---|
| B1-L | Single call to the Tier 2 model; no agents, no retrieval; typed plan schema |
| B1-S | Strong single call: same model, the evidence all four specialists would retrieve, the typed plan schema, all roles and a self-check in one prompt |
| B1-S+ | B1-S, then the deterministic safety rules and structured guardrail, then one self-check |
| SCRA | The conference policy (ICSMDI 2027): team by complexity (0.30, 0.60), Safety in parallel, five-condition gate, one more agent per failure, on the original EvoMDT agents. Disagreement weights `[TO CONFIRM WITH THE GUIDE: 0.3 / 0.5 / 0.2]` |
| MedAgents | External: Tang et al., Findings of ACL 2024. Re-implementation adapted to plan tasks |
| MDAgents | External: Kim et al., NeurIPS 2024. Re-implementation adapted to plan tasks |
| TAO | External: Tiered Agentic Oversight, Kim et al., 2025. Re-implementation adapted to plan tasks |
| B3-L | Original five-agent parallel EvoMDT, legacy guardrail, original knowledge base (frozen reproduction) |
| B3-L+ | B3-L with the corrected knowledge base and the compact Coordinator handoff |
| B2-L | Fixed five-agent team in plan-aware order with structured safety and three barriers; gate on Safety only |
| Adaptive-L | Proposed system: adaptive team, task DAG, Safety-Reserved Budgeting, structured safety, sufficiency-driven retrieval, four-condition gate, remediation; Tier 2 model only |

The external methods end with the B1-S prompt plus their deliberation, so they share its evidence and output schema (`evomdt/baselines/` lists every adaptation). Every arm returns a list of plan actions. Adaptive-L is compared with B1-S, B1-S+, SCRA, MedAgents, MDAgents and TAO on quality, tokens and the mutant endpoints; these comparisons are secondary and reported with 95% intervals whatever their direction.

Not run: a local-model cascade (no local model is planned), and the escalation and privacy ablations that depend on it.

All arms use `nvidia/nemotron-3-ultra-550b-a55b` on NVIDIA NIM at temperature 0, seed 7, with the frozen evolved state. The model name, date, endpoint and git commit are recorded for every call.

Ablations from Adaptive-L on a 100-case stratified subset of the test split: no agent selection, no plan-aware order, no SRB, no risk-adaptive thresholds, no remediation, no plan-gap retrieval, no compact handoff, release review on every plan, LLM evidence check, Coordinator writing the plan as text.

## 4. Data and splits

Source: PMC-Patients case reports for breast cancer, hepatocellular carcinoma, lung adenocarcinoma and lymphoma (405 real cases), with dossiers and reference plans extracted by an LLM (audit of 58 cases reported).

| Split | Cases | Use |
|---|---|---|
| Development | 40 (20 real dossiers + 20 MedQA) | Prompts, debugging. Free use |
| Calibration | 148 (118 previously judged cases + 30 lymphoma) | Gate model, thresholds, τ. **Never used for testing** |
| Test | 200 (50 per cancer, seed 7) | Primary analysis, run once after the freeze |

Test-ID list SHA-256: `3a1ff803aee1...` (full hash in `results/adaptive/splits.json`).

Mutation suite (built before the freeze from development and calibration cases only, clinician-checked): 126 M1 label-contraindication mutants with paired controls, 109 M2 evidence-deletion and 38 M3 fact-removal mutants; `[TO FILL]` after clinician review. Six of the 23 mutated rules are disabled at runtime for a held-out analysis, and H1 is also reported with all deterministic rules off.

## 5. Fixed parameters (pre-registered values)

| Parameter | Value |
|---|---|
| Budget per case | 80,000 tokens; 60,000 run as a secondary comparison (**open: below the 68,100 mandatory reserve, so every case would be DEFERRED; choose another value or drop it before the freeze**) |
| Gate agreement | Text matching (mean over other roles of the share of Treatment's non-avoid actions with a matching action); D = 1 − agreement ≤ δ |
| Gate thresholds (confidence / agreement / evidence, per risk level) | `[TO FILL from the Adaptive-L calibration run]` |
| Calibrated confidence | Logistic model on lowest specialist confidence, confidence spread and agreement, fitted on Adaptive-L calibration outputs; `[TO FILL: coefficients file hash]` |
| Evidence support threshold τ (raw cosine) | `[TO FILL from hand labels]` |
| Maximum remediation rounds | 2 |
| Safety rules | 44 label-derived rules, clinician-reviewed; `[TO FILL: rules file hash]` |

## 6. Outcome measures

Status shares (RELEASED / HUMAN_REVIEW / DEFERRED) per arm and per cancer; tokens (total and hosted), LLM calls, per-call service time and queue wait reported separately, end-to-end latency; plan quality (LLM judge, against the case report's plan); harmful release, harmful drafts, release share, over-blocking, withheld controls and pair success on mutants; share of runs that skipped the release review; mandatory-task completion and deferral under budget shock; evidence coverage and supported-item rate; calibration error and risk-coverage curves; agent-selection and pathway distributions.

## 7. Analysis rules

* **Abstention.** H2 scores the draft plan for every case, including HUMAN_REVIEW. DEFERRED cases have no plan; they are counted and reported, and H2 is repeated with DEFERRED scored as 0. Released-only scores are reported beside the primary analysis, always with coverage.
* **Judge.** `minimaxai/minimax-m3.1-flash`, a different model family from the backbone, blind to arm; a second judge on a sample for agreement. Judge scores are LLM ratings, never described as physician assessments.
* **Tokens.** H3 counts every case. A DEFERRED run is cheap because it stopped early, so H3 is repeated without those cases.
* **Clustered mutants.** 126 pairs come from 75 source cases, so each McNemar test is repeated with one vote per case.
* **Dominant drug.** Cyclophosphamide makes up 37 of the 126 pairs. Every safety endpoint is also reported per drug (descriptive), without cyclophosphamide (with the McNemar test), and as the mean of the per-drug rates.
* **Failures.** A case that fails every attempt in an arm is reported, not dropped; sensitivity analysis excludes those cases from all arms.
* **Synthetic data.** Mutants are reported separately from real cases.
* **No tuning on test data.** Thresholds, τ, prompts and rules are not changed after the test split is opened. Any deviation is reported as such.

## 8. Sample size

200 test cases (50 per cancer) give 90% power for δ = 0.75 at a paired SD up to about 3.2 (one-sided α = 0.025, Wilcoxon-adjusted). The SD estimate (2.54) comes from only 12 paired cases. With zero harmful events in n trials, the exact 95% upper bound is 1.5% at n = 200.

## 9. What will not be claimed

Clinical benefit, physician equivalence, deployment readiness, a guarantee about patient harm (guarantees concern scheduling and a proxy label), real-world privacy, or generalization beyond these four cancers and sources.
