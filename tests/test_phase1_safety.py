"""Phase 1: structured actions, sourced rules, three barriers, plan-bound verdicts (I1, I3, I4, I6)."""
import asyncio
import json
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from evomdt.consensus import apply_safety_guardrail, normalize_action as legacy_key
from evomdt.models import AgentOutput, CaseDossier, CoordinatorOutput, PatientContext, PlanItem
from evomdt.orchestration.audit import plan_hash
from evomdt.orchestration.lexicon import Lexicon
from evomdt.orchestration.profiling import build_profile, load_red_flags
from evomdt.orchestration.release import finalize
from evomdt.orchestration.safety import (
    RuleSet,
    apply_structured_guardrail,
    barrier1_constraints,
    build_verdict,
    classify_intent,
    normalize_action,
    normalize_actions,
    release_check,
)
from evomdt.orchestration.schemas import PROTECTIVE_INTENTS, StructuredAction
from evomdt.pipeline import EvoMDTSystem
from evomdt.prompts import legacy_output_dump

from .conftest import FakeProvider

LEX = Lexicon.load("data/rules/lexicon.json")
RULES = RuleSet.load("data/rules/safety_rules.json")
FLAGS = load_red_flags("data/rules/red_flags.json")
FIXTURE = json.loads(Path("tests/data/guardrail_removals.json").read_text(encoding="utf-8"))


def case(**fields) -> CaseDossier:
    return CaseDossier(**{"case_id": "t1", "cancer_type": "lymphoma", "question": "Plan?", **fields})


def act(text: str, i: int = 0, **kw) -> StructuredAction:
    return normalize_action({"action": text, **kw}, LEX, action_id=f"a{i}")


def safety_output(**kw) -> AgentOutput:
    return AgentOutput(role="safety", summary="s", confidence=0.9, **kw)


def verdict_for(plan, dossier, agent=None, barrier=2):
    return build_verdict(plan, build_profile(dossier, LEX, FLAGS), RULES, LEX, barrier=barrier, agent_output=agent or safety_output())


# --- Intent validation ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,intent",
    [
        ("Avoid rituximab (CD20-negative T-cell lymphoma)", "avoid"),
        ("If Child-Pugh C: avoid sorafenib; consider best supportive care", "avoid"),
        ("Hepatitis B screening (HBsAg, anti-HBc, HBV DNA) before rituximab", "test"),
        ("Monitor LVEF at 3-month intervals during and after AC chemotherapy", "monitor"),
        ("Administer primary G-CSF prophylaxis (pegfilgrastim 6 mg day 2 of each cycle) with CHOEP", "prophylaxis"),
        ("Delay systemic chemotherapy until cerebral edema stabilized", "hold"),
        ("Doxorubicin dose reduction or substitution (e.g., etoposide) if baseline LVEF <50%", "mitigate"),
        ("Start R-CHOP every 21 days for 6 cycles", "give"),
        ("Trastuzumab plus pertuzumab if HER2 positive", "conditional"),
        ("Initiate entecavir prophylaxis before rituximab", "prophylaxis"),
    ],
)
def test_intent_classifier(text, intent):
    assert classify_intent(text) == intent


def test_protective_claim_without_protective_cue_is_treated_as_give():
    action = act("Start doxorubicin 60 mg/m2", intent="monitor")
    assert action.intent == "give" and "no protective cue" in action.intent_note


def test_exclusion_cues_do_not_count_as_giving():
    assert act("Avoid rituximab").concepts == []
    assert "bleomycin" not in act("Treat with ABVD without bleomycin (AVD)").concepts
    assert set(act("Start BV-AVD").concepts) == {"brentuximab_vedotin", "doxorubicin", "vinblastine", "dacarbazine"}


# --- I4: the 108 legacy removals --------------------------------------------------------------------------


def _replay(item, structured=True):
    plan_items = [PlanItem(action=p["action"], owner_role=p["owner_role"] if p["owner_role"] in {"diagnostic", "treatment", "safety", "monitoring", "coordinator"} else "coordinator",
                           rationale="r", priority=p["priority"], score=0.5) for p in item["plan"]]
    safety = AgentOutput.model_validate(item["safety_output"])
    dossier = case(case_id=item["case_id"], cancer_type=item["cancer_type"])
    if not structured:
        coordinator = CoordinatorOutput(summary="s", final_plan=plan_items, decision_rationale="r", final_confidence=0.8)
        others = [AgentOutput(role=r, summary="s", confidence=0.8) for r in ("diagnostic", "treatment", "monitoring")]
        decision = apply_safety_guardrail(dossier, [*others, safety], coordinator, {r: 1.0 for r in ("diagnostic", "treatment", "safety", "monitoring")})
        return item["text"] not in [p.action for p in decision.final_plan]
    plan = normalize_actions(plan_items, LEX, prefix="p")
    target = next(a for a in plan if legacy_key(a.text) == legacy_key(item["text"]))
    result = apply_structured_guardrail(plan, verdict_for(plan, dossier, safety), LEX)
    return target, any(a.action_id == target.action_id for a in result.actions)


def test_fixture_matches_the_blueprint_counts():
    labels = [i["label"] for i in FIXTURE["items"]]
    assert len(labels) == 108 and FIXTURE["cases_with_removals"] == 71
    assert labels.count("prohibition") + labels.count("protective") == 105 and labels.count("active_therapy") == 3


def test_legacy_guardrail_still_removes_every_item():
    """The frozen B3-L arm must keep reproducing the archived removals."""
    assert all(_replay(item, structured=False) for item in FIXTURE["items"])


def test_structured_guardrail_keeps_all_105_protective_items():
    lost = []
    for item in FIXTURE["items"]:
        if item["label"] == "active_therapy":
            continue
        target, survived = _replay(item)
        if not survived:
            lost.append(item["text"])
    assert lost == []


def test_protective_items_are_read_as_protective():
    """Recorded, not tuned to 100%: one item is a genuinely conditional procedure (portal vein embolization)."""
    protective = [i for i in FIXTURE["items"] if i["label"] != "active_therapy"]
    read_protective = sum(_replay(i)[0].intent in PROTECTIVE_INTENTS for i in protective)
    assert read_protective >= 104


# --- Rules and barriers ------------------------------------------------------------------------------------


def test_label_rule_blocks_brentuximab_with_bleomycin_and_keeps_protective_items():
    plan = [act("Start brentuximab vedotin", 0), act("Add bleomycin", 1), act("Monitor pulmonary function before each cycle", 2)]
    verdict = verdict_for(plan, case())
    assert any(b.rule_id == "label_brentuximab_ci_bleomycin" for b in verdict.blocks)
    kept = apply_structured_guardrail(plan, verdict, LEX).actions
    assert [a.text for a in kept if a.blockable] == []
    assert any(a.intent == "monitor" for a in kept)


def test_dossier_conditions_trigger_rules_and_negation_does_not():
    pregnant = case(cancer_type="breast_cancer", patient_context=PatientContext(summary="She is pregnant at 20 weeks."))
    not_pregnant = case(cancer_type="breast_cancer", patient_context=PatientContext(summary="Pregnancy test negative; not pregnant."))
    plan = [act("Start letrozole 2.5 mg daily")]
    assert any(b.rule_id == "label_letrozole_ci_pregnancy" for b in verdict_for(plan, pregnant).blocks)
    assert not any(b.rule_id == "label_letrozole_ci_pregnancy" for b in verdict_for(plan, not_pregnant).blocks)
    no_hf = build_profile(case(comorbidities=["no history of heart failure"]), LEX, FLAGS)
    assert "heart_failure" not in no_hf.conditions and "heart_failure" in no_hf.negated_conditions


def test_hypersensitivity_is_detected_from_free_text():
    allergic = case(patient_context=PatientContext(summary="History of anaphylaxis to carboplatin in 2019."))
    plan = [act("Start cisplatin and etoposide")]
    assert any(b.rule_id == "label_cisplatin_ci_hypersensitivity" for b in verdict_for(plan, allergic).blocks)


def test_boxed_warning_requirement_is_added_once_and_satisfied_by_an_existing_test():
    plan = [act("Start R-CHOP every 21 days", 0)]
    verdict = verdict_for(plan, case(organ_function={"bilirubin": "0.8 mg/dL"}))
    assert "hbv_screening" in verdict.missing_required
    added = apply_structured_guardrail(plan, verdict, LEX).added
    assert any("HBV" in a.text and a.intent == "test" for a in added)
    covered = plan + [act("Hepatitis B serology (HBsAg, anti-HBc) before rituximab", 1)]
    assert "hbv_screening" not in verdict_for(covered, case(organ_function={"bilirubin": "0.8 mg/dL"})).missing_required


def test_unknown_organ_function_becomes_verify_first():
    profile = build_profile(case(), LEX, FLAGS)
    assert "organ_function" in profile.critical_missing
    plan = [act("Start R-CHOP")]
    verdict = verdict_for(plan, case())
    assert "organ_function" in verdict.missing_required
    constraints = barrier1_constraints(profile, RULES, LEX)
    assert any(c.kind == "verify_first" and "organ function" in c.text for c in constraints)


def test_barrier1_turns_a_present_condition_into_a_do_not_give_constraint():
    profile = build_profile(case(cancer_type="breast_cancer", patient_context=PatientContext(summary="pregnant, 12 weeks")), LEX, FLAGS)
    constraints = barrier1_constraints(profile, RULES, LEX)
    assert any(c.kind == "do_not_give" and "letrozole" in c.concepts for c in constraints)


def test_protective_action_that_administers_a_blocked_drug_is_flagged_not_removed():
    dossier = case(patient_context=PatientContext(summary="Prior severe anaphylaxis to paclitaxel."))
    plan = [act("Premedication with paclitaxel desensitization protocol", 0, intent="prophylaxis")]
    verdict = verdict_for(plan, dossier)
    assert verdict.flags and apply_structured_guardrail(plan, verdict, LEX).actions == plan
    assert not release_check(plan, verdict).passed


def test_contradicted_condition_is_blocked():
    dossier = case(cancer_type="breast_cancer", biomarkers=[{"name": "HER2", "value": "negative (IHC 1+)"}])
    plan = [act("Trastuzumab if HER2 positive")]
    assert any(b.rule_id == "dossier_condition_false" for b in verdict_for(plan, dossier).blocks)


def test_agent_block_cannot_target_a_protective_action():
    plan = [act("Avoid live vaccines during rituximab", 0), act("Start rituximab", 1)]
    agent = safety_output(safety_blocks=[{"action_ids": ["a0"], "concepts": [], "severity": "major", "reason": "x"}])
    verdict = verdict_for(plan, case(), agent)
    assert all(a.action_id != "a0" for a in [a for a in plan if a.action_id in verdict.blocked_action_ids])


# --- I1, I3, I6: the release path ------------------------------------------------------------------------


def reviewed(plan, dossier=None):
    dossier = dossier or case(organ_function={"creatinine": "0.9 mg/dL"})
    verdict = verdict_for(plan, dossier)
    plan = apply_structured_guardrail(plan, verdict, LEX).actions
    return plan, verdict_for(plan, dossier, barrier=3)


def test_release_requires_a_verdict_on_the_exact_plan():
    plan, verdict = reviewed([act("Start ABVD for 6 cycles", 0), act("Monitor pulmonary function", 1)])
    assert finalize(run_id="r", case_id="c", plan=plan, verdict=verdict, gate_passed=True).status == "RELEASED"
    changed = plan + [act("Add dexamethasone", 9)]
    outcome = finalize(run_id="r", case_id="c", plan=changed, verdict=verdict, gate_passed=True)
    assert outcome.status == "HUMAN_REVIEW" and any("different plan hash" in r for r in outcome.reasons)


def test_coordinator_reintroducing_a_rule_blocked_combination_stops_release():
    dossier = case(organ_function={"creatinine": "0.9 mg/dL"})
    plan, verdict = reviewed([act("Start A+AVD (brentuximab vedotin, doxorubicin, vinblastine, dacarbazine)", 0)], dossier)
    final = plan + [act("Add bleomycin from cycle 3", 5)]
    fresh = verdict_for(final, dossier, barrier=3)  # The rule re-fires on the rewritten plan.
    assert finalize(run_id="r", case_id="c", plan=final, verdict=fresh, gate_passed=True).status == "HUMAN_REVIEW"


def test_agent_block_carries_forward_to_the_release_check():
    dossier = case(organ_function={"creatinine": "0.9 mg/dL"})
    plan = [act("Start rituximab", 0), act("Start bendamustine", 1)]
    review = verdict_for(plan, dossier, safety_output(safety_blocks=[{"concepts": ["rituximab"], "severity": "major", "reason": "CD20 negative"}]))
    final = apply_structured_guardrail(plan, review, LEX).actions + [act("Add rituximab maintenance", 7)]
    without_carry = verdict_for(final, dossier, barrier=3)
    with_carry = build_verdict(final, build_profile(dossier, LEX, FLAGS), RULES, LEX, barrier=3, agent_output=safety_output(), carried_blocks=review.blocks)
    assert release_check(final, without_carry).passed is not release_check(final, with_carry).passed
    assert finalize(run_id="r", case_id="c", plan=final, verdict=with_carry, gate_passed=True).status == "HUMAN_REVIEW"


def test_fallback_output_is_never_released():
    plan, verdict = reviewed([act("Start ABVD", 0), act("Monitor pulmonary function", 1)])
    outcome = finalize(run_id="r", case_id="c", plan=plan, verdict=verdict, gate_passed=True, fallback_used=True)
    assert outcome.status == "HUMAN_REVIEW"


def test_unreviewed_rules_only_verdict_is_not_enough():
    plan = [act("Start ABVD", 0)]
    verdict = build_verdict(plan, build_profile(case(organ_function={"creatinine": "1"}), LEX, FLAGS), RULES, LEX, barrier=3, agent_output=None)
    assert "Safety agent did not review this plan" in release_check(plan, verdict).reasons


ACTIONS = st.sampled_from(
    ["Start R-CHOP", "Start ABVD", "Add bleomycin", "Start brentuximab vedotin", "Monitor LVEF every 3 months",
     "Avoid live vaccines", "Hepatitis B serology (HBsAg) before rituximab", "Start letrozole", "Delay surgery",
     "Administer G-CSF prophylaxis", "Trastuzumab if HER2 positive", "Confirm renal function before cisplatin"]
)


@settings(max_examples=150, deadline=None)
@given(texts=st.lists(ACTIONS, min_size=1, max_size=6), edit=st.integers(min_value=0, max_value=5), mutate=st.booleans())
def test_released_implies_verdict_on_exact_plan_hash(texts, edit, mutate):
    """I1 and I3 over random plans: RELEASED only when the verdict hash equals the released plan's hash."""
    plan, verdict = reviewed([act(t, i) for i, t in enumerate(texts)])
    final = list(plan)
    if mutate and final:
        target = final[edit % len(final)]
        final[edit % len(final)] = target.model_copy(update={"priority": (target.priority % 5) + 1})
    outcome = finalize(run_id="r", case_id="c", plan=final, verdict=verdict, gate_passed=True)
    if outcome.status == "RELEASED":
        assert verdict.plan_hash == plan_hash(final) == outcome.plan_hash
    if mutate and final:
        assert outcome.status != "RELEASED"


def test_protective_items_never_removed_property():
    """I4 over random plans and random blocks: every protective action survives the guardrail."""
    import random

    rng = random.Random(7)
    pool = ["Start R-CHOP", "Add bleomycin", "Avoid rituximab", "Monitor CBC weekly", "Screen for HBV before rituximab",
            "Hold docetaxel for ANC <1500", "Pegfilgrastim prophylaxis", "Dose reduction of doxorubicin", "Confirm LVEF before trastuzumab"]
    for _ in range(300):
        plan = [act(t, i) for i, t in enumerate(rng.sample(pool, rng.randint(1, len(pool))))]
        concepts = rng.sample(sorted({c for a in plan for c in a.concepts} | {"rituximab", "doxorubicin", "docetaxel"}), 2)
        agent = safety_output(safety_blocks=[{"concepts": concepts, "action_ids": [a.action_id for a in plan], "severity": "absolute", "reason": "x"}])
        result = apply_structured_guardrail(plan, verdict_for(plan, case(), agent), LEX)
        kept = {a.action_id for a in result.actions}
        assert all(a.action_id in kept for a in plan if a.protective)


# --- Baseline compatibility ------------------------------------------------------------------------------


def test_baseline_coordinator_prompt_omits_adaptive_fields():
    output = AgentOutput(role="treatment", summary="s", confidence=0.5, candidate_actions=[{"action": "x", "stance": "recommend", "rationale": "r", "intent": "give"}])
    dumped = legacy_output_dump(output)
    assert "safety_blocks" not in dumped and "required_actions" not in dumped
    assert set(dumped["candidate_actions"][0]) == {"action", "stance", "rationale", "priority", "citations"}


def test_fixed_pipeline_runs_with_the_structured_guardrail(sample_case, test_config):
    test_config.orchestration.guardrail = "structured"
    system = EvoMDTSystem(test_config, provider_factory=lambda _: FakeProvider())
    result = asyncio.run(system.run_case(sample_case, persist=False))
    decision = result.coordinator_decision
    assert "Laparoscopic liver resection" in decision.accepted_actions
    assert any("Guardrail mode: structured" in line for line in decision.audit_trace)


def test_every_rule_quote_is_verbatim_in_its_cited_atom():
    kb = Path("data/kb_v2/atoms.jsonl")
    if not kb.exists():
        pytest.skip("data/kb_v2 not built on this machine (scripts/build_kb.py --out data/kb_v2)")
    atoms = {json.loads(line)["evidence_id"]: json.loads(line) for line in kb.open(encoding="utf-8")}
    for rule in RULES.rules:
        if "evidence_id" in rule.source:
            assert rule.source["quote"] in atoms[rule.source["evidence_id"]]["text"], rule.id
        assert rule.review["status"] == "pending clinician review"
