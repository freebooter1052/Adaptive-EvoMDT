"""Phase 3: profiler (A1), C/R/U scoring (A2), minimum safe team (A3), compact handoff and PAC (A11)."""
import itertools
import json

import pytest

from evomdt.config import ScoringConfig
from evomdt.models import AgentOutput, CaseDossier, PatientContext
from evomdt.orchestration.handoff import compact_handoff, full_handoff, pac_scores
from evomdt.orchestration.lexicon import Lexicon
from evomdt.orchestration.profiling import build_profile, dossier_text, load_red_flags, merge_llm_facts
from evomdt.orchestration.safety import normalize_action
from evomdt.orchestration.schemas import CaseProfile, RoutingScore
from evomdt.orchestration.scoring import score_case
from evomdt.orchestration.selection import SPECIALISTS, mandatory_roles, needed_roles, select_team

LEX = Lexicon.load("data/rules/lexicon.json")
FLAGS = load_red_flags("data/rules/red_flags.json")


def case(**fields):
    return CaseDossier(**{"case_id": "p1", "cancer_type": "breast_cancer", "question": "Plan?", **fields})


def profile_of(**fields):
    return build_profile(case(**fields), LEX, FLAGS)


# --- A1 profiler -----------------------------------------------------------------------------------------


def test_every_accepted_fact_has_a_verbatim_quote():
    dossier = case(stage="IIA", pathology_summary="Invasive ductal carcinoma", organ_function={"bilirubin": "0.6 mg/dL"},
                   patient_context=PatientContext(summary="ECOG 1. History of heart failure."))
    profile = build_profile(dossier, LEX, FLAGS)
    text = dossier_text(dossier)
    assert profile.facts and all(fact.quote in text for fact in profile.facts)


def test_llm_facts_without_a_verbatim_quote_are_rejected():
    dossier = case(patient_context=PatientContext(summary="Performance status is ECOG 2 per oncology note."))
    profile = build_profile(dossier, LEX, FLAGS)
    updated, rejected = merge_llm_facts(profile, dossier, [
        {"field": "stage", "value": "IV", "quote": "metastatic to bone"},  # invented
        {"field": "organ_function.creatinine", "value": "1.0", "quote": ""},
        {"field": "performance_status", "value": "2", "quote": "ECOG 2 per oncology note"},
    ])
    assert len(rejected) == 2 and any(f.source == "llm" and f.field == "performance_status" for f in updated.facts)


def test_missing_critical_information_is_unknown_never_normal():
    profile = profile_of()
    assert set(profile.critical_missing) == {"stage", "pathology", "organ_function", "performance_status"}
    assert "organ_function_unknown" in profile.conditions


@pytest.mark.parametrize("text,condition,present", [
    ("No history of heart failure.", "heart_failure", False),
    ("Denies chest pain; history of heart failure with reduced EF.", "heart_failure", True),
    ("Pregnancy was ruled out.", "pregnancy", False),
    ("Hepatitis B serology negative.", "hbv_infection", False),
    ("Chronic hepatitis B on entecavir.", "hbv_infection", True),
    ("No evidence of cord compression, but tumour lysis labs abnormal.", "tumor_lysis", True),
])
def test_negation_handling(text, condition, present):
    profile = profile_of(patient_context=PatientContext(summary=text))
    assert (condition in profile.conditions) is present


def test_performance_status_parsed_with_word_boundaries_not_substrings():
    """Finding F19: '2' in a string must not read as ECOG 2."""
    assert "ecog_3_4" not in profile_of(patient_context=PatientContext(performance_status="ECOG 1", summary="2 children")).conditions
    assert "ecog_3_4" in profile_of(patient_context=PatientContext(performance_status="ECOG 3")).conditions
    assert "ecog_3_4" in profile_of(patient_context=PatientContext(summary="Karnofsky 40, bedbound")).conditions


def test_conflicting_information_is_detected():
    profile = profile_of(biomarkers=[{"name": "HER2", "value": "positive"}, {"name": "HER2", "value": "negative"}])
    assert profile.conflicts and "HER2" in profile.conflicts[0]
    staged = profile_of(stage="II", patient_context=PatientContext(summary="CT shows stage IV disease."))
    assert any("stage" in c for c in staged.conflicts)


def test_numeric_conditions_from_labs():
    assert "anc_below_1500" in profile_of(patient_context=PatientContext(summary="ANC 1.1 x10^9/L on day 1.")).conditions
    assert "anc_below_1500" not in profile_of(patient_context=PatientContext(summary="ANC 3200/mm3")).conditions
    assert "bilirubin_above_5" in profile_of(organ_function={"bilirubin": "6.2 mg/dL"}).conditions


def test_evidence_needs_cover_each_role_and_each_named_drug():
    profile = profile_of(stage="II", prior_treatments=["tamoxifen 2019-2022"])
    roles = {need.role for need in profile.evidence_needs}
    assert {"treatment", "diagnostic", "monitoring", "safety"} <= roles
    assert any(need.concept == "tamoxifen" and need.source_types == ["drug_label"] for need in profile.evidence_needs)


# --- A2 scoring ------------------------------------------------------------------------------------------


def test_scores_follow_the_blueprint_formulas():
    profile = CaseProfile(case_id="x", lesion_count=2, biomarker_count=3, prior_lines=3, comorbidity_count=4,
                          critical_missing=["stage", "pathology"], missing_items=["a", "b", "c", "d", "e", "f"],
                          risk_terms=["renal_impairment"], age=72)
    score = score_case(profile, ScoringConfig())
    assert score.complexity == round(0.25 * 2 / 4 + 0.20 * 3 / 6 + 0.25 + 0.15 + 0.15, 4)
    assert score.risk == round(0.25 + 0.25 + 0.20, 4)
    assert score.uncertainty == round(0.6 * 2 / 4 + 0.4, 4)
    assert score.pathway == "full" and score.level == "high"


def test_light_pathway_needs_stage_and_pathology():
    complete = profile_of(stage="I", pathology_summary="IDC", organ_function={"creatinine": "0.8"}, patient_context=PatientContext(age=50, performance_status="ECOG 0"))
    assert score_case(complete, ScoringConfig()).pathway == "light"
    no_pathology = profile_of(stage="I", organ_function={"creatinine": "0.8"}, patient_context=PatientContext(age=50, performance_status="ECOG 0"))
    assert score_case(no_pathology, ScoringConfig()).pathway == "standard"


def test_every_routing_decision_is_explained():
    score = score_case(profile_of(stage="II"), ScoringConfig())
    assert score.reasons and score.contributions


# --- A3 team selection: every need-flag combination ---------------------------------------------------------


NEED_KEYS = ["plan_task", "full_pathway", "diagnostic_info_missing_or_conflicting", "question_diagnosis", "question_management", "question_follow_up"]


@pytest.mark.parametrize("flags", list(itertools.product([False, True], repeat=len(NEED_KEYS))))
def test_all_need_combinations_keep_mandatory_roles_and_meet_every_need(flags, monkeypatch):
    needs = dict(zip(NEED_KEYS, flags))
    import evomdt.orchestration.selection as selection

    monkeypatch.setattr(selection, "need_flags", lambda profile, score: needs)
    profile = CaseProfile(case_id="x", task_type="plan_eval" if needs["plan_task"] else "mcq")
    team = select_team(profile, RoutingScore(complexity=0, risk=0, uncertainty=0, level="low", pathway="light"))
    selected = set(team.selected)
    assert mandatory_roles(needs) <= selected
    assert set(needed_roles(needs)) <= selected
    assert {"safety", "coordinator"} <= selected
    if needs["plan_task"]:
        assert {"treatment", "monitoring"} <= selected  # Monitoring is downgraded, never dropped, on plan tasks.
    minimal = mandatory_roles(needs) | set(needed_roles(needs))
    assert selected == minimal | {"coordinator"}  # Nothing beyond what a need requires.
    assert set(team.reasons) == selected and all(r in team.skipped for r in SPECIALISTS if r not in selected)


def test_light_low_risk_monitoring_is_downgraded_when_cascade_is_on():
    complete = profile_of(stage="I", pathology_summary="IDC", organ_function={"creatinine": "0.8"}, patient_context=PatientContext(age=50, performance_status="ECOG 0"))
    team = select_team(complete, score_case(complete, ScoringConfig()), cascade=True)
    assert "monitoring" in team.selected and team.tiers["monitoring"] == 1 and "diagnostic" in team.skipped


def test_full_team_mode_selects_everyone():
    team = select_team(profile_of(), score_case(profile_of(), ScoringConfig()), mode="full")
    assert set(team.selected) == {*SPECIALISTS, "coordinator"}


# --- A11 compact handoff and PAC ---------------------------------------------------------------------------


def _outputs():
    long_text = "Detailed rationale " * 60
    return {
        role: AgentOutput(role=role, summary=long_text, confidence=0.8, structured_findings=[long_text] * 4,
                          candidate_actions=[{"action": "Start R-CHOP", "stance": "recommend", "rationale": long_text, "intent": "give"}],
                          supporting_facts=[{"field_path": "stage", "value": "II", "note": long_text}])
        for role in ("treatment", "safety", "monitoring")
    }


def test_compact_handoff_is_smaller_than_full_and_keeps_every_action():
    outputs = _outputs()
    plan = [normalize_action({"action": "Start R-CHOP", "intent": "give", "citations": [{"evidence_id": "E1"}]}, LEX, action_id="a0")]
    common = dict(case_payload={"case_id": "x"}, plan=plan, outputs=outputs, verdict=None, roles_skipped={}, critical_missing=[], conflicts=[], consensus={}, support={})
    compact, full = json.dumps(compact_handoff(**common)), json.dumps(full_handoff(**common))
    assert len(compact) < 0.3 * len(full)
    assert json.loads(compact)["handoff"]["plan"][0]["evidence_ids"] == ["E1"]


def test_pac_rewards_supported_claims_and_ignores_safety_votes():
    outputs = {r: AgentOutput(role=r, summary="s", confidence=0.8) for r in ("treatment", "monitoring", "safety")}
    action = normalize_action({"action": "Start R-CHOP"}, LEX, action_id="a0")
    role_actions = {"treatment": [action], "monitoring": [action], "safety": [action]}
    weights = {"treatment": 1.0, "monitoring": 1.0, "safety": 5.0}
    supported = pac_scores([action], role_actions, outputs, weights, {"a0": "supported"})["a0"]
    unsupported = pac_scores([action], role_actions, outputs, weights, {})["a0"]
    assert supported == 1.0 and unsupported < supported
    only_treatment = pac_scores([action], {"treatment": [action]}, {"treatment": outputs["treatment"]}, weights, {"a0": "supported"})["a0"]
    assert only_treatment == 1.0  # Normalized over roles that ran.


def test_fixed_pipeline_with_compact_handoff_runs_and_shrinks_the_coordinator_prompt(sample_case, test_config):
    import asyncio

    from evomdt.pipeline import EvoMDTSystem

    from .conftest import FakeProvider

    sizes = {}
    for mode in ("full", "compact"):
        seen = []

        class Recording(FakeProvider):
            async def generate_structured(self, messages, parser):
                if "coordinator agent" in messages[0].content.lower():
                    seen.append(len(messages[1].content))
                return await super().generate_structured(messages, parser)

        test_config.orchestration.handoff = mode
        result = asyncio.run(EvoMDTSystem(test_config, provider_factory=lambda _: Recording()).run_case(sample_case, persist=False))
        assert result.coordinator_decision.final_plan
        sizes[mode] = seen[0]
    assert sizes["compact"] < sizes["full"]
