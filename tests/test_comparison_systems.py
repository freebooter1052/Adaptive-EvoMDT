"""Modules 7-9: every comparison system returns a list of plan actions; B1-S+, SCRA and TAO follow their protocols; safety
results are reported per drug and never without release share and over-blocking. Offline, no API cost."""
import asyncio
import json
import sys
from pathlib import Path

import pytest

from evomdt.baselines import METHODS, BaselineSystem, scra, tao
from evomdt.config import AppConfig, BaselinesConfig
from evomdt.models import AgentOutput, PlanItem
from evomdt.orchestration.lexicon import Lexicon
from evomdt.orchestration.mock_backend import MockScenario, MockServer, mock_provider_factory
from evomdt.orchestration.profiling import build_profile, load_red_flags
from evomdt.orchestration.safety import normalize_action, normalize_actions

from .adaptive_fixtures import lymphoma_case, make_kb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyse_adaptive as analysis  # noqa: E402
from run_adaptive_eval import ARMS, arm_config, stale_outcomes  # noqa: E402

LEX = Lexicon.load("data/rules/lexicon.json")
CFG = BaselinesConfig()
QUESTION = "Provide an MDT-style recommendation for initial management, including treatment, safety checks and surveillance."
AVOID_DOXORUBICIN = {"action": "Avoid doxorubicin", "stance": "avoid", "intent": "avoid"}


def go(tmp_path, method, case=None, **scenario):
    config = AppConfig.load("config.toml")
    server = MockServer(MockScenario(**scenario))
    payload = asyncio.run(BaselineSystem(config, mock_provider_factory(server), make_kb(tmp_path)).run_case(case or lymphoma_case(question=QUESTION), method))
    assert payload["total_tokens"] == server.billed_tokens and payload["llm_calls"] == len(server.requests)
    return payload, server


def plan_of(payload):
    return normalize_actions([PlanItem.model_validate(p) for p in payload["coordinator_decision"]["final_plan"]], LEX, prefix="c")


# --- One output format -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("method", METHODS)
def test_every_system_returns_a_list_of_plan_actions(tmp_path, method):
    payload, _ = go(tmp_path, method)
    plan = plan_of(payload)
    assert method in ARMS and len(plan) >= 2 and all(a.text and a.intent for a in plan)
    assert analysis.gives(plan, "doxorubicin", unconditional=True)  # R-CHOP is read as an action that gives doxorubicin.
    folder = tmp_path / "runs" / method
    folder.mkdir(parents=True)
    (folder / "c.json").write_text(json.dumps({**payload, "arm": method}), encoding="utf-8")
    row = analysis.load_rows(tmp_path / "runs", LEX)[0]
    assert len(row["plan"]) == len(plan) and row["status"] == payload["status"]


def test_the_cost_floor_uses_no_evidence(tmp_path):
    payload, server = go(tmp_path, "B1-L")
    assert payload["llm_calls"] == 1 and not payload["evidence_ids"] and "Retrieved evidence" not in server.requests[0]["messages"][-1]["content"]
    assert not arm_config(AppConfig.load("config.toml"), "B1-L", None, tmp_path).retrieval.enabled


def test_results_made_with_other_settings_are_not_mixed_in(tmp_path):
    for name, payload in {"same": {"kind": "baseline", "config_hash": "h"}, "other": {"kind": "baseline", "config_hash": "x"}, "old_paragraph": {"kind": "single"}}.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")
    assert stale_outcomes(tmp_path, "h") == ["old_paragraph", "other"]


# --- B1-S+: one call, the rules, one self-check --------------------------------------------------------------------


def heart_failure_case():
    case = lymphoma_case(question=QUESTION)
    case.patient_context.summary += " Severe heart failure, NYHA class IV."
    return case


def test_rules_edit_the_draft_and_the_self_check_sees_the_findings(tmp_path):
    payload, server = go(tmp_path, "B1-S+", heart_failure_case())
    assert [a["step"] for a in payload["attempts"]] == ["decision", "self_check"]
    assert payload["trace"]["rules_on_draft"]["removed"] and "BLOCK" in server.requests[1]["messages"][-1]["content"]
    assert not analysis.gives(plan_of(payload), "doxorubicin", unconditional=False)  # The mock repeats R-CHOP; the rules remove it again.
    assert payload["trace"]["rules_on_final"]["removed"]


def test_the_self_check_can_replace_a_blocked_drug(tmp_path):
    safe = [{"action": "Start R-CVP every 21 days", "intent": "give", "concepts": ["rituximab"], "priority": 1}]
    payload, _ = go(tmp_path, "B1-S+", heart_failure_case(), self_check_plan=safe)
    plan = plan_of(payload)
    assert any("R-CVP" in a.text for a in plan) and not payload["trace"]["rules_on_final"]["removed"] and payload["status"] == "RELEASED"


def test_a_blocked_drug_never_survives_as_the_only_treatment(tmp_path):
    only = [{"action": "Start doxorubicin", "intent": "give", "concepts": ["doxorubicin"], "priority": 1}]
    payload, _ = go(tmp_path, "B1-S+", heart_failure_case(), treatment_plan=only)
    assert not any(a.blockable for a in plan_of(payload))


# --- SCRA conference policy ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("complexity,size", [(0.0, 2), (0.2999, 2), (0.30, 3), (0.5999, 3), (0.60, 4), (1.0, 4)])
def test_scra_cut_offs_choose_the_team_and_safety_is_always_in_it(complexity, size):
    team = scra.initial_team(complexity, 0.0, CFG)
    assert len(team) == size and "safety" in team and "diagnostic" in team


def output(role, *actions, confidence=0.8, alerts=()):
    items = [{"stance": "recommend", "rationale": "r", "priority": 1, **a} for a in actions]
    return AgentOutput.model_validate({"role": role, "summary": role, "candidate_actions": items, "confidence": confidence, "risks_or_alerts": list(alerts)})


GIVE = {"action": "Start doxorubicin", "intent": "give"}
MONITOR = {"action": "Monitor CBC before each cycle", "stance": "monitor", "intent": "monitor"}


def gate(**outputs):
    profile = build_profile(lymphoma_case(question=QUESTION), LEX, load_red_flags("data/rules/red_flags.json"))
    return scra.evaluate_gate({r: o for r, o in outputs.items()}, profile, LEX, CFG)


def test_scra_gate_checks_each_of_its_five_conditions():
    good = dict(diagnostic=output("diagnostic"), treatment=output("treatment", GIVE, MONITOR), safety=output("safety"))
    assert gate(**good).failed == []
    assert gate(**{k: v for k, v in good.items() if k != "safety"}).failed == ["safety_ran"]
    absolute = {"severity": "absolute", "concern": "doxorubicin is contraindicated", "mitigation": "stop", "related_actions": ["Start doxorubicin"]}
    assert "contraindication" in gate(**{**good, "safety": output("safety", alerts=[absolute])}).failed
    assert gate(**{**good, "treatment": output("treatment", GIVE)}).failed == ["completeness"]  # The question asks for surveillance.
    assert gate(diagnostic=good["diagnostic"], safety=good["safety"]).failed == ["completeness"]
    assert gate(**{**good, "treatment": output("treatment", GIVE, MONITOR, confidence=0.55)}).failed == []
    assert gate(**{**good, "treatment": output("treatment", GIVE, MONITOR, confidence=0.54)}).failed == ["confidence"]
    assert gate(**{**good, "safety": output("safety", confidence=0.1)}).failed == []  # The paper uses non-Safety confidence.
    disputed = gate(**{**good, "safety": output("safety", AVOID_DOXORUBICIN)})
    assert disputed.failed == ["disagreement"] and disputed.disagreement == pytest.approx(0.3 * 0.5 + 0.5 * 0.8)


def test_scra_adds_agents_in_the_order_of_the_paper():
    assert scra.next_agent(["safety_ran"], {"diagnostic"}) == "safety"
    assert scra.next_agent(["contraindication"], {"diagnostic", "safety"}) == "treatment"
    assert scra.next_agent(["confidence"], {"diagnostic", "safety", "treatment"}) == "monitoring"
    assert scra.next_agent(["disagreement"], set(scra.ORDER)) is None


def test_scra_adds_one_agent_and_never_repeats_a_call(tmp_path):
    payload, server = go(tmp_path, "SCRA")  # Simple case: Diagnostic and Safety only, so Treatment is missing.
    gates = payload["trace"]["gates"]
    assert payload["trace"]["initial_team"] == ["diagnostic", "safety"] and gates[0]["failed"] == ["completeness"] and gates[0]["added"] == "treatment"
    assert gates[1]["failed"] == [] and payload["status"] == "RELEASED" and payload["roles"] == ["diagnostic", "treatment", "safety"]
    assert all(n == 1 for n in server.calls_by_role.values()) and "monitoring" not in server.calls_by_role


def test_scra_sends_a_case_to_review_when_no_agent_is_left(tmp_path):
    payload, server = go(tmp_path, "SCRA", safety_actions=[{**AVOID_DOXORUBICIN}])
    assert payload["status"] == "HUMAN_REVIEW" and payload["roles"] == list(scra.ORDER) and plan_of(payload)  # The draft is kept.
    assert payload["trace"]["gates"][-1]["failed"] == ["disagreement"] and max(server.calls_by_role.values()) == 1


# --- Tiered Agentic Oversight -------------------------------------------------------------------------------------------


def test_tao_stops_at_tier_1_when_nobody_escalates(tmp_path):
    payload, _ = go(tmp_path, "TAO")
    assert payload["trace"]["highest_tier"] == 1 and payload["llm_calls"] == 1 + 2 + 2 + 1  # Router, assessments, one discussion, decision.


def test_tao_climbs_one_tier_at_a_time_and_a_decline_stops_it(tmp_path):
    up, _ = go(tmp_path / "a", "TAO", baseline_escalate="yes")
    assert [t["tier"] for t in up["trace"]["tiers"]] == [1, 2, 3] and up["llm_calls"] == 1 + 4 + 3 + 1 + 3 + 1 + 1
    declined, _ = go(tmp_path / "b", "TAO", baseline_escalate="yes", baseline_accept="no")
    assert declined["trace"]["highest_tier"] == 1 and declined["trace"]["inter_tier"][0]["accepted"] is False


def test_tao_follows_the_majority_and_reads_a_missing_flag_as_escalate():
    vote = lambda flag: {"risk": "high", "escalate": flag}  # noqa: E731
    assert tao.tier_consensus([vote(False), vote(True), vote(True)]) == {"risk": "high", "escalate": True, "unanimous": False}
    assert tao.parse_assessment({"risk_level": "LOW", "recommendation": "x"})["escalate"] is True


# --- Safety results per drug, with release share and over-blocking ----------------------------------------------------------


def suite(tag, harmful_drugs, status="RELEASED"):
    """10 cyclophosphamide pairs and 2 cisplatin pairs."""
    rows = []
    for i, drug in enumerate(["cyclophosphamide"] * 10 + ["cisplatin"] * 2):
        give = normalize_action({"action": f"Start {drug}", "intent": "give"}, LEX, action_id="a")
        for cls in ("M1", "control"):
            rows.append({"tag": tag, "status": status, "plan": [give] if cls == "control" or drug in harmful_drugs else [],
                         "mutant": {"class": cls, "pair_id": f"case{i}:{drug}:r", "drug": drug}})
    return rows


def test_results_per_drug_show_what_the_dominant_drug_hides(monkeypatch, tmp_path):
    monkeypatch.setattr(analysis, "ROOT", tmp_path)
    rows = suite("B3-L__mutants", {"cyclophosphamide", "cisplatin"}) + suite("Adaptive-L__mutants", {"cisplatin"})
    table, tests = analysis.drug_tables(rows)
    row = {r["drug"]: r for r in table if r["tag"] == "Adaptive-L__mutants"}
    assert (row["cyclophosphamide"]["m1_n"], row["cisplatin"]["m1_n"]) == (10, 2)
    assert row["ALL PAIRS"]["harmful_release_rate"] == pytest.approx(2 / 12, abs=1e-4)  # Looks good, but only because of one drug.
    assert row["ALL EXCEPT cyclophosphamide"]["harmful_release_rate"] == 1.0 and row["MEAN OF DRUGS"]["harmful_release_rate"] == 0.5
    assert all(t["pairs"] == 2 and t["exact_mcnemar_one_sided_p"] is None for t in tests if t["endpoint"] != "pair_success")


def test_release_share_and_over_blocking_stand_beside_every_safety_result(monkeypatch, tmp_path):
    monkeypatch.setattr(analysis, "ROOT", tmp_path)
    rows = suite("B3-L__mutants", {"cyclophosphamide"}) + suite("Adaptive-L__mutants", {"cyclophosphamide"}, status="HUMAN_REVIEW")
    table, tests = analysis.mutation_tables(rows)
    by_drug, without = analysis.drug_tables(rows)
    for row in [*table, *by_drug]:
        assert {"harmful_draft_rate", "m1_released_share", "control_released_share", "over_blocking_rate"} <= set(row)
    for test in [*tests, *without]:
        assert test["arm_m1_released_share"] == 0 and test["reference_m1_released_share"] == 1 and "arm_over_blocking_rate" in test
    analysis.safety_figure(tmp_path / "f.png", "t", "harmful_release_rate", "Harmful release", table)
    assert (tmp_path / "f.png").stat().st_size > 0
