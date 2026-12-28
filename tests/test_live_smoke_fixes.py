"""Fixes found in the first live Adaptive-L run (2026-11-08, development case pmc-1617093-1)."""
import asyncio

from evomdt.config import AppConfig
from evomdt.models import AgentOutput
from evomdt.orchestration.audit import AuditLog, plan_hash
from evomdt.orchestration.lexicon import Lexicon
from evomdt.orchestration.mock_backend import MockScenario
from evomdt.orchestration.safety import apply_structured_guardrail, blocks_from_agent, normalize_action
from evomdt.orchestration.schemas import SafetyBlock, SafetyVerdict

from .adaptive_fixtures import adaptive_config, lymphoma_case, system

LEX = Lexicon.load("data/rules/lexicon.json")


def act(text, i=0, **kw):
    return normalize_action({"action": text, **kw}, LEX, action_id=f"a{i}")


def test_timing_context_is_not_administered():
    daa = act("Initiate DAA therapy for chronic hepatitis C (timing relative to surgery per multidisciplinary discussion)")
    assert "surgery" not in daa.concepts
    assert "rituximab" not in act("Start entecavir before rituximab").concepts
    assert "chemotherapy" in act("Pre-operative chemotherapy with AC").concepts or "doxorubicin" in act("Pre-operative chemotherapy with AC").concepts
    assert "liver_resection" not in act("Post-resection surveillance CT every 3 months").concepts
    assert "liver_resection" in act("Proceed with liver resection after recovery").concepts


def verdict_with(block):
    return SafetyVerdict(plan_hash="h", barrier=2, blocks=[block], rules_complete=True, agent_reviewed=True)


def test_conditional_action_survives_a_major_agent_objection_but_not_a_rule_or_absolute_block():
    plan = [act("Liver resection if Child-Pugh A and adequate future liver remnant", 0), act("Start sorafenib", 1)]
    assert plan[0].intent == "conditional"
    major = SafetyBlock(concepts=["liver_resection"], severity="major", reason="verify reserve first", source="agent")
    assert [a.action_id for a in apply_structured_guardrail(plan, verdict_with(major), LEX).actions] == ["a0", "a1"]
    absolute = major.model_copy(update={"severity": "absolute"})
    assert [a.action_id for a in apply_structured_guardrail(plan, verdict_with(absolute), LEX).actions] == ["a1"]
    rule = major.model_copy(update={"source": "rule", "rule_id": "r"})
    assert [a.action_id for a in apply_structured_guardrail(plan, verdict_with(rule), LEX).actions] == ["a1"]
    give = [act("Perform liver resection", 0)]
    assert apply_structured_guardrail(give, verdict_with(major), LEX).actions == []


def test_generic_class_is_dropped_from_a_specific_agent_block():
    out = AgentOutput(role="safety", summary="s", confidence=0.9,
                      safety_blocks=[{"concepts": ["surgery", "liver_resection"], "severity": "major", "reason": "r"}])
    blocks = blocks_from_agent(out, [], LEX)
    assert blocks[0].concepts == ["liver_resection"]


def test_release_review_additions_do_not_need_a_second_review(tmp_path):
    base = AppConfig.load("config.toml")
    base.retrieval.enabled = False
    scenario = MockScenario(
        safety_actions=[{"action": "Start R-CHOP every 21 days for 6 cycles", "intent": "give"}, {"action": "Monitor CBC before each cycle", "intent": "monitor"}],
        release_required=[{"action": "Check echocardiogram (LVEF) before the first doxorubicin dose", "intent": "test", "priority": 1}],
    )
    engine, server = system(adaptive_config(base, tmp_path, release_review="always"), tmp_path, scenario)
    outcome = asyncio.run(engine.run_case(lymphoma_case(case_id="mock-derived")))
    events = AuditLog.load(outcome.audit_path)
    assert server.calls_by_role["safety_release"] == 1
    assert any("echocardiogram" in a.text.lower() for a in outcome.plan)
    final = [e["payload"] for e in events if e["kind"] == "safety_verdict"][-1]
    assert final["derived_from"] and final["plan_hash"] == outcome.plan_hash == plan_hash(outcome.plan)
    assert outcome.plan_hash == outcome.verdict_plan_hash  # I1 still holds on the derived verdict.


def test_tier_escalation_remedies_are_skipped_when_tier2_only(tmp_path):
    base = AppConfig.load("config.toml")
    base.retrieval.enabled = False
    engine, _ = system(adaptive_config(base, tmp_path), tmp_path, MockScenario(support_verdict="unsupported"))
    outcome = asyncio.run(engine.run_case(lymphoma_case(case_id="mock-skip")))
    events = AuditLog.load(outcome.audit_path)
    remedies = [e["payload"]["remedy"] for e in events if e["kind"] == "remediation"]
    assert "rerun_safety_tier2" not in remedies and "escalate_model" not in remedies
    assert any(e["kind"] == "remediation_skipped" for e in events)
