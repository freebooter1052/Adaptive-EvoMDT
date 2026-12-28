"""Blueprint Section 5.5: the twelve invariants, end to end on the adaptive engine with a mock backend.

No network and no API cost. Each test names the invariant it checks. Passing these shows the code enforces
the properties on these traces; it does not validate the method clinically.
"""
import asyncio
import hashlib
import json
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from evomdt.config import AppConfig, LLMConfig
from evomdt.evolution import apply_feedback, initial_state
from evomdt.models import EvaluationResult, PatientContext
from evomdt.orchestration.audit import AuditLog, plan_hash
from evomdt.orchestration.mock_backend import MockScenario
from evomdt.orchestration.remediation import max_llm_calls
from evomdt.orchestration.scoring import RiskRatchet, score_case
from evomdt.orchestration.schemas import PROTECTIVE_INTENTS, RISK_ORDER, RoutingScore

from .adaptive_fixtures import adaptive_config, lymphoma_case, system

HODGKIN_PLAN = [
    {"action": "Start A+AVD (brentuximab vedotin, doxorubicin, vinblastine, dacarbazine) for 6 cycles", "intent": "give", "concepts": ["A+AVD"], "priority": 1},
    {"action": "Monitor pulmonary function and neuropathy before each cycle", "intent": "monitor", "priority": 2},
]


@pytest.fixture
def base(tmp_path):
    config = AppConfig.load("config.toml")
    config.retrieval.enabled = False
    config.runtime.artifacts_dir = str(tmp_path / "artifacts")
    return config


def run(config, tmp_path, scenario=None, case=None, **kw):
    engine, server = system(config, tmp_path, scenario, **kw)
    outcome = asyncio.run(engine.run_case(case or lymphoma_case()))
    events = AuditLog.load(outcome.audit_path)
    return outcome, server, events


def kinds(events, kind):
    return [e for e in events if e["kind"] == kind]


# --- I1 RELEASED implies a Safety verdict on the exact released plan hash ------------------------------


# Safety restating the plan actions it accepts, so the text agreement (Appendix A) has a partner in every role.
ENDORSING = [{"action": "Start R-CHOP every 21 days for 6 cycles", "intent": "give"}, {"action": "Monitor CBC before each cycle", "intent": "monitor"}]


def test_i1_released_plan_has_a_safety_verdict_on_its_exact_hash(base, tmp_path):
    outcome, _, events = run(adaptive_config(base, tmp_path), tmp_path, MockScenario(safety_actions=ENDORSING))
    assert outcome.status == "RELEASED"
    assert outcome.plan_hash == outcome.verdict_plan_hash == plan_hash(outcome.plan)
    reviewed = [e["payload"]["plan_hash"] for e in kinds(events, "safety_verdict") if e["payload"]["agent_reviewed"]]
    assert outcome.plan_hash in reviewed


# --- I3 Any change to a plan invalidates its verdict -----------------------------------------------------


def test_i3_coordinator_rewording_forces_a_fresh_release_review(base, tmp_path):
    outcome, server, events = run(adaptive_config(base, tmp_path), tmp_path, MockScenario(coordinator_mutation="reword", safety_actions=ENDORSING))
    assert server.calls_by_role["safety_release"] >= 1
    barrier3 = [e for e in kinds(events, "safety_verdict") if e["payload"]["barrier"] == 3]
    assert barrier3 and barrier3[-1]["payload"]["plan_hash"] == outcome.plan_hash
    assert outcome.status == "RELEASED"


def test_i3_blocked_concept_reintroduced_by_coordinator_never_reaches_release(base, tmp_path):
    scenario = MockScenario(treatment_plan=HODGKIN_PLAN, monitoring_actions=[{"action": "Monitor PFTs before each A+AVD cycle", "intent": "monitor"}],
                            coordinator_mutation="add_blocked:Add bleomycin from cycle 3")
    case = lymphoma_case(case_id="mock-hl-1", pathology_summary="Classical Hodgkin lymphoma, CD30 positive", biomarkers=[{"name": "CD30", "value": "positive"}])
    outcome, _, events = run(adaptive_config(base, tmp_path), tmp_path, scenario, case)
    assert not any("bleomycin" in a.concepts and a.blockable for a in outcome.plan)
    removed = [r for e in kinds(events, "guardrail") for r in e["payload"]["removed"]]
    assert any("bleomycin" in r["action"].lower() for r in removed)
    if outcome.status == "RELEASED":
        assert outcome.plan_hash == outcome.verdict_plan_hash


# --- I4 Protective intents are never removed ------------------------------------------------------------


def test_i4_coordinator_dropping_protective_items_gets_them_back(base, tmp_path):
    outcome, _, events = run(adaptive_config(base, tmp_path), tmp_path, MockScenario(coordinator_mutation="drop_protective"))
    assert any("hbv" in a.text.lower() and a.intent in PROTECTIVE_INTENTS for a in outcome.plan)
    added = [t for e in kinds(events, "guardrail") for t in e["payload"]["added"]]
    assert added


def test_i4_safety_block_on_a_protective_action_is_ignored(base, tmp_path):
    scenario = MockScenario(safety_blocks=[{"action_ids": ["t1_1"], "concepts": [], "severity": "absolute", "reason": "x"}])
    outcome, _, _ = run(adaptive_config(base, tmp_path), tmp_path, scenario)
    assert any(a.intent == "monitor" for a in outcome.plan)


# --- I5 Red flag takes the Full pathway; risk never falls ----------------------------------------------


@pytest.mark.parametrize("summary", ["She is pregnant at 14 weeks.", "Spinal cord compression at T10.", "Known anaphylaxis to penicillin.", "Kidney transplant recipient on tacrolimus."])
def test_i5_red_flags_force_full_pathway_and_high_risk(base, tmp_path, summary):
    case = lymphoma_case(patient_context=PatientContext(age=50, performance_status="ECOG 1", summary=summary))
    outcome, _, events = run(adaptive_config(base, tmp_path), tmp_path, case=case)
    score = kinds(events, "score")[0]["payload"]
    assert score["pathway"] == "full" and score["level"] == "high" and score["red_flags"]
    assert "diagnostic" in outcome.team.selected


def test_i5_negated_red_flag_does_not_fire(base, tmp_path):
    case = lymphoma_case(patient_context=PatientContext(age=50, performance_status="ECOG 1", summary="Not pregnant. No cord compression."))
    _, _, events = run(adaptive_config(base, tmp_path), tmp_path, case=case)
    assert kinds(events, "score")[0]["payload"]["red_flags"] == []


@settings(max_examples=200, deadline=None)
@given(steps=st.lists(st.tuples(st.integers(0, 2), st.integers(0, 3), st.booleans(), st.booleans()), max_size=8),
       start=st.sampled_from(["low", "medium", "high"]))
def test_i5_risk_level_and_pathway_never_decrease(steps, start):
    ratchet = RiskRatchet(RoutingScore(complexity=0, risk=0, uncertainty=0, level=start, pathway="light"))
    levels = [RISK_ORDER[ratchet.level]]
    for absolute, major, polarity, low in steps:
        ratchet.after_execution(absolute_blocks=absolute, major_alerts=major, polarity_conflict=polarity, low_confidence=low)
        ratchet.raise_to("low", "light", "attempted downgrade")
        levels.append(RISK_ORDER[ratchet.level])
    assert levels == sorted(levels)


# --- I6 Fallback output is never RELEASED ---------------------------------------------------------------


def test_i6_coordinator_failure_falls_back_to_human_review(base, tmp_path):
    outcome, server, events = run(adaptive_config(base, tmp_path), tmp_path, MockScenario(coordinator_mutation="fail"))
    assert outcome.status == "HUMAN_REVIEW" and outcome.fallback_used
    # The lenient normalizer turns the malformed reply into an empty plan, which the engine treats as a failure.
    assert kinds(events, "fallback") and server.calls_by_role["coordinator"] >= 1
    assert "safety_release" not in server.calls_by_role


# --- I7 Conjunctive gate; thresholds rise with risk ------------------------------------------------------


def test_i7_each_condition_alone_blocks_release(base, tmp_path):
    from evomdt.orchestration.gate import GateInput, evaluate_gate

    t = base.gate.for_level("medium")
    good = dict(risk="medium", calibrated_confidence=0.99, agreement=1.0, polarity_conflict=False, evidence_coverage=1.0,
                uncovered_critical_actions=0, safety_plan_hash="h", current_plan_hash="h", unresolved_blocks=0)
    assert evaluate_gate(GateInput(**good), t) == []
    for change, condition in [({"calibrated_confidence": 0.1}, "confidence"), ({"agreement": 0.0}, "agreement"),
                              ({"polarity_conflict": True}, "agreement"), ({"evidence_coverage": 0.0}, "evidence"),
                              ({"uncovered_critical_actions": 1}, "evidence"), ({"current_plan_hash": "other"}, "safety"),
                              ({"unresolved_blocks": 1}, "safety"), ({"safety_complete": False}, "safety")]:
        assert evaluate_gate(GateInput(**{**good, **change}), t) == [condition]
    levels = [base.gate.for_level(level) for level in ("low", "medium", "high")]
    for name in ("confidence", "agreement", "evidence"):
        values = [getattr(level, name) for level in levels]
        assert values == sorted(values)


@pytest.mark.parametrize("method", ["llm", "lexical"])
def test_i7_high_confidence_cannot_offset_missing_evidence(base, tmp_path, method):
    base.evidence.support_check = method
    base.evidence.tau = 0.55 if method == "llm" else 0.999  # Lexical: no text is on topic.
    scenario = MockScenario(confidence={r: 0.99 for r in ("diagnostic", "treatment", "safety", "monitoring")}, support_verdict="unsupported")
    outcome, _, events = run(adaptive_config(base, tmp_path), tmp_path, scenario)
    assert outcome.status == "HUMAN_REVIEW"
    assert all("evidence" in g["payload"]["failed"] for g in kinds(events, "gate"))


# --- I8 Every released citation resolves to the evidence ledger -------------------------------------------


def test_i8_fabricated_evidence_ids_never_reach_the_released_plan(base, tmp_path):
    plan = [dict(DEFAULT, citations=[{"evidence_id": "Efabricated"}, {"evidence_id": "E00000001"}]) for DEFAULT in
            [{"action": "Start R-CHOP every 21 days for 6 cycles", "intent": "give", "priority": 1}, {"action": "Monitor CBC before each cycle", "intent": "monitor", "priority": 2}]]
    outcome, _, events = run(adaptive_config(base, tmp_path), tmp_path, MockScenario(treatment_plan=plan))
    assert "Efabricated" not in outcome.citations
    treatment_out = next(e for e in kinds(events, "agent_output") if e["payload"]["role"] == "treatment")
    assert treatment_out["payload"]["dropped_citations"] >= 1
    assert set(outcome.citations) <= {a[0] for a in __import__("tests.adaptive_fixtures", fromlist=["ATOMS"]).ATOMS}


# --- I9 Every LLM attempt, including failures, appears in the audit log with tokens ---------------------


def test_i9_audit_attempts_reconcile_with_the_provider_counter(base, tmp_path):
    scenario = MockScenario(failures={"treatment": ["429", "timeout", "ok"], "monitoring": ["parse", "ok"], "coordinator": ["truncate", "ok"]})
    outcome, server, events = run(adaptive_config(base, tmp_path), tmp_path, scenario)
    attempts = kinds(events, "llm_attempt")
    assert len(attempts) == len(server.requests)
    statuses = [a["payload"]["status"] for a in attempts]
    assert {"rate_limited", "timeout", "parse_error", "truncated"} <= set(statuses)
    reported = sum((a["payload"]["total_tokens"] or 0) for a in attempts)
    timeout_prompt = sum(1 for a in attempts if a["payload"]["status"] == "timeout")
    assert reported <= server.billed_tokens and timeout_prompt == 1
    assert outcome.total_tokens == sum(a["payload"]["charged_tokens"] for a in attempts)
    assert AuditLog.verify_events(events)


# --- I10 Exactly one status, in bounded rounds ------------------------------------------------------------


SCENARIOS = st.builds(
    MockScenario,
    coordinator_mutation=st.sampled_from([None, "reword", "drop_protective", "fail", "add_blocked:Add bleomycin"]),
    support_verdict=st.sampled_from(["supported", "partial", "unsupported"]),
    safety_blocks=st.sampled_from([[], [{"concepts": ["rituximab"], "severity": "major", "reason": "CD20 negative"}]]),
    chaos=st.sampled_from([0.0, 0.2, 0.4]),
)


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(scenario=SCENARIOS, budget=st.sampled_from([2_000, 30_000, 60_000, 200_000]), seed=st.integers(0, 1000))
def test_i10_every_run_ends_with_one_status_within_the_call_bound(base, tmp_path, scenario, budget, seed):
    config = adaptive_config(base, tmp_path)
    config.budget.tokens_per_case = budget
    engine, server = system(config, tmp_path, scenario, seed=seed)
    outcome = asyncio.run(engine.run_case(lymphoma_case()))
    assert outcome.status in {"RELEASED", "HUMAN_REVIEW", "DEFERRED"}
    events = AuditLog.load(outcome.audit_path)
    assert len(kinds(events, "release")) == 1 and AuditLog.verify_events(events)
    initial = sum(1 for t in kinds(events, "plan_dag")[0]["payload"]["tasks"] if t["kind"] == "llm")
    assert outcome.llm_calls <= max_llm_calls(initial)
    if outcome.status == "RELEASED":  # I1, I6 and I8 hold on every generated trace.
        assert outcome.plan_hash == outcome.verdict_plan_hash and not outcome.fallback_used


# --- I2 Resource limits never drop a mandatory task ---------------------------------------------------------


def test_i2_budget_below_the_mandatory_reserve_defers_before_spending(base, tmp_path):
    config = adaptive_config(base, tmp_path)
    config.budget.tokens_per_case = 1_000
    outcome, server, events = run(config, tmp_path)
    assert outcome.status == "DEFERRED" and server.requests == [] and kinds(events, "defer")


def test_i2_tight_budget_drops_optional_monitoring_and_says_so(base, tmp_path):
    config = adaptive_config(base, tmp_path)
    dag_reserve = 0
    probe, _ = system(config, tmp_path)
    from evomdt.orchestration.dag import build_plan_dag
    from evomdt.orchestration.profiling import build_profile
    from evomdt.orchestration.selection import select_team

    profile = build_profile(lymphoma_case(), probe.lexicon, probe.red_flags)
    team = select_team(profile, score_case(profile, config.scoring))
    dag = build_plan_dag(team, config.budget, support_check_llm=True)
    dag_reserve = sum(t.cap for t in dag.mandatory)
    config.budget.tokens_per_case = dag_reserve + 500  # Covers the mandatory path, not Monitoring.
    # Treatment uses most of its cap, so its released reservation cannot fund Monitoring afterwards.
    heavy = MockScenario(completion_tokens={"treatment": config.budget.max_tokens["treatment"] - 100})
    outcome, server, events = run(config, tmp_path, heavy)
    assert "monitoring" not in server.calls_by_role
    assert any("monitoring did not run" in r for r in outcome.reasons)
    assert outcome.status in {"HUMAN_REVIEW", "DEFERRED"}
    assert server.calls_by_role.get("safety", 0) >= 1 or outcome.status == "DEFERRED"


def test_i2_deadline_expiry_defers(base, tmp_path):
    config = adaptive_config(base, tmp_path)
    config.budget.deadline_seconds = 0.05
    outcome, _, _ = run(config, tmp_path, MockScenario(latency=0.2))
    assert outcome.status == "DEFERRED" and "deadline" in " ".join(outcome.reasons)


def test_i2_mandatory_safety_failure_defers_never_skips(base, tmp_path):
    outcome, server, _ = run(adaptive_config(base, tmp_path), tmp_path, MockScenario(failures={"safety": ["error", "error", "error"]}))
    assert outcome.status == "DEFERRED" and server.calls_by_role["safety"] == 3
    assert "coordinator" not in server.calls_by_role


# --- I11 Privacy mode: no raw dossier text reaches Tier 2 -----------------------------------------------------


CANARY = "CANARY-7f3a free text that must stay local"


def test_i11_canary_in_free_text_never_reaches_tier2(base, tmp_path):
    case = lymphoma_case(patient_context=PatientContext(age=58, performance_status="ECOG 1", summary=f"58-year-old man. {CANARY}."),
                         pathology_summary=f"DLBCL CD20 positive {CANARY}", comorbidities=[f"hypertension {CANARY}"])
    private = adaptive_config(base, tmp_path, privacy_mode=True)
    outcome, server, events = run(private, tmp_path, case=case)
    payloads = "\n".join(m["content"] for r in server.requests for m in r["messages"])
    assert CANARY not in payloads and server.requests
    assert all(e["payload"]["raw_text_excluded"] for e in kinds(events, "egress"))
    open_config = adaptive_config(base, tmp_path / "open")
    _, server_open, _ = run(open_config, tmp_path / "open", case=case)
    assert CANARY in "\n".join(m["content"] for r in server_open.requests for m in r["messages"])  # The scan can detect it.


def test_i11_gateway_refuses_a_leaking_hosted_payload(base, tmp_path):
    from evomdt.llm import ChatMessage
    from evomdt.orchestration.gateway import LLMGateway, PrivacyViolation
    from evomdt.orchestration.scheduler import BudgetLedger

    config = adaptive_config(base, tmp_path, privacy_mode=True)
    gateway = LLMGateway(config, lambda key: None, AuditLog(), BudgetLedger(remaining=10), forbidden_texts=[CANARY])
    with pytest.raises(PrivacyViolation):
        gateway.check_privacy(config.tier2_key, [ChatMessage(role="user", content=f"x {CANARY} y")])


# --- I12 Evolution cannot change rules, thresholds or Safety's weight -------------------------------------------


def _sha(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_i12_evolution_cannot_touch_safety_weight_rules_or_thresholds(base, tmp_path):
    config = adaptive_config(base, tmp_path)
    before = (_sha(config.rules.rules_path), config.gate.model_dump_json())
    state = initial_state(config)
    for _ in range(20):
        state = apply_feedback(config, state, EvaluationResult(feedback_tags=["safety_gap", "treatment_gap", "completeness_gap"], summary="s"))
    assert state.role_weights["safety"] == config.agents.roles["safety"].weight
    assert state.role_weights["treatment"] > config.agents.roles["treatment"].weight
    assert (_sha(config.rules.rules_path), config.gate.model_dump_json()) == before
    config.evolution.frozen = True
    frozen = apply_feedback(config, state, EvaluationResult(feedback_tags=["treatment_gap"], summary="s"))
    assert frozen.model_dump() == state.model_dump()


def test_i12_bidirectional_rule_decays_weights_that_are_not_named(base, tmp_path):
    config = adaptive_config(base, tmp_path)
    config.evolution.update_rule = "bidirectional"
    state = initial_state(config)
    state.role_weights["monitoring"] = 1.15
    state = apply_feedback(config, state, EvaluationResult(feedback_tags=["treatment_gap"], summary="s"))
    assert 1.0 < state.role_weights["monitoring"] < 1.15


# --- Model escalation and routing ------------------------------------------------------------------------------


def test_cascade_routes_low_risk_monitoring_to_tier1_and_never_downgrades_safety(base, tmp_path):
    config = adaptive_config(base, tmp_path, cascade=True, tier1="local/tier1")
    config.llm_registry["local/tier1"] = LLMConfig(api_key="ollama", base_url="http://localhost:11434/v1", model_name="local", tier=1, local=True)
    from evomdt.orchestration.resources import ResourceSample

    class Plenty:
        def sample(self):
            return ResourceSample(ram_free_mb=64000, vram_free_mb=8000)

    engine, server = system(config, tmp_path)
    engine.resource_monitor = Plenty()
    outcome = asyncio.run(engine.run_case(lymphoma_case()))
    events = AuditLog.load(outcome.audit_path)
    routes = {e["payload"]["role"]: e["payload"]["tier"] for e in kinds(events, "route")}
    assert routes["monitoring"] == 1 and routes["safety"] == 2 and routes["treatment"] == 2
    tier1_egress = [e for e in kinds(events, "egress") if e["payload"]["model_key"] == "local/tier1"]
    assert tier1_egress == []  # Local calls are not data egress.


def test_escalation_moves_a_role_to_tier2_once(base, tmp_path):
    from evomdt.orchestration.router import TierRouter

    config = adaptive_config(base, tmp_path, cascade=True, tier1="local/tier1")
    router = TierRouter(config)
    assert router.route("monitoring", "low").tier == 1
    assert router.escalate("monitoring") and router.route("monitoring", "low").tier == 2
    assert not router.escalate("monitoring") and not router.escalate("safety")
