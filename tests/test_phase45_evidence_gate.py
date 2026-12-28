"""Phases 4 and 5: sufficiency-driven retrieval and the ledger (A7); gate, remediation and calibration (A9, A10)."""
import asyncio

import numpy as np
import pytest

from evomdt.config import AppConfig, EvidenceConfig
from evomdt.orchestration.audit import AuditLog
from evomdt.orchestration.calibration import (
    clopper_pearson_upper,
    expected_calibration_error,
    fit_calibrator,
    select_threshold,
)
from evomdt.orchestration.evidence import EvidenceEngine, EvidenceLedger, evidence_coverage, mmr_select
from evomdt.orchestration.lexicon import Lexicon
from evomdt.orchestration.mock_backend import MockScenario
from evomdt.orchestration.remediation import FAIL_PRIORITY, REMEDY, next_remedy
from evomdt.orchestration.safety import normalize_action
from evomdt.orchestration.schemas import EvidenceNeed

from .adaptive_fixtures import adaptive_config, lymphoma_case, make_kb, system

LEX = Lexicon.load("data/rules/lexicon.json")


@pytest.fixture
def base(tmp_path):
    config = AppConfig.load("config.toml")
    config.retrieval.enabled = False
    return config


def engine(tmp_path, cfg=None):
    ledger = EvidenceLedger()
    return EvidenceEngine(make_kb(tmp_path), cfg or EvidenceConfig(), ledger, AuditLog(), cancer="lymphoma", lexicon=LEX), ledger


NEEDS = [
    EvidenceNeed(need_id="tx", role="treatment", description="d", query="first-line DLBCL", source_types=["guideline"], critical=True),
    EvidenceNeed(need_id="sf", role="safety", description="d", query="rituximab warnings", source_types=["drug_label"], critical=True),
]


# --- A7 ------------------------------------------------------------------------------------------------------


def test_sufficient_first_round_does_not_retrieve_again(tmp_path):
    ev, _ = engine(tmp_path)
    state = ev.sufficiency_loop(NEEDS, "low", target=0.6)
    assert state.coverage == 1.0 and ev.round == 1


def test_coverage_uses_raw_cosine_and_tau(tmp_path):
    strict, _ = engine(tmp_path, EvidenceConfig(tau=0.99, max_rounds=3))
    state = strict.sufficiency_loop(NEEDS, "low", target=0.6)
    assert state.coverage == 0.0 and strict.round > 1  # Uncovered needs were deepened, then stopped.


def test_deleting_a_source_class_lowers_coverage(tmp_path):
    ev, _ = engine(tmp_path)
    full = ev.sufficiency_loop(NEEDS, "low", target=0.6).coverage
    ev.kb.disable(source_types={"drug_label"})
    reduced = ev.sufficiency_loop(NEEDS, "low", target=0.6).coverage
    assert reduced < full


def test_ledger_records_rendered_characters_and_consumers(tmp_path):
    ev, ledger = engine(tmp_path)
    ev.sufficiency_loop(NEEDS, "low", target=0.6)
    some = next(iter(ledger.ids))
    ledger.render([some], "treatment", max_chars=40)
    record = next(r for r in ledger.records if r.evidence_id == some)
    assert record.rendered_chars == 40 and "treatment" in record.consumers and record.dense_cosine is not None


def test_mmr_prefers_diverse_atoms(tmp_path):
    kb = make_kb(tmp_path)
    hits = kb.search("lymphoma", top_k=7)
    picked = mmr_select(kb, hits, 3, 0.5)
    vectors = np.array([kb.vector(h.evidence_id) for h in picked])
    assert len({h.evidence_id for h in picked}) == 3 and float((vectors @ vectors.T)[np.triu_indices(3, 1)].max()) < 0.999


def test_a_citation_alone_is_not_support():
    ledger = EvidenceLedger()
    action = normalize_action({"action": "Start R-CHOP", "citations": [{"evidence_id": "E1"}], "priority": 1}, LEX, action_id="a0")
    coverage, uncovered, _ = evidence_coverage([action], ledger)
    assert coverage == 0.0 and uncovered == 1


def test_evidence_deletion_end_to_end_triggers_a_remedy_and_never_fabricates(base, tmp_path):
    config = adaptive_config(base, tmp_path)
    eng, server = system(config, tmp_path, MockScenario(support_verdict="unsupported"))
    eng.knowledge_base.disable(source_types={"guideline", "drug_label", "literature"})
    outcome = asyncio.run(eng.run_case(lymphoma_case()))
    events = AuditLog.load(outcome.audit_path)
    assert outcome.status == "HUMAN_REVIEW"
    assert outcome.citations == []
    gates = [e["payload"] for e in events if e["kind"] == "gate"]
    assert "evidence" in gates[0]["failed"]


# --- A9/A10 ------------------------------------------------------------------------------------------------------


def test_ladder_order_and_termination():
    used: set[str] = set()
    sequence = []
    for round_no in range(1, 20):
        step = next_remedy(["confidence", "safety", "evidence"], used, round_no, max_rounds=20)
        sequence.append(step)
        if step in {"human_review", "release"}:
            break
        used.add(step)
    assert sequence[:2] == REMEDY["safety"] and sequence[-1] == "human_review"
    assert next_remedy(["safety"], set(), 2, max_rounds=2) == "human_review"
    assert next_remedy([], set(), 1, 2) == "release"
    assert FAIL_PRIORITY[0] == "safety"


def test_replace_blocked_action_remedy_produces_a_reviewed_releasable_plan(base, tmp_path):
    config = adaptive_config(base, tmp_path)
    config.orchestration.max_rounds = 3
    scenario = MockScenario(
        safety_blocks=[{"concepts": ["rituximab"], "severity": "major", "reason": "CD20-negative disease"}],
        replacement_plan=[{"action": "Start CHOP every 21 days for 6 cycles", "intent": "give", "concepts": ["CHOP"], "priority": 1},
                          {"action": "Monitor CBC before each CHOP cycle", "intent": "monitor", "priority": 2}],
        monitoring_actions=[{"action": "Monitor CBC and LFTs before each CHOP cycle", "intent": "monitor"}],
    )
    eng, server = system(config, tmp_path, scenario)
    outcome = asyncio.run(eng.run_case(lymphoma_case()))
    events = AuditLog.load(outcome.audit_path)
    remedies = [e["payload"]["remedy"] for e in events if e["kind"] == "remediation"]
    # Tier 2 only: the escalation remedy "rerun Safety on Tier 2" is skipped, so replacement comes first.
    assert remedies[0] == "replace_blocked_action"
    assert server.calls_by_role["treatment"] == 2
    assert not any("rituximab" in a.concepts for a in outcome.plan if a.blockable)
    verdicts = [e["payload"] for e in events if e["kind"] == "safety_verdict"]
    assert len(verdicts) >= 2  # Initial review and review of the replacement plan (reused at release if unchanged).
    assert verdicts[-1]["plan_hash"] == outcome.verdict_plan_hash


def test_reconsult_change_without_new_evidence_is_not_counted(base, tmp_path):
    config = adaptive_config(base, tmp_path)
    scenario = MockScenario(monitoring_actions=[{"action": "Avoid rituximab", "intent": "avoid"}, {"action": "Monitor CBC each cycle", "intent": "monitor"}], cite_evidence=False)
    eng, server = system(config, tmp_path, scenario)
    outcome = asyncio.run(eng.run_case(lymphoma_case()))
    events = AuditLog.load(outcome.audit_path)
    assert any(e["kind"] == "gate" and e["payload"]["polarity_conflict"] for e in events)
    assert any(e["kind"] == "reconsult_unexplained" for e in events)
    assert outcome.status == "HUMAN_REVIEW"


# --- Calibration --------------------------------------------------------------------------------------------------


def test_logistic_calibrator_learns_direction_and_round_trips(tmp_path):
    rng = np.random.default_rng(7)
    rows, labels = [], []
    for _ in range(300):
        agreement = rng.uniform(0, 1)
        rows.append({"lowest_confidence": rng.uniform(0.6, 0.9), "confidence_spread": rng.uniform(0, 0.2), "agreement": agreement})
        labels.append(int(rng.uniform() < 0.2 + 0.6 * agreement))
    calibrator = fit_calibrator(rows, labels, fitted_on={"split": "synthetic"})
    high = calibrator.predict({"lowest_confidence": 0.8, "confidence_spread": 0.1, "agreement": 0.95})
    low = calibrator.predict({"lowest_confidence": 0.8, "confidence_spread": 0.1, "agreement": 0.05})
    assert high > low
    calibrator.save(tmp_path / "cal.json")
    from evomdt.orchestration.calibration import Calibrator

    assert Calibrator.load(tmp_path / "cal.json").predict(rows[0]) == calibrator.predict(rows[0])
    probabilities = [calibrator.predict(r) for r in rows]
    assert expected_calibration_error(probabilities, labels) < 0.1


def test_clopper_pearson_matches_the_blueprint_examples():
    assert clopper_pearson_upper(0, 200, 0.05) == pytest.approx(0.0149, abs=1e-3)
    assert clopper_pearson_upper(14, 59, 0.05) == pytest.approx(0.346, abs=0.01)


def test_threshold_selection_returns_none_when_nothing_is_certified():
    scores = list(np.linspace(0, 1, 59))
    bad = [1 if i % 4 == 0 else 0 for i in range(59)]
    result = select_threshold(scores, bad, grid=[0.9, 0.7, 0.5, 0.3], risk_target=0.05)
    assert result["threshold"] is None and result["path"]
    small = select_threshold(scores, [0] * 59, grid=[0.9, 0.7, 0.5, 0.3], risk_target=0.2)
    assert small["threshold"] is None  # Six released cases with zero errors still cannot certify 20%.
    many = list(np.linspace(0, 1, 600))
    easy = select_threshold(many, [0] * 600, grid=[0.9, 0.7, 0.5, 0.3], risk_target=0.2)
    assert easy["threshold"] == 0.3
