"""Modules 1-6 completion: Coordinator picks actions by ID (D36), lexical evidence check, short release review (D37)."""
import asyncio

import pytest

from evomdt.config import AppConfig
from evomdt.orchestration.audit import AuditLog, plan_hash
from evomdt.orchestration.handoff import resolve_selection
from evomdt.orchestration.lexicon import Lexicon
from evomdt.orchestration.mock_backend import MockScenario
from evomdt.orchestration.safety import normalize_actions

from .adaptive_fixtures import adaptive_config, lymphoma_case, system
from .test_pre_experiment_fixes import CBC, RCHOP, arm_config, review_event

LEX = Lexicon.load("data/rules/lexicon.json")
PLAN = normalize_actions([RCHOP, CBC], LEX, prefix="t1_")


@pytest.fixture
def config(tmp_path):
    base = AppConfig.load("config.toml")
    base.retrieval.enabled = False
    base.runtime.artifacts_dir = str(tmp_path / "artifacts")
    return adaptive_config(base, tmp_path, coordinator_plan="select", release_review="if_changed")


def run(config, tmp_path, **scenario):
    engine, server = system(config, tmp_path, MockScenario(**{"safety_actions": [RCHOP, CBC], **scenario}))
    outcome = asyncio.run(engine.run_case(lymphoma_case()))
    return outcome, server, AuditLog.load(outcome.audit_path)


def test_selected_actions_are_exact_copies_and_extra_wording_is_ignored():
    result = resolve_selection({"selected_action_ids": ["t1_1", {"action_id": "t1_0", "action": "Start R-CHOP for 8 cycles"}, "t1_1"]}, PLAN, LEX)
    assert plan_hash(result.actions) == plan_hash(PLAN) and result.selected == ["t1_1", "t1_0"]
    assert result.actions[0] is not PLAN[1]


def test_unknown_ids_select_nothing_and_new_actions_never_look_reviewed():
    result = resolve_selection({"selected_action_ids": ["t1_0", "t9_9"], "new_actions": [
        {"action": "Start lenalidomide maintenance", "intent": "monitor", "concepts": "lenalidomide", "priority": "high", "citations": ["E1"]}, {"action": ""}, None]}, PLAN, LEX)
    assert result.unknown_ids == ["t9_9"] and result.omitted == ["t1_1"]
    new = [a for a in result.actions if a.origin == "coordinator"]
    assert "Start lenalidomide maintenance" in [a.text for a in new]
    assert next(a for a in new if "lenalidomide" in a.text).intent == "give"  # The mislabel is still caught.
    assert not resolve_selection({"selected_action_ids": "t1_0"}, PLAN, LEX).actions and not resolve_selection([], PLAN, LEX).actions


def test_selection_skips_the_release_review_with_an_exact_verdict(config, tmp_path):
    outcome, server, events = run(config, tmp_path)
    assert outcome.status == "RELEASED" and "safety_release" not in server.calls_by_role
    assert outcome.plan_hash == outcome.verdict_plan_hash == plan_hash(outcome.plan)
    assert any(e["kind"] == "plan_selection" and e["payload"]["selected"] for e in events)


@pytest.mark.parametrize("mutation", ["reword", "add_blocked:Add bleomycin from cycle 3"])
def test_new_treatment_content_is_still_reviewed(config, tmp_path, mutation):
    _, server, events = run(config, tmp_path, coordinator_mutation=mutation)
    assert server.calls_by_role["safety_release"] >= 1 and review_event(events)["changes"]


def test_a_selected_action_that_safety_blocked_never_reaches_the_final_plan(config, tmp_path):
    block = {"action_ids": ["t1_0"], "concepts": [], "severity": "absolute", "reason": "unsafe"}
    outcome, _, _ = run(config, tmp_path, safety_blocks=[block], safety_blocks_on_replacement=[block])
    assert outcome.status != "RELEASED" and RCHOP["action"] not in [a.text for a in outcome.plan]


def test_release_review_sees_the_whole_plan_and_dossier_in_a_shorter_prompt(config, tmp_path):
    outcome, server, _ = run(config, tmp_path, coordinator_mutation="reword")
    size = {r["role"]: sum(len(m["content"]) for m in r["messages"]) for r in server.requests}
    prompt = next(r["messages"][-1]["content"] for r in server.requests if r["role"] == "safety_release")
    assert all(a.text in prompt for a in outcome.plan if a.origin != "rule_required")
    assert "Diffuse large B-cell lymphoma" in prompt and size["safety_release"] < size["safety"]


def test_lexical_check_makes_no_llm_call_and_the_budget_cannot_refuse_it(config, tmp_path):
    assert config.evidence.support_check == "lexical"
    config.evidence.tau = 0.999  # Nothing is on topic, so the evidence remedy must run.
    _, server, events = run(config, tmp_path)
    assert "support_check" not in server.calls_by_role
    assert any(e["kind"] == "remediation" and e["payload"]["remedy"] == "targeted_retrieval" and e["payload"]["applied"] for e in events)
    assert all(j["method"] == "lexical" for e in events if e["kind"] == "support_check" for j in e["payload"]["judgements"])


def test_arms_and_ablations_stay_distinct(tmp_path):
    base = AppConfig.load("config.toml")
    get = lambda arm, ablation=None: arm_config(base, arm, ablation, tmp_path)  # noqa: E731
    main = get("Adaptive-L")
    assert (main.orchestration.coordinator_plan, main.evidence.support_check, main.evidence.plan_gap) == ("select", "lexical", True)
    assert get("B2-L").orchestration.coordinator_plan == "rewrite"
    assert get("Adaptive-L", "free_coordinator").orchestration.coordinator_plan == "rewrite"
    assert get("Adaptive-L", "llm_support").evidence.support_check == "llm"
    assert get("Adaptive-L", "no_plan_gap").evidence.plan_gap is False


def test_runner_refuses_to_mix_results_from_other_settings(tmp_path):
    import json

    from run_adaptive_eval import stale_outcomes

    for name, value in (("same", "h1"), ("old", "h0")):
        audit = tmp_path / f"{name}.jsonl"
        audit.write_text(json.dumps({"payload": {"config_hash": value}}) + "\n", encoding="utf-8")
        (tmp_path / f"{name}.json").write_text(json.dumps({"kind": "adaptive", "audit_path": str(audit)}), encoding="utf-8")
    (tmp_path / "failures.json").write_text("{}", encoding="utf-8")
    assert stale_outcomes(tmp_path, "h1") == ["old"]


def test_tau_fit_reads_excel_labels_and_rejects_typos(monkeypatch, tmp_path):
    import csv
    import json

    import annotation_sheets as sheets

    monkeypatch.setattr(sheets, "TAU_SHEET", tmp_path / "tau.csv")
    monkeypatch.setattr(sheets, "ROOT", tmp_path)
    (tmp_path / "results" / "adaptive").mkdir(parents=True)

    def fill(labels):
        with sheets.TAU_SHEET.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            writer.writerow(["pair_id", "dense_cosine", "label", "labeller"])
            writer.writerows([[f"p{i}", 0.4 + i / 100, label, "x"] for i, label in enumerate(labels)])

    fill(["Not relevant"] * 20 + ["Relevant "] * 20)
    assert sheets.tau_fit(None) == 0
    assert json.loads((tmp_path / "results" / "adaptive" / "tau_fit.json").read_text())["tau"] == 0.6
    fill(["relevnt"] + ["relevant"] * 39)
    assert sheets.tau_fit(None) == 1
