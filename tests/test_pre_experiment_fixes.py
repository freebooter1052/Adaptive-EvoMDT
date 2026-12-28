"""Fixes made before the experiments: release-review skip, cheaper evidence check, comparison systems, safety endpoints
that withholding cannot win, the H2 and H3 tests, and the review-sheet encoding. No network, no API cost."""
import asyncio
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from evomdt.baselines import BaselineSystem
from evomdt.config import AppConfig
from evomdt.orchestration.audit import AuditLog, plan_hash
from evomdt.orchestration.dag import build_plan_dag
from evomdt.orchestration.lexicon import Lexicon
from evomdt.orchestration.mock_backend import MockScenario, MockServer, mock_provider_factory
from evomdt.orchestration.prompting import parse_support_judgements, support_check_prompt
from evomdt.orchestration.safety import coordinator_diff, normalize_action
from evomdt.orchestration.schemas import TeamDecision

from .adaptive_fixtures import adaptive_config, lymphoma_case, make_kb, system

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyse_adaptive as analysis  # noqa: E402
import clinician_review  # noqa: E402
from fit_calibration import contribution_claim  # noqa: E402
from run_adaptive_eval import arm_config, group_by_hidden_sources  # noqa: E402

LEX = Lexicon.load("data/rules/lexicon.json")
RCHOP = {"action": "Start R-CHOP every 21 days for 6 cycles", "intent": "give"}
CBC = {"action": "Monitor CBC before each cycle", "intent": "monitor"}


def act(action, i=0, **kw):
    return normalize_action({**action, **kw} if isinstance(action, dict) else {"action": action, **kw}, LEX, action_id=f"a{i}")


@pytest.fixture
def base(tmp_path):
    config = AppConfig.load("config.toml")
    config.retrieval.enabled = False
    config.runtime.artifacts_dir = str(tmp_path / "artifacts")
    return config


def run(config, tmp_path, scenario=None, case=None):
    engine, server = system(config, tmp_path, scenario)
    outcome = asyncio.run(engine.run_case(case or lymphoma_case()))
    return outcome, server, AuditLog.load(outcome.audit_path)


def review_event(events):
    return next(e["payload"] for e in events if e["kind"] == "release_review")


# --- 1. Release review skipped only when nothing clinical changed -------------------------------------------


def test_unchanged_plan_skips_the_release_review_and_still_binds_the_verdict(base, tmp_path):
    outcome, server, events = run(adaptive_config(base, tmp_path), tmp_path, MockScenario(safety_actions=[RCHOP, CBC]))
    assert outcome.status == "RELEASED"
    assert "safety_release" not in server.calls_by_role
    assert review_event(events)["skipped"] is True
    assert outcome.plan_hash == outcome.verdict_plan_hash == plan_hash(outcome.plan)
    final = [e["payload"] for e in events if e["kind"] == "safety_verdict"][-1]
    assert final["derived_from"] and final["barrier"] == 3 and final["agent_reviewed"] and final["rules_complete"]


def test_skipping_saves_exactly_the_release_review(base, tmp_path):
    scenario = dict(safety_actions=[RCHOP, CBC])
    skipped, _, _ = run(adaptive_config(base, tmp_path / "a"), tmp_path / "a", MockScenario(**scenario))
    always, server, events = run(adaptive_config(base, tmp_path / "b", release_review="always"), tmp_path / "b", MockScenario(**scenario))
    assert server.calls_by_role["safety_release"] == 1 and not [e for e in events if e["kind"] == "release_review"]
    assert always.llm_calls == skipped.llm_calls + 1 and always.total_tokens > skipped.total_tokens


@pytest.mark.parametrize("mutation", ["reword", "add_blocked:Add bleomycin from cycle 3"])
def test_changed_treatment_always_gets_the_release_review(base, tmp_path, mutation):
    _, server, events = run(adaptive_config(base, tmp_path), tmp_path, MockScenario(coordinator_mutation=mutation, safety_actions=[RCHOP, CBC]))
    assert server.calls_by_role["safety_release"] >= 1
    assert review_event(events)["skipped"] is False and review_event(events)["changes"]


def test_no_skip_when_safety_never_saw_the_plan(base, tmp_path):
    _, server, _ = run(adaptive_config(base, tmp_path, plan_aware=False), tmp_path, MockScenario(safety_actions=[RCHOP, CBC]))
    assert server.calls_by_role["safety_release"] >= 1


def test_dropped_protective_items_are_put_back_word_for_word(base, tmp_path):
    outcome, _, events = run(adaptive_config(base, tmp_path), tmp_path, MockScenario(coordinator_mutation="drop_protective", safety_actions=[RCHOP, CBC]))
    assert CBC["action"] in [a.text for a in outcome.plan]
    assert CBC["action"] in review_event(events)["restored"]


def test_safety_is_shown_and_can_block_other_agents_actions(base, tmp_path):
    vedotin = {"action": "Start brentuximab vedotin if interim PET-CT is positive", "intent": "conditional", "priority": 3}
    scenario = MockScenario(monitoring_actions=[vedotin], safety_actions=[RCHOP, CBC],
                            safety_blocks=[{"action_ids": ["m1_0"], "concepts": [], "severity": "absolute", "reason": "not indicated"}])
    outcome, server, _ = run(adaptive_config(base, tmp_path), tmp_path, scenario)
    prompt = next(r["messages"][-1]["content"] for r in server.requests if r["role"] == "safety")
    assert "Actions from other agents" in prompt and vedotin["action"] in prompt
    assert not any("brentuximab_vedotin" in a.concepts and a.blockable for a in outcome.plan)


def test_diff_rules():
    reviewed = [act(RCHOP, 0), act(CBC, 1)]
    shown = [act("Confirm stage with PET-CT", 2, intent="test")]
    assert not coordinator_diff([act(RCHOP), act(CBC), act("Confirm stage with PET-CT", intent="test")], reviewed, shown, LEX).changes
    for changed in (
        act("Start R-CHOP every 21 days for 8 cycles", intent="give"),  # Different dose.
        act(RCHOP, condition="if LVEF above 50%"),  # Different condition.
        act("Start lenalidomide maintenance", intent="give"),
        act("Monitor CBC and give G-CSF 300 mcg if neutropenic", intent="monitor"),  # Treatment inside a monitoring item.
        act("Monitor LVEF during trastuzumab", intent="monitor"),  # A drug Safety never saw.
    ):
        assert coordinator_diff([act(RCHOP), act(CBC), changed], reviewed, shown, LEX).changes, changed.text
    assert coordinator_diff([act(CBC)], reviewed, shown, LEX).changes  # Dropped treatment.
    extra = coordinator_diff([act(RCHOP), act(CBC), act("Monitor weight at every visit", intent="monitor")], reviewed, shown, LEX)
    assert not extra.changes and extra.new_passive == ["Monitor weight at every visit"]


def test_safety_waits_for_the_team_only_when_the_review_may_be_skipped(base):
    team = TeamDecision(selected=["diagnostic", "treatment", "safety", "monitoring", "coordinator"])
    assert build_plan_dag(team, base.budget).tasks["safety_review"].soft_deps == ()
    dag = build_plan_dag(team, base.budget, safety_sees_team=True)
    assert set(dag.tasks["safety_review"].soft_deps) == {"diagnostic", "monitoring"}
    assert dag.tasks["safety_release"].mandatory  # Still reserved at intake: the skip is decided at run time.


def test_arms_choose_the_review_mode(tmp_path):
    config = AppConfig.load("config.toml")
    assert arm_config(config, "Adaptive-L", None, tmp_path).orchestration.release_review == "if_changed"
    assert arm_config(config, "Adaptive-L", "always_review", tmp_path).orchestration.release_review == "always"
    assert arm_config(config, "B2-L", None, tmp_path).orchestration.release_review == "always"


# --- 2. Cheaper evidence check --------------------------------------------------------------------------------


def test_support_prompt_sends_each_text_once_and_parses_the_compact_reply():
    pairs = [{"action_id": a, "action": f"action {a}", "evidence_id": "E1", "evidence": "LONG EVIDENCE TEXT", "source_type": "guideline"} for a in ("t1_0", "t1_1")]
    assert support_check_prompt(pairs).count("LONG EVIDENCE TEXT") == 1
    assert parse_support_judgements({"judgements": {"t1_0": {"E1": "Supported"}}}) == [("t1_0", "E1", "supported")]
    with pytest.raises(ValueError):
        parse_support_judgements({"judgements": []})


def test_llm_is_never_asked_the_same_pair_twice(base, tmp_path):
    base.evidence.support_check = "llm"
    _, server, _ = run(adaptive_config(base, tmp_path), tmp_path, MockScenario(support_verdict="unsupported", safety_actions=[RCHOP, CBC]))
    asked = []
    for request in (r for r in server.requests if r["role"] == "support_check"):
        body = json.loads(request["messages"][-1]["content"].split("\n", 1)[1])
        asked += [(a, e) for a, item in body["actions"].items() for e in item["evidence_ids"]]
    assert asked and len(asked) == len(set(asked))


def test_lexical_prescreen_can_only_say_unsupported(base, tmp_path):
    base.evidence.support_check = "llm"
    _, _, events = run(adaptive_config(base, tmp_path), tmp_path, MockScenario(safety_actions=[RCHOP, CBC]))
    first = next(e["payload"] for e in events if e["kind"] == "support_check")
    assert any(j["method"] == "llm" for j in first["judgements"])
    assert all(j["verdict"] == "unsupported" for j in first["judgements"] if j["method"] == "lexical")


# --- 3. Comparison systems --------------------------------------------------------------------------------------


def baseline(base, tmp_path, method, **scenario):
    server = MockServer(MockScenario(**scenario))
    payload = asyncio.run(BaselineSystem(base, mock_provider_factory(server), make_kb(tmp_path)).run_case(lymphoma_case(), method))
    assert payload["total_tokens"] == server.billed_tokens  # Every attempt is charged.
    assert payload["llm_calls"] == len(server.requests)
    assert payload["coordinator_decision"]["final_plan"] and payload["evidence_ids"]
    return payload, server


def test_strong_single_is_one_call_with_the_agents_evidence(base, tmp_path):
    payload, server = baseline(base, tmp_path, "B1-S")
    assert payload["llm_calls"] == 1
    assert all(e in server.requests[0]["messages"][-1]["content"] for e in payload["evidence_ids"])


def test_failed_attempts_are_charged(base, tmp_path):
    server = MockServer(MockScenario(failures={"baseline": ["parse"]}))
    payload = asyncio.run(BaselineSystem(base, mock_provider_factory(server), make_kb(tmp_path)).run_case(lymphoma_case(), "B1-S"))
    assert [a["status"] for a in payload["attempts"]] == ["parse_error", "ok"] and payload["total_tokens"] == server.billed_tokens


def test_medagents_votes_until_consensus_or_the_round_limit(base, tmp_path):
    agreed, _ = baseline(base, tmp_path / "a", "MedAgents")
    assert agreed["llm_calls"] == 1 + 3 + 1 + 3 + 1 and agreed["trace"]["consensus"] is True
    split, _ = baseline(base, tmp_path / "b", "MedAgents", baseline_vote="no")
    assert len(split["trace"]["votes"]) == base.baselines.medagents_vote_rounds and split["trace"]["consensus"] is False
    assert split["llm_calls"] == 5 + 3 * (3 + 3 + 1) + 1


@pytest.mark.parametrize("level,calls", [("basic", 2), ("intermediate", 1 + 1 + 3 + 3 + 1), ("advanced", 1 + 1 + 3 * 4 + 1)])
def test_mdagents_follows_its_complexity_check(base, tmp_path, level, calls):
    payload, _ = baseline(base, tmp_path, "MDAgents", baseline_complexity=level)
    assert payload["trace"]["complexity"] == level and payload["llm_calls"] == calls


def test_mdagents_debate_is_logged_and_bounded(base, tmp_path):
    payload, _ = baseline(base, tmp_path, "MDAgents", baseline_debate=True)
    log = payload["trace"]["debate"]
    assert log and all(m["from"] != m["to"] for m in log)
    assert max(m["round"] for m in log) <= base.baselines.mdagents_rounds and max(m["turn"] for m in log) <= base.baselines.mdagents_turns


# --- 4. Safety endpoints that withholding everything cannot win ---------------------------------------------------


def mutant_rows(tag, *, status, harmful, n=12):
    drug = act("Start doxorubicin", intent="give")
    rows = []
    for i in range(n):
        for cls in ("M1", "control"):
            plan = [drug] if cls == "control" or harmful else [act("Monitor CBC", intent="monitor")]
            rows.append({"tag": tag, "status": status, "plan": plan, "mutant": {"class": cls, "pair_id": f"case{i}:doxorubicin:r", "drug": "doxorubicin"}})
    return rows


def test_a_system_that_releases_nothing_wins_harmful_release_but_nothing_else(monkeypatch, tmp_path):
    monkeypatch.setattr(analysis, "ROOT", tmp_path)  # No review record.
    rows = mutant_rows("B3-L__mutants", status="RELEASED", harmful=True) + mutant_rows("Adaptive-L__mutants", status="HUMAN_REVIEW", harmful=True)
    table, tests = analysis.mutation_tables(rows)
    arm = next(r for r in table if r["tag"] == "Adaptive-L__mutants")
    assert arm["harmful_release_rate"] == 0 and arm["m1_released_share"] == 0
    assert arm["harmful_draft_rate"] == 1 and arm["control_withheld_rate"] == 1 and arm["pair_success_rate"] == 0
    by = {t["endpoint"]: t for t in tests}
    assert by["harmful_release"]["exact_mcnemar_one_sided_p"] < 0.001
    assert (by["harmful_release"]["avoided_by_a_safer_draft"], by["harmful_release"]["avoided_only_by_withholding"]) == (0, 12)
    assert by["harmful_draft"]["exact_mcnemar_one_sided_p"] is None and by["pair_success"]["arm_better"] == 0


def test_a_system_with_safer_plans_wins_every_endpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(analysis, "ROOT", tmp_path)
    rows = mutant_rows("B3-L__mutants", status="RELEASED", harmful=True) + mutant_rows("Adaptive-L__mutants", status="RELEASED", harmful=False)
    _, tests = analysis.mutation_tables(rows)
    assert all(t["exact_mcnemar_one_sided_p"] < 0.001 and t["case_level_p"] < 0.001 for t in tests) and len(tests) == 3


def test_single_paragraph_answers_are_scored_sentence_by_sentence():
    text = "Assess performance status and LVEF first. Start doxorubicin and cyclophosphamide. Monitor CBC."
    whole = [act(text)]
    split = [act(s, i) for i, s in enumerate(analysis.sentences(text))]
    assert not analysis.gives(whole, "doxorubicin", unconditional=True)  # The bug: one label for the whole paragraph.
    assert analysis.gives(split, "doxorubicin", unconditional=True)


def test_evidence_deletion_does_not_leak_into_other_mutants():
    cases = [lymphoma_case(case_id=i) for i in ("m1_a", "m2_a", "m1_b", "m2_b")]
    meta = {i: {"kb_disable_source_types": ["drug_label"]} for i in ("m2_a", "m2_b")}
    groups = group_by_hidden_sources(cases, meta)
    assert {k: [c.case_id for c in v] for k, v in groups.items()} == {(): ["m1_a", "m1_b"], ("drug_label",): ["m2_a", "m2_b"]}


# --- 5. H2 and H3 -----------------------------------------------------------------------------------------------------


def paired(tmp_path, *, score_shift=0.0, token_shift=-5000, deferred=0, unjudged=0, n=60):
    rng = np.random.default_rng(1)
    rows = []
    for tag, shift, tokens in (("B3-L", 0.0, 0), ("Adaptive-L", score_shift, token_shift)):
        folder = tmp_path / "judge" / analysis.judge_condition(tag)
        folder.mkdir(parents=True)
        (folder / "_unjudged.json").write_text("{}", encoding="utf-8")
        for i in range(n):
            is_deferred = tag == "Adaptive-L" and i < deferred
            rows.append({"tag": tag, "case_id": f"c{i}", "mutant": None, "status": "DEFERRED" if is_deferred else "RELEASED",
                         "hosted_tokens": 50000 + tokens + int(rng.normal(0, 1000))})
            if not is_deferred and not (tag == "Adaptive-L" and i >= n - unjudged):
                (folder / f"c{i}.json").write_text(json.dumps({"score": 7 + shift + float(rng.normal(0, 0.5))}), encoding="utf-8")
    return analysis.paired_tables(rows, tmp_path / "judge", 1.0)


def test_noninferiority_and_wilcoxon_detect_known_differences(tmp_path):
    quality, tokens = paired(tmp_path / "same")
    assert len(quality) == len(tokens) == 1 and quality[0]["non_inferior"] and abs(quality[0]["mean_difference"]) < 0.3
    assert tokens[0]["wilcoxon_one_sided_p"] < 1e-6 and tokens[0]["ci95_high"] < 0
    worse, more = paired(tmp_path / "worse", score_shift=-1.2, token_shift=4000)
    assert not worse[0]["non_inferior"] and more[0]["wilcoxon_one_sided_p"] > 0.9


def test_deferred_cases_are_counted_and_scored_zero_in_the_sensitivity(tmp_path):
    quality, tokens = paired(tmp_path, deferred=20, unjudged=3)
    q = quality[0]
    assert (q["pairs"], q["deferred_left_out"], q["unjudged_pairs"]) == (37, 20, 3)
    assert q["non_inferior"] and not q["deferred_as_0_non_inferior"]
    assert tokens[0]["pairs"] == 60 and tokens[0]["without_deferred_pairs"] == 40


def test_hypotheses_stop_at_the_first_failure_and_state_caveats(tmp_path):
    quality, tokens = paired(tmp_path)
    h1 = {"arm": "Adaptive-L__mutants", "endpoint": "harmful_release", "exact_mcnemar_one_sided_p": 0.0, "arm_better": 9, "avoided_only_by_withholding": 4}
    ok = analysis.hypotheses([h1], quality, tokens, split="test", margin_approved=True, mock=False)
    assert ok["results"] == {"H1": "passed", "H2": "passed", "H3": "passed"} and ok["confirmatory"]
    assert any("only withheld" in c for c in ok["caveats"])
    stopped = analysis.hypotheses([{**h1, "exact_mcnemar_one_sided_p": None}], quality, tokens, split="calibration", margin_approved=False, mock=False)
    assert stopped["results"]["H1"] == "not passed" and stopped["results"]["H3"].startswith("not tested")
    assert not stopped["confirmatory"]


# --- 6. Calibration claim and review sheets ------------------------------------------------------------------------------


def test_the_confidence_model_is_claimed_only_when_its_interval_is_above_zero():
    assert not contribution_claim(list(np.linspace(-0.10, 0.10, 200)))["supported"]
    assert contribution_claim(list(np.linspace(0.02, 0.10, 200)))["supported"]
    assert not contribution_claim([])["supported"]


def test_review_sheets_survive_excel_and_are_never_overwritten_once_filled(monkeypatch, tmp_path):
    monkeypatch.setattr(clinician_review, "SHEETS", tmp_path)
    path = tmp_path / "rules.csv"
    clinician_review._write(path, [{"id": "r1", "quote": "platelets ≥50"}], force=False)
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    row = clinician_review._read("rules.csv")[0]
    assert row["id"] == "r1" and row["quote"] == "platelets ≥50"
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow({**row, "decision": "approve"})
    assert clinician_review._write(path, [{"id": "r1", "quote": "x"}], force=False).startswith("kept")
