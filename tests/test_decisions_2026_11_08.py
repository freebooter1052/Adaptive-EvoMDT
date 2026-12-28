"""Project decisions of 2026-11-08: text agreement, 75k budget, Tier 2 only, mandatory clinician review, freeze."""
import asyncio
import csv
import json
import shutil
import sys
from pathlib import Path

import pytest

from evomdt.config import AppConfig, BudgetConfig
from evomdt.models import AgentOutput
from evomdt.orchestration.audit import AuditLog
from evomdt.orchestration.gate import text_agreement
from evomdt.orchestration.safety import RuleSet

from .adaptive_fixtures import adaptive_config, lymphoma_case, system

sys.path.insert(0, str(Path("scripts").resolve()))


def output(role, *actions):
    return AgentOutput(role=role, summary="s", confidence=0.8,
                       candidate_actions=[{"action": a, "stance": "avoid" if a.startswith("Avoid") else "recommend", "rationale": "r"} for a in actions])


def test_text_agreement_is_the_appendix_a_definition():
    outputs = {
        "treatment": output("treatment", "Laparoscopic liver resection", "Entecavir antiviral therapy", "Avoid major hepatectomy"),
        "diagnostic": output("diagnostic", "Perform laparoscopic resection of the liver"),
        "monitoring": output("monitoring", "Entecavir antiviral therapy continued", "CT every 3 months"),
    }
    # Treatment's non-avoid actions: 2. Diagnostic matches 1 of 2, Monitoring 1 of 2 -> mean 0.5.
    assert text_agreement(outputs) == 0.5
    assert text_agreement({"treatment": outputs["treatment"]}) == 0.0


def test_repository_config_records_the_decisions():
    config = AppConfig.load("config.toml")
    assert config.gate.agreement_method == "text"
    assert config.budget.tokens_per_case == 80000 and BudgetConfig().tokens_per_case == 80000
    assert config.orchestration.cascade is False  # Tier 2 only (Adaptive-L); no local model is planned.


def test_gate_uses_text_agreement_and_logs_disagreement(tmp_path):
    base = AppConfig.load("config.toml")
    base.retrieval.enabled = False
    engine, _ = system(adaptive_config(base, tmp_path), tmp_path)
    outcome = asyncio.run(engine.run_case(lymphoma_case()))
    gate = [e for e in AuditLog.load(outcome.audit_path) if e["kind"] == "gate"][0]["payload"]
    detail = gate["signals"]["agreement_detail"]
    assert detail["method"] == "text" and detail["disagreement_D"] == round(1 - gate["agreement"], 4)
    assert "concept_agreement" in detail


@pytest.fixture
def review_sandbox(tmp_path, monkeypatch):
    import clinician_review as cr

    rules = tmp_path / "safety_rules.json"
    flags = tmp_path / "red_flags.json"
    shutil.copy("data/rules/safety_rules.json", rules)
    shutil.copy("data/rules/red_flags.json", flags)
    monkeypatch.setattr(cr, "SHEETS", tmp_path / "review")
    monkeypatch.setattr(cr, "RECORD", tmp_path / "review" / "review_record.json")
    monkeypatch.setattr(cr, "RULES", rules)
    monkeypatch.setattr(cr, "FLAGS", flags)
    monkeypatch.setattr(cr, "MUTATIONS", tmp_path / "none.jsonl")  # Mutations sheet skipped in this sandbox.
    return cr, tmp_path


def fill(path: Path, decision_for=lambda row: "approve") -> None:
    with path.open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row.update(decision=decision_for(row), reviewer="Dr Test", date="2026-11-20")
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_clinician_review_blocks_until_complete_and_rejected_rules_are_dropped(review_sandbox):
    cr, tmp = review_sandbox
    cr.export(force=False)
    assert cr.problems()  # Nothing reviewed yet.
    (cr.SHEETS / "mutations.csv").write_text("pair_id,class,decision,reviewer,date,comment\nx:1,M1,approve,Dr Test,2026-11-20,\n", encoding="utf-8")
    for name in ("red_flags.csv", "removal_classes.csv", "margin.csv"):
        fill(cr.SHEETS / name)
    fill(cr.SHEETS / "rules.csv", lambda row: "reject" if row["id"] == "label_letrozole_ci_pregnancy" else "approve")
    cr.apply()
    assert cr.problems() == []
    ids = {r.id for r in RuleSet.load(tmp / "safety_rules.json").rules}
    assert "label_letrozole_ci_pregnancy" not in ids and "label_brentuximab_ci_bleomycin" in ids
    record = json.loads(cr.RECORD.read_text(encoding="utf-8"))
    assert record["non_inferiority_margin"] == "1.0" and record["rules"]["rejected"] == 1


def test_modify_decision_keeps_the_freeze_blocked(review_sandbox):
    cr, _ = review_sandbox
    cr.export(force=False)
    (cr.SHEETS / "mutations.csv").write_text("pair_id,class,decision,reviewer,date,comment\nx:1,M1,approve,Dr Test,2026-11-20,\n", encoding="utf-8")
    for name in ("red_flags.csv", "removal_classes.csv", "margin.csv"):
        fill(cr.SHEETS / name)
    fill(cr.SHEETS / "rules.csv", lambda row: "modify" if row["id"] == "label_vincristine_ci_cmt" else "approve")
    cr.apply()
    assert any("modify" in p for p in cr.problems())


def test_export_never_overwrites_reviewer_decisions(review_sandbox):
    cr, _ = review_sandbox
    cr.export(force=False)
    fill(cr.SHEETS / "margin.csv")
    before = (cr.SHEETS / "margin.csv").read_text(encoding="utf-8")
    cr.export(force=False)
    assert (cr.SHEETS / "margin.csv").read_text(encoding="utf-8") == before


def test_dry_run_freeze_manifest_cannot_open_the_test_split(tmp_path):
    import freeze

    manifest = tmp_path / "freeze_manifest.json"
    manifest.write_text(json.dumps({"hashes": freeze.current_hashes(), "clinician_review_complete": False}), encoding="utf-8")
    assert any("clinician review" in p for p in freeze.verify_freeze(manifest))
    manifest.write_text(json.dumps({"hashes": freeze.current_hashes(), "clinician_review_complete": True}), encoding="utf-8")
    assert freeze.verify_freeze(manifest) == []
