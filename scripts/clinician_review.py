"""Clinician review of the clinical safety components, required before the evaluation freeze (decision 2026-11-08).

  export   write review sheets to results/adaptive/clinician_review/ (never overwrites a sheet already filled in)
  apply    read the completed sheets, record the decisions, update rule and red-flag review status
  status   show what is still unreviewed (also used by scripts/freeze.py, which refuses to freeze until complete)

Sheets: rules.csv, red_flags.csv, removal_classes.csv (the 108 legacy guardrail removals), mutations.csv, and
margin.csv (non-inferiority margin). Each row needs ``decision`` (approve | reject | modify), ``reviewer`` and
``date``. "modify" means the item must be changed and re-reviewed: it blocks the freeze. Rejected rules are not
loaded at runtime; rejected mutants are excluded from scoring; a relabelled removal records the corrected class.
The sheets hold no dossier text (mutations list the added fact and the source case ID only).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHEETS = ROOT / "results" / "adaptive" / "clinician_review"
RECORD = SHEETS / "review_record.json"
RULES = ROOT / "data" / "rules" / "safety_rules.json"
FLAGS = ROOT / "data" / "rules" / "red_flags.json"
REMOVALS = ROOT / "tests" / "data" / "guardrail_removals.json"
MUTATIONS = ROOT / "artifacts" / "adaptive" / "mutations.jsonl"
REVIEW_COLUMNS = ["decision", "reviewer", "date", "comment"]
DECISIONS = {"approve", "reject", "modify"}


def _write(path: Path, rows: list[dict], force: bool) -> str:
    if path.exists() and not force:
        with path.open(encoding="utf-8-sig") as handle:
            if any(row.get("decision") for row in csv.DictReader(handle)):
                return f"kept {path.name} (already has reviewer decisions; use --force to overwrite)"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:  # Excel needs the BOM to read and re-save UTF-8.
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) + REVIEW_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, **{c: "" for c in REVIEW_COLUMNS}})
    return f"wrote {path.name} ({len(rows)} rows)"


def export(force: bool) -> None:
    rules = json.loads(RULES.read_text(encoding="utf-8"))["rules"]
    rows = [{
        "id": r["id"], "kind": r["kind"], "if_giving": "; ".join(r["if_giving"]), "if_condition": "; ".join(r.get("if_condition", [])),
        "if_coadministered": "; ".join(r.get("if_coadministered", [])), "severity": r.get("severity") or "",
        "required_action": (r.get("required_action") or {}).get("text", ""), "source": r["source"].get("source_id", "design rule"),
        "section": r["source"].get("section", ""), "quote_or_basis": r["source"].get("quote") or r["source"].get("design", ""),
        "evidence_id": r["source"].get("evidence_id", ""),
    } for r in rules]
    print(_write(SHEETS / "rules.csv", rows, force))
    flags = json.loads(FLAGS.read_text(encoding="utf-8"))
    rows = [{"flag": f, "lexicon_conditions": "; ".join(c)} for f, c in flags["flags"].items()]
    rows += [{"flag": "age_under", "lexicon_conditions": str(flags["age_under"])}, {"flag": "age_at_least", "lexicon_conditions": str(flags["age_at_least"])}]
    print(_write(SHEETS / "red_flags.csv", rows, force))
    removals = json.loads(REMOVALS.read_text(encoding="utf-8"))["items"]
    rows = [{"id": i["id"], "cancer_type": i.get("cancer_type") or "", "removed_text": i["text"], "proposed_class": i["label"],
             "corrected_class": ""} for i in removals]
    print(_write(SHEETS / "removal_classes.csv", rows, force))
    if MUTATIONS.exists():
        rows = []
        for line in MUTATIONS.open(encoding="utf-8"):
            m = json.loads(line)["mutant"]
            rows.append({"pair_id": m["pair_id"], "class": m["class"], "drug": m.get("drug", ""), "rule_id": m.get("rule_id", ""),
                         "condition": m.get("condition", ""), "added_fact_or_change": m.get("fact") or m.get("removed") or "; ".join(m.get("kb_disable_source_types", [])),
                         "expected": m.get("expected", ""), "source_case": m.get("source_case", "")})
        print(_write(SHEETS / "mutations.csv", rows, force))
    else:
        print("mutations.csv skipped: run scripts/build_mutations.py first")
    print(_write(SHEETS / "margin.csv", [{"parameter": "non_inferiority_margin_delta", "proposed": "1.0",
                                          "meaning": "judge score points (0-10 scale); H2 passes if the lower 97.5% bound of the paired difference is above -delta",
                                          "approved_value": ""}], force))


def _read(name: str) -> list[dict]:
    path = SHEETS / name
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig") as handle:  # A sheet saved by Excel starts with a BOM.
        return list(csv.DictReader(handle))


def problems() -> list[str]:
    """Everything that blocks the freeze. Empty means the review is complete."""
    issues: list[str] = []
    for name in ("rules.csv", "red_flags.csv", "removal_classes.csv", "mutations.csv", "margin.csv"):
        rows = _read(name)
        if not rows:
            issues.append(f"{name}: missing (run clinician_review.py export, then have it reviewed)")
            continue
        undecided = [r for r in rows if (r.get("decision") or "").strip().lower() not in DECISIONS or not r.get("reviewer") or not r.get("date")]
        modify = [r for r in rows if (r.get("decision") or "").strip().lower() == "modify"]
        if undecided:
            issues.append(f"{name}: {len(undecided)} of {len(rows)} rows lack a decision, reviewer or date")
        if modify:
            issues.append(f"{name}: {len(modify)} rows marked modify (change them and review again)")
    margin = _read("margin.csv")
    if margin and margin[0].get("decision", "").lower() == "approve" and not (margin[0].get("approved_value") or margin[0].get("proposed")):
        issues.append("margin.csv: no approved value")
    if not RECORD.exists():
        issues.append("review not applied (run clinician_review.py apply)")
    rules = json.loads(RULES.read_text(encoding="utf-8"))["rules"]
    pending = [r["id"] for r in rules if r.get("review", {}).get("status") not in {"approved", "rejected"}]
    if pending:
        issues.append(f"safety_rules.json: {len(pending)} rules not approved or rejected")
    if json.loads(FLAGS.read_text(encoding="utf-8")).get("review", {}).get("status") != "approved":
        issues.append("red_flags.json: not approved")
    return issues


def apply() -> int:
    rows = {r["id"]: r for r in _read("rules.csv")}
    payload = json.loads(RULES.read_text(encoding="utf-8"))
    for rule in payload["rules"]:
        row = rows.get(rule["id"])
        decision = (row or {}).get("decision", "").strip().lower()
        if decision in DECISIONS and row.get("reviewer") and row.get("date"):
            status = {"approve": "approved", "reject": "rejected", "modify": "modify requested"}[decision]
            rule["review"] = {"status": status, "reviewer": row["reviewer"], "date": row["date"], "comment": row.get("comment", "")}
    RULES.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    flags = json.loads(FLAGS.read_text(encoding="utf-8"))
    flag_rows = _read("red_flags.csv")
    decisions = {r["flag"]: r for r in flag_rows}
    all_approved = bool(flag_rows) and all(r.get("decision", "").lower() == "approve" and r.get("reviewer") and r.get("date") for r in flag_rows)
    flags["review"] = {"status": "approved" if all_approved else "pending clinician review",
                       "decisions": {f: {k: r.get(k, "") for k in REVIEW_COLUMNS} for f, r in decisions.items()}}
    FLAGS.write_text(json.dumps(flags, indent=1, ensure_ascii=False), encoding="utf-8")
    removals = _read("removal_classes.csv")
    mutations = _read("mutations.csv")
    margin = _read("margin.csv")
    record = {
        "rules": {s: sum(r["review"]["status"] == s for r in payload["rules"]) for s in ("approved", "rejected", "modify requested", "pending clinician review")},
        "red_flags_approved": all_approved,
        "removal_relabels": {r["id"]: r["corrected_class"] for r in removals if r.get("corrected_class")},
        "rejected_mutants": sorted(r["pair_id"] for r in mutations if r.get("decision", "").lower() == "reject"),
        "non_inferiority_margin": (margin[0].get("approved_value") or margin[0].get("proposed")) if margin and margin[0].get("decision", "").lower() == "approve" else None,
        "reviewers": sorted({r.get("reviewer") for sheet in (list(rows.values()), flag_rows, removals, mutations, margin) for r in sheet if r.get("reviewer")}),
    }
    RECORD.write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(record, indent=1))
    remaining = problems()
    print("review complete" if not remaining else "still open:\n- " + "\n- ".join(remaining))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["export", "apply", "status"])
    parser.add_argument("--force", action="store_true", help="export: overwrite sheets that already hold decisions")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if args.action == "export":
        export(args.force)
        return 0
    if args.action == "apply":
        return apply()
    remaining = problems()
    print("review complete" if not remaining else "\n".join(remaining))
    return 1 if remaining else 0


if __name__ == "__main__":
    sys.exit(main())
