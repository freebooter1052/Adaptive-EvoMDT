"""Extract every plan item the legacy string guardrail removed in the archived EvoMDT runs (finding F2).

Reads artifacts/paper_eval/runs/evomdt/*.json (git-ignored, produced by run_paper_eval.py) and writes the
regression fixture tests/data/guardrail_removals.json. Each entry records the removed text, the Safety
output that produced the matching veto, and a class label. Labels come from the hand classification in
LABELS below (blueprint 2.2: made from the action text alone, pending oncologist review).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evomdt.consensus import normalize_action  # noqa: E402

REMOVED = re.compile(r"^Guardrail removed '(.*)' because Safety flagged (\w+) risk\.$")


def veto_sources(safety: dict) -> dict[str, dict]:
    sources: dict[str, dict] = {}
    for alert in safety.get("risks_or_alerts", []):
        if alert.get("severity") not in {"absolute", "major"}:
            continue
        for related in alert.get("related_actions", []):
            sources.setdefault(normalize_action(related), {"kind": "alert_related_action", "text": related,
                                                           "concern": alert.get("concern"), "mitigation": alert.get("mitigation")})
    for action in safety.get("candidate_actions", []):
        if action.get("stance") == "avoid":
            sources.setdefault(normalize_action(action["action"]), {"kind": "safety_avoid_action", "text": action["action"],
                                                                   "concern": action.get("rationale")})
    return sources


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default=str(ROOT / "artifacts" / "paper_eval" / "runs" / "evomdt"))
    parser.add_argument("--labels", default=str(ROOT / "tests" / "data" / "guardrail_removal_labels.json"))
    parser.add_argument("--out", default=str(ROOT / "tests" / "data" / "guardrail_removals.json"))
    args = parser.parse_args()

    labels = json.loads(Path(args.labels).read_text(encoding="utf-8")) if Path(args.labels).exists() else {}
    items, runs = [], 0
    for path in sorted(Path(args.runs).glob("*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        if "agent_traces" not in run:
            continue
        runs += 1
        safety = next((t["parsed_output"] for t in run["agent_traces"] if t["role"] == "safety"), {})
        sources = veto_sources(safety)
        coordinator = [t for t in run["agent_traces"] if t["role"] == "coordinator"]
        if coordinator:
            plan = coordinator[0]["parsed_output"].get("final_plan", [])
        else:  # Coordinator failed: rebuild the deterministic fallback's plan from specialist actions.
            plan = [dict(a, owner_role=t["role"]) for t in run["agent_traces"] for a in t["parsed_output"]["candidate_actions"] if a["stance"] != "avoid"]
        plan = [{"action": i["action"], "owner_role": i.get("owner_role", "coordinator"), "priority": i.get("priority", 3)} for i in plan]
        plan_by_text = {normalize_action(i["action"]): i for i in plan}
        safety_compact = {
            "role": "safety", "summary": "archived", "confidence": safety.get("confidence", 0.5),
            "candidate_actions": [a for a in safety.get("candidate_actions", []) if a.get("stance") == "avoid"],
            "risks_or_alerts": [a for a in safety.get("risks_or_alerts", []) if a.get("severity") in {"absolute", "major"}],
        }
        for entry in run["coordinator_decision"].get("audit_trace", []):
            match = REMOVED.match(entry)
            if not match:
                continue
            text = match.group(1)
            key = normalize_action(text)
            item_id = f"{run['case']['case_id']}::{len([i for i in items if i['case_id'] == run['case']['case_id']])}"
            items.append({
                "id": item_id,
                "case_id": run["case"]["case_id"],
                "cancer_type": run["case"].get("cancer_type"),
                "fallback_run": not coordinator,
                "text": text,
                "owner_role": plan_by_text.get(key, {}).get("owner_role"),
                "severity": match.group(2),
                "veto_source": sources.get(key),
                "label": labels.get(item_id),
                "plan": plan,
                "safety_output": safety_compact,
            })
    payload = {
        "source": "artifacts/paper_eval/runs/evomdt (EvoMDT baseline, nemotron-3-ultra, 2026-11-06)",
        "runs_scanned": runs,
        "cases_with_removals": len({i["case_id"] for i in items}),
        "label_note": "Classified from the action text alone by Claude (Anthropic); an oncologist must confirm.",
        "items": items,
    }
    Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(items)} removals in {payload['cases_with_removals']} of {runs} runs -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
