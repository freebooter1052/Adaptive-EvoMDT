"""Replay the two token savings (deviations D31, D32) on stored live Adaptive-L audit logs. No API calls.

Release review: applies ``coordinator_diff`` to each stored Treatment plan, Safety output and Coordinator plan. The
stored runs predate the change, so Safety had not seen the other agents' actions and the Coordinator had not been
told to copy wording. "would_skip" therefore assumes Safety would have accepted those actions; it is an indication of
how often the check fires, not a measured saving.

Evidence check: rebuilds the stored LLM pair sets in the compact format and compares prompt characters. Completion
tokens cannot be replayed; the notes that are no longer requested are reported in characters.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evomdt.models import AgentOutput, CoordinatorOutput  # noqa: E402
from evomdt.orchestration.audit import AuditLog  # noqa: E402
from evomdt.orchestration.lexicon import Lexicon  # noqa: E402
from evomdt.orchestration.prompting import support_check_prompt  # noqa: E402
from evomdt.orchestration.safety import (  # noqa: E402
    RuleSet, apply_structured_guardrail, build_verdict, coordinator_diff, normalize_actions)
from evomdt.orchestration.schemas import CaseProfile  # noqa: E402


def replay_release(events: list[dict], lexicon: Lexicon) -> dict | None:
    outputs, attempts = {}, [e["payload"] for e in events if e["kind"] == "llm_attempt"]
    for e in events:
        if e["kind"] == "agent_output" and not e["payload"]["task"].startswith("safety_release"):
            outputs[e["payload"]["role"]] = e["payload"]["output"]
    if not {"treatment", "safety", "coordinator"} <= set(outputs):
        return None
    actions = {r: normalize_actions(AgentOutput.model_validate(o).candidate_actions, lexicon, prefix=f"{r[0]}1_", owner_role=r)
               for r, o in outputs.items() if r in {"diagnostic", "treatment", "monitoring"}}
    no_rules = RuleSet(rules=[], sha256="replay")  # Agent verdict only: the dossier profile is not in the log.
    verdict = build_verdict(actions["treatment"], CaseProfile(case_id="replay"), no_rules, lexicon, barrier=2, agent_output=AgentOutput.model_validate(outputs["safety"]))
    reviewed = apply_structured_guardrail(actions["treatment"], verdict, lexicon).actions
    final = normalize_actions(CoordinatorOutput.model_validate(outputs["coordinator"]).final_plan, lexicon, prefix="f")
    final = apply_structured_guardrail(final, verdict, lexicon).actions
    diff = coordinator_diff(final, reviewed, actions.get("diagnostic", []) + actions.get("monitoring", []), lexicon)
    # Settings of 2026-12-28 on the same runs: no LLM evidence check; release review either never or always needed.
    spent = {name: sum(a["charged_tokens"] for a in attempts if a["task"].startswith(name)) for name in ("support_check", "safety_release")}
    total = sum(a["charged_tokens"] for a in attempts)
    base = total - sum(spent.values())
    return {"tokens_stored": total, "tokens_projected_without_review": base, "llm_support_check_tokens": spent["support_check"],
            "would_skip": not diff.changes, "changes": diff.changes, "restored": len(diff.restore), "new_passive": len(diff.new_passive),
            "release_review_tokens": sum(a["charged_tokens"] for a in attempts if a["task"].startswith("safety_release"))}


def replay_support(events: list[dict], atoms: dict[str, dict]) -> list[dict]:
    rows = []
    for e in events:
        judged = [j for j in e["payload"]["judgements"] if j["method"] == "llm"] if e["kind"] == "support_check" else []
        texts = e["payload"].get("actions", {}) if judged else {}
        if not judged or any(j["action_id"] not in texts or j["evidence_id"] not in atoms for j in judged):
            continue  # Early logs did not store the action texts.
        pairs = [{"action_id": j["action_id"], "action": texts[j["action_id"]], "evidence_id": j["evidence_id"],
                  "evidence": atoms[j["evidence_id"]]["text"][:900], "source_type": atoms[j["evidence_id"]]["source_type"]} for j in judged]
        old = "Judge each action-evidence pair:\n" + json.dumps(pairs, ensure_ascii=False, indent=1)
        rows.append({"pairs": len(pairs), "prompt_chars_old": len(old), "prompt_chars_new": len(support_check_prompt(pairs)),
                     "note_chars_no_longer_requested": sum(len(j.get("note", "")) for j in judged)})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--audit", nargs="+", default=[str(ROOT / "artifacts/adaptive/smoke/Adaptive-L/audit"), str(ROOT / "artifacts/adaptive/runs/Adaptive-L/audit")])
    parser.add_argument("--out", default=str(ROOT / "results" / "adaptive" / "token_savings_replay.json"))
    args = parser.parse_args()
    lexicon = Lexicon.load(ROOT / "data" / "rules" / "lexicon.json")
    atoms = {a["evidence_id"]: a for a in map(json.loads, (ROOT / "data" / "kb_v2" / "atoms.jsonl").open(encoding="utf-8"))}
    release, support = [], []
    for path in sorted(p for folder in args.audit for p in Path(folder).glob("*.jsonl")):
        events = AuditLog.load(path)
        case_id = events[0]["payload"].get("case_id", path.stem)
        row = replay_release(events, lexicon)
        if row:
            release.append({"case_id": case_id, **row})
        support += [{"case_id": case_id, **r} for r in replay_support(events, atoms)]
    old, new = sum(r["prompt_chars_old"] for r in support), sum(r["prompt_chars_new"] for r in support)
    costs = [r["release_review_tokens"] for r in release if r["release_review_tokens"]]
    report = {
        "nature": "Replay of stored live runs; not a measurement of the changed system.",
        "release_review": {"runs": len(release), "would_skip": sum(r["would_skip"] for r in release),
                           "median_tokens_of_a_release_review": statistics.median(costs) if costs else None, "cases": release},
        "projection_2026_12_28": {
            "note": "Lower bound if the Coordinator's ID selection always avoids the review; upper bound if every case still pays a median review. "
                    "Runs cut short before the review are included. Savings from the shorter Coordinator reply and review prompt are not counted.",
            "baseline_median_tokens": 49717,
            "median_if_review_never_needed": statistics.median(r["tokens_projected_without_review"] for r in release) if release else None,
            "median_if_review_always_needed": statistics.median(r["tokens_projected_without_review"] for r in release) + statistics.median(costs) if costs else None},
        "evidence_check": {"checks": len(support), "prompt_chars_reduction": round(1 - new / old, 4) if old else None, "cases": support},
    }
    Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
