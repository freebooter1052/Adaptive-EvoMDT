"""Replay measurement: size of the compact Coordinator handoff against the baseline's full specialist JSON.

Reads the archived EvoMDT runs (artifacts/paper_eval/runs/evomdt, git-ignored) and re-serializes each run's
specialist outputs both ways. No API calls. This measures prompt size only; whether the compact form keeps
plan quality is untested until the handoff ablation runs (blueprint A11).

Output: results/adaptive/handoff_replay.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evomdt.models import AgentOutput, CaseDossier  # noqa: E402
from evomdt.orchestration.handoff import compact_handoff, merge_plan  # noqa: E402
from evomdt.orchestration.lexicon import Lexicon  # noqa: E402
from evomdt.orchestration.safety import normalize_actions  # noqa: E402
from evomdt.prompts import case_prompt_payload, legacy_output_dump  # noqa: E402

TOKENS_PER_CHAR = 0.307  # Measured on the archived runs (blueprint Appendix A).


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", default=str(ROOT / "artifacts" / "paper_eval" / "runs" / "evomdt"))
    parser.add_argument("--out", default=str(ROOT / "results" / "adaptive" / "handoff_replay.json"))
    args = parser.parse_args()
    lexicon = Lexicon.load(ROOT / "data" / "rules" / "lexicon.json")
    ratios, full_sizes, compact_sizes, coordinator_prompt_tokens = [], [], [], []
    for path in sorted(Path(args.runs).glob("*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        if "agent_traces" not in run or not any(t["role"] == "coordinator" for t in run["agent_traces"]):
            continue
        case = CaseDossier.model_validate(run["case"])
        outputs = {t["role"]: AgentOutput.model_validate(t["parsed_output"]) for t in run["agent_traces"] if t["role"] != "coordinator"}
        full = json.dumps({"case": case_prompt_payload(case), "specialist_outputs": [legacy_output_dump(o) for o in outputs.values()]}, indent=2, ensure_ascii=False)
        role_actions = {role: normalize_actions(o.candidate_actions, lexicon, prefix=f"{role[0]}_", owner_role=role) for role, o in outputs.items()}
        plan = merge_plan(role_actions.get("treatment", []), {r: a for r, a in role_actions.items() if r != "treatment"})
        compact = json.dumps(compact_handoff(case_payload=case_prompt_payload(case), plan=plan, outputs=outputs, verdict=None, roles_skipped={},
                                             critical_missing=[], conflicts=[], consensus={}, support={}), indent=1, ensure_ascii=False)
        full_sizes.append(len(full))
        compact_sizes.append(len(compact))
        ratios.append(len(compact) / len(full))
        coordinator = next(t for t in run["agent_traces"] if t["role"] == "coordinator")
        if coordinator["usage"].get("prompt_tokens"):
            coordinator_prompt_tokens.append(coordinator["usage"]["prompt_tokens"])
    if not ratios:
        print("No archived runs with a Coordinator trace found.")
        return 1
    summary = {
        "runs": len(ratios),
        "median_full_chars": int(statistics.median(full_sizes)),
        "median_compact_chars": int(statistics.median(compact_sizes)),
        "median_ratio_compact_to_full": round(statistics.median(ratios), 3),
        "mean_ratio_compact_to_full": round(statistics.mean(ratios), 3),
        "median_chars_saved_as_tokens": int(statistics.median(f - c for f, c in zip(full_sizes, compact_sizes)) * TOKENS_PER_CHAR),
        "median_coordinator_prompt_tokens_measured": int(statistics.median(coordinator_prompt_tokens)) if coordinator_prompt_tokens else None,
        "note": "Payload size only (case + specialist block). Evidence text is excluded from both. Quality effect untested.",
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
