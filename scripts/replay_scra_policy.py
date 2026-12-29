"""Replay the SCRA conference policy on archived EvoMDT specialist outputs. Offline: no API call, no cost.

The archived runs hold all four specialists' outputs, so the policy's team choice, gate and escalation can be computed
from them. Development and calibration cases only. Its main use is the sensitivity to the disagreement weights, which
the paper does not publish. It measures the policy, not plan quality: no Coordinator runs, and Monitoring's archived
output was written without the Diagnostic and Treatment summaries it gets in the SCRA arm.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from make_splits import assert_not_test, load_splits  # noqa: E402

from evomdt.baselines import scra  # noqa: E402
from evomdt.config import AppConfig  # noqa: E402
from evomdt.io import iter_dataset_tasks  # noqa: E402
from evomdt.models import AgentOutput  # noqa: E402
from evomdt.orchestration.lexicon import Lexicon  # noqa: E402
from evomdt.orchestration.profiling import build_profile, load_red_flags  # noqa: E402
from evomdt.orchestration.scoring import score_case  # noqa: E402

WEIGHTS = {"default": (0.3, 0.5, 0.2), "equal": (1 / 3, 1 / 3, 1 / 3), "unweighted sum": (1.0, 1.0, 1.0), "semantic first": (0.5, 0.3, 0.2), "risk only": (0.0, 1.0, 0.0)}
OUT = ROOT / "results" / "adaptive" / "scra_policy_replay.json"


def main() -> int:
    config = AppConfig.load(ROOT / "config.toml")
    lexicon = Lexicon.load(ROOT / config.rules.lexicon_path)
    flags = load_red_flags(ROOT / config.rules.red_flags_path)
    splits = load_splits()
    allowed = set(splits["development"]) | set(splits["calibration"])
    assert_not_test(allowed)
    cases = {c.case_id: c for p in (ROOT / "data" / "paper_eval").glob("*real_*.jsonl") for c in iter_dataset_tasks(p) if c.case_id in allowed}
    archive = []
    for folder in ("evomdt", "evolution_dev"):
        for path in sorted((ROOT / "artifacts" / "paper_eval" / "runs" / folder).glob("*.json")):
            if path.stem not in cases:
                continue
            run = json.loads(path.read_text(encoding="utf-8"))
            outputs = {t["role"]: AgentOutput.model_validate(t["parsed_output"]) for t in run.get("agent_traces", []) if t["role"] != "coordinator"}
            if len(outputs) == 4:
                profile = build_profile(cases[path.stem], lexicon, flags)
                archive.append((outputs, profile, score_case(profile, config.scoring)))
    report = {"cases": len(archive), "nature": "offline replay on archived outputs of the fixed EvoMDT; policy behaviour only, no quality result", "weights": {}}
    for name, weights in WEIGHTS.items():
        cfg = config.baselines.model_copy(update={"scra_weights": weights})
        start, final, failed, released = Counter(), Counter(), Counter(), 0
        for outputs, profile, score in archive:
            team = scra.initial_team(scra.normalized_complexity(score.complexity, cfg), score.risk, cfg)
            start[len(team)] += 1
            while True:
                gate = scra.evaluate_gate({r: outputs[r] for r in team}, profile, lexicon, cfg)
                added = scra.next_agent(gate.failed, set(team)) if gate.failed else None
                if added is None:
                    break
                team.append(added)
            final[len(team)] += 1
            failed.update(gate.failed)
            released += not gate.failed
        report["weights"][name] = {
            "semantic_risk_implementation": [round(w, 4) for w in weights], "released": released, "human_review": len(archive) - released,
            "released_share": round(released / len(archive), 4) if archive else None, "specialists_at_start": dict(sorted(start.items())),
            "specialists_at_end": dict(sorted(final.items())), "conditions_failed_at_end": dict(failed.most_common())}
    OUT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
