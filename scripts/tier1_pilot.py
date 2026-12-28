"""Tier 1 go/no-go pilot (blueprint A5). Run on DEVELOPMENT cases only, before any test data is used.

Compares the local Tier 1 model (Ollama, OpenAI-compatible) with the Tier 2 model on the roles Tier 1 would take
(Monitoring, Diagnostic, support check; Treatment only if listed). Measures:
  schema_valid_rate      share of calls whose JSON parses into the structured schema (repair retries counted)
  critical_action_recall share of Tier 2's therapy/test concepts that Tier 1 also proposes, per case
  tokens_per_second      Tier 1 completion throughput
  peak_vram_mb_used      from pynvml samples during Tier 1 calls (None if unavailable)

The pass marks must be agreed with the project guide BEFORE running and supplied with --pass-marks, e.g.
  {"schema_valid_rate": 0.95, "critical_action_recall": 0.8, "tokens_per_second": 10}
Writes results/adaptive/tier1_pilot.json with decision GO or NO-GO. Adaptive-C refuses to run without GO.
If the pilot fails, publish Adaptive-L, which is a complete paper on its own. This script calls the hosted
Tier 2 model, which uses API quota.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from evomdt.config import AppConfig, load_env_file  # noqa: E402
from evomdt.llm import ChatMessage, LLMCallError, OpenAIChatProvider, parse_json_content  # noqa: E402
from evomdt.models import AgentOutput  # noqa: E402
from evomdt.normalization import normalize_agent_output_payload  # noqa: E402
from evomdt.orchestration.lexicon import Lexicon  # noqa: E402
from evomdt.orchestration.prompting import specialist_system_prompt  # noqa: E402
from evomdt.orchestration.resources import ResourceMonitor  # noqa: E402
from evomdt.orchestration.safety import normalize_actions  # noqa: E402
from evomdt.prompts import build_user_prompt  # noqa: E402


def endpoint_up(base_url: str) -> bool:
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/models", timeout=5) as response:
            return response.status == 200
    except Exception:
        return False


async def call(provider: OpenAIChatProvider, case, role: str, max_tokens: int) -> dict:
    messages = [ChatMessage(role="system", content=specialist_system_prompt(case, role, [], with_evidence=False)),
                ChatMessage(role="user", content=build_user_prompt(case, role))]
    parser = lambda content: AgentOutput.model_validate(normalize_agent_output_payload(parse_json_content(content), role))  # noqa: E731
    started = time.perf_counter()
    try:
        trace = await provider.generate_structured(messages, parser, max_tokens=max_tokens)
    except LLMCallError as exc:
        return {"ok": False, "attempts": len(exc.attempts), "seconds": time.perf_counter() - started, "completion_tokens": 0, "output": None}
    completion = sum((a.completion_tokens or 0) for a in trace.attempts)
    return {"ok": True, "attempts": len(trace.attempts), "seconds": time.perf_counter() - started, "completion_tokens": completion, "output": AgentOutput.model_validate(trace.parsed)}


async def main_async(args) -> int:
    from run_adaptive_eval import load_cases

    config = AppConfig.load(ROOT / "config.toml")
    tier1, tier2 = config.llm_for(args.tier1), config.llm_for(args.tier2 or config.tier2_key)
    if not endpoint_up(tier1.base_url):
        print(f"Tier 1 endpoint {tier1.base_url} is not reachable. Install and start Ollama, pull the model, set model_name in config.toml.")
        return 2
    marks = json.loads(Path(args.pass_marks).read_text(encoding="utf-8"))
    lexicon = Lexicon.load(ROOT / "data" / "rules" / "lexicon.json")
    cases = load_cases("development", None, None)
    cases = [c for c in cases if c.task_type == "plan_eval"][: args.limit]
    p1, p2 = OpenAIChatProvider(tier1), OpenAIChatProvider(tier2)
    monitor = ResourceMonitor()
    baseline_vram = monitor.sample().vram_free_mb
    peak_used = 0.0
    results = []
    for case in cases:
        for role in args.roles:
            r1 = await call(p1, case, role, config.budget.max_tokens.get(role, 6000))
            sample = monitor.sample().vram_free_mb
            if baseline_vram is not None and sample is not None:
                peak_used = max(peak_used, baseline_vram - sample)
            r2 = await call(p2, case, role, config.budget.max_tokens.get(role, 6000))
            recall = None
            if r1["ok"] and r2["ok"]:
                ref = {c for a in normalize_actions(r2["output"].candidate_actions, lexicon, prefix="b") for c in a.concepts if not c.startswith("text:")}
                got = {c for a in normalize_actions(r1["output"].candidate_actions, lexicon, prefix="a") for c in a.concepts if not c.startswith("text:")}
                recall = len(ref & got) / len(ref) if ref else None
            results.append({"case_id": case.case_id, "role": role, "tier1_ok": r1["ok"], "tier1_attempts": r1["attempts"], "tier1_seconds": round(r1["seconds"], 2),
                            "tier1_completion_tokens": r1["completion_tokens"], "tier2_ok": r2["ok"], "recall": recall})
            print(json.dumps(results[-1]), flush=True)
    tier1_calls = len(results)
    measured = {
        "schema_valid_rate": round(sum(r["tier1_ok"] for r in results) / tier1_calls, 4) if tier1_calls else 0.0,
        "critical_action_recall": round(sum(r["recall"] for r in results if r["recall"] is not None) / max(1, sum(r["recall"] is not None for r in results)), 4),
        "tokens_per_second": round(sum(r["tier1_completion_tokens"] for r in results) / max(1e-6, sum(r["tier1_seconds"] for r in results if r["tier1_ok"])), 2),
        "peak_vram_mb_used": round(peak_used, 1) if baseline_vram is not None else None,
        "mean_attempts_per_tier1_call": round(sum(r["tier1_attempts"] for r in results) / max(1, tier1_calls), 3),
    }
    failed = [k for k, v in marks.items() if measured.get(k) is None or measured[k] < v]
    report = {"tier1": tier1.model_name, "tier2": tier2.model_name, "split": "development", "cases": len(cases), "roles": args.roles,
              "pass_marks": marks, "measured": measured, "failed_marks": failed, "decision": "NO-GO" if failed else "GO",
              "approved_roles": [] if failed else args.roles, "results": results, "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    out = ROOT / "results" / "adaptive" / "tier1_pilot.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"decision: {report['decision']} {measured} failed={failed}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pass-marks", required=True, help="JSON of minimum values, agreed with the project guide beforehand.")
    parser.add_argument("--tier1", default="local/tier1")
    parser.add_argument("--tier2")
    parser.add_argument("--roles", nargs="+", default=["monitoring", "diagnostic"])
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    load_env_file(ROOT / ".env")
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
