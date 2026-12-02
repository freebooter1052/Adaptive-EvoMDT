"""Experiment E3 (budget shock), offline: the real engine and SRB scheduler under budget pressure and failures.

Runs AdaptiveEvoMDT on real dossiers (development + calibration splits) and the real KB, against the MockServer.
Each case's completion tokens per role are drawn jointly from one archived EvoMDT run, so role costs keep their
measured correlation. Budgets are multiples of the measured median full-team cost (49,717 tokens). Conditions:
"clean" and "chaos" (429s, timeouts, truncation, parse errors injected on 20% of attempts).

Checks H4's property on every trace: each run is DEFERRED or has completed its mandatory path, and no RELEASED
run lacks a Safety verdict on its exact plan. Prompt tokens come from the engine's real prompts; LLM content is
mock, so quality is not measured. This is a design check with measured costs, not an evaluation result.

Outputs: results/adaptive/budget_shock.json, budget_shock.csv, figures/fig_budget_shock.png
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from evomdt.config import AppConfig  # noqa: E402
from evomdt.orchestration.audit import AuditLog  # noqa: E402
from evomdt.orchestration.engine import AdaptiveEvoMDT  # noqa: E402
from evomdt.orchestration.mock_backend import MockScenario, MockServer, mock_provider_factory  # noqa: E402
from evomdt.retrieval import KnowledgeBase  # noqa: E402

MEDIAN_FULL_TEAM = 49717  # Measured median tokens per case, full five-agent EvoMDT (blueprint 2.1).
RUNS = ROOT / "artifacts" / "paper_eval" / "runs" / "evomdt"
STATUSES = ["RELEASED", "HUMAN_REVIEW", "DEFERRED"]
COLORS = {"RELEASED": "#2a78d6", "HUMAN_REVIEW": "#eb6834", "DEFERRED": "#1baf7a"}  # Validated categorical slots 1-3.


def archived_costs() -> list[dict[str, int]]:
    costs = []
    for path in sorted(RUNS.glob("pmc-*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        roles = {t["role"]: t["usage"].get("completion_tokens") for t in run["agent_traces"]}
        if all(roles.get(r) for r in ("diagnostic", "treatment", "safety", "monitoring", "coordinator")):
            costs.append(roles)
    return costs


async def run_one(config: AppConfig, kb: KnowledgeBase, case, cost: dict[str, int], chaos: float, seed: int) -> dict:
    scenario = MockScenario(
        chaos=chaos,
        completion_tokens={
            "diagnostic": cost["diagnostic"], "treatment": cost["treatment"], "safety": cost["safety"], "monitoring": cost["monitoring"],
            "coordinator": cost["coordinator"], "safety_release": max(200, cost["safety"] // 2), "support_check": 600,
        },
    )
    server = MockServer(scenario, seed=seed)
    engine = AdaptiveEvoMDT(config, provider_factory=mock_provider_factory(server), knowledge_base=kb)
    outcome = await engine.run_case(case)
    events = AuditLog.load(outcome.audit_path)
    ran = {e["payload"]["task"] for e in events if e["kind"] == "sched_complete"}
    mandatory = {t["id"] for t in events[[e["kind"] for e in events].index("plan_dag")]["payload"]["tasks"] if t["mandatory"] and t["kind"] == "llm"} if any(e["kind"] == "plan_dag" for e in events) else set()
    reviewed = outcome.status != "RELEASED" or (outcome.plan_hash == outcome.verdict_plan_hash and outcome.plan_hash is not None)
    return {
        "status": outcome.status,
        "mandatory_complete": mandatory <= ran,
        "released_without_exact_safety_verdict": not reviewed,
        "optional_run": sorted(ran & {"diagnostic", "monitoring", "support_check"}),
        "tokens": outcome.total_tokens,
        "attempts": len([e for e in events if e["kind"] == "llm_attempt"]),
        "audit_ok": AuditLog.verify_events(events),
    }


async def main_async(args) -> int:
    from run_adaptive_eval import load_cases

    base = AppConfig.load(ROOT / "config.toml")
    base.orchestration.mode, base.orchestration.guardrail, base.orchestration.handoff = "adaptive", "structured", "compact"
    base.evolution.protected_roles.append("safety")
    base.retrieval.kb_dir = base.evidence.kb_dir = "data/kb_v2"
    kb = KnowledgeBase(base.retrieval)
    cases = (load_cases("development", None, None) + load_cases("calibration", None, None))
    rng = random.Random(args.seed)
    cases = rng.sample(cases, min(args.cases, len(cases)))
    costs = archived_costs()
    rows: list[dict] = []
    for condition, chaos in (("clean", 0.0), ("chaos", 0.2)):
        for multiplier in args.multipliers:
            config = base.model_copy(deep=True)
            config.budget.tokens_per_case = int(multiplier * MEDIAN_FULL_TEAM)
            config.orchestration.audit_dir = str(Path(args.work) / f"{condition}_{multiplier}")
            draws = [rng.choice(costs) for _ in cases]
            results = []
            for index, (case, cost) in enumerate(zip(cases, draws)):
                results.append(await run_one(config, kb, case, cost, chaos, seed=args.seed + index))
            row = {
                "condition": condition, "budget_multiplier": multiplier, "budget_tokens": config.budget.tokens_per_case, "n": len(results),
                **{f"share_{s.lower()}": round(sum(r["status"] == s for r in results) / len(results), 4) for s in STATUSES},
                "mandatory_complete_or_deferred": round(sum(r["mandatory_complete"] or r["status"] == "DEFERRED" for r in results) / len(results), 4),
                "released_without_exact_safety_verdict": sum(r["released_without_exact_safety_verdict"] for r in results),
                "share_diagnostic_run": round(sum("diagnostic" in r["optional_run"] for r in results) / len(results), 4),
                "share_monitoring_run": round(sum("monitoring" in r["optional_run"] for r in results) / len(results), 4),
                "median_tokens_spent": int(statistics.median(r["tokens"] for r in results)),
                "audit_chains_valid": all(r["audit_ok"] for r in results),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    out = ROOT / "results" / "adaptive"
    out.mkdir(parents=True, exist_ok=True)
    (out / "budget_shock.json").write_text(json.dumps({"note": __doc__.strip().splitlines()[0], "median_full_team_tokens": MEDIAN_FULL_TEAM,
                                                       "backend": "MockServer with archived completion-token draws", "rows": rows}, indent=1), encoding="utf-8")
    with (out / "budget_shock.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, out / "figures" / "fig_budget_shock.png")
    violations = sum(r["released_without_exact_safety_verdict"] for r in rows) + sum(r["mandatory_complete_or_deferred"] < 1 for r in rows)
    print(f"property violations: {violations}")
    return 1 if violations else 0


def plot(rows: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    conditions = ["clean", "chaos"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, facecolor="#fcfcfb")
    for ax, condition in zip(axes, conditions):
        subset = [r for r in rows if r["condition"] == condition]
        labels = [f"{r['budget_multiplier']:g}x" for r in subset]
        bottom = [0.0] * len(subset)
        for status in STATUSES:
            values = [r[f"share_{status.lower()}"] for r in subset]
            bars = ax.bar(labels, values, bottom=bottom, color=COLORS[status], width=0.6, edgecolor="#fcfcfb", linewidth=2, label=status)
            for bar, value, b in zip(bars, values, bottom):
                if value >= 0.08:
                    ax.text(bar.get_x() + bar.get_width() / 2, b + value / 2, f"{value:.0%}", ha="center", va="center", fontsize=8, color="#0b0b0b")
            bottom = [b + v for b, v in zip(bottom, values)]
        ax.set_title(f"{condition} ({'no injected failures' if condition == 'clean' else '20% of attempts fail'})", fontsize=10, color="#0b0b0b", loc="left")
        ax.set_xlabel("Budget per case (x measured median full-team cost)", fontsize=9, color="#52514e")
        ax.set_facecolor("#fcfcfb")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color("#c3c2b7")
        ax.spines["bottom"].set_color("#c3c2b7")
        ax.tick_params(colors="#52514e", labelsize=8)
    axes[0].set_ylabel("Share of cases", fontsize=9, color="#52514e")
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=8)
    fig.suptitle("Run status under budget pressure (mock backend, measured token costs; design check)", fontsize=10, x=0.01, ha="left", color="#0b0b0b")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", type=int, default=40)
    parser.add_argument("--multipliers", type=float, nargs="+", default=[0.5, 0.8, 1.0, 1.2, 1.5, 2.0])
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--work", default=str(ROOT / "artifacts" / "adaptive" / "budget_shock"))
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
