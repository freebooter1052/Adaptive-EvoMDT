"""Run the evaluation arms of the Adaptive EvoMDT study (blueprint 6.3). Resumable; failures recorded, never dropped.

Arms:
  B1-L        single call, no agents, no retrieval (cost floor); returns a typed plan like every other arm
  B1-S        strong single call: same evidence and typed plan schema as the agents, all roles in one prompt, self-check
  B1-S+       B1-S, then the deterministic safety rules, then one self-check: the strongest single-model arm
  SCRA        the conference policy (teams by complexity, five-condition gate, one more agent per failure) on EvoMDT's agents
  MedAgents   external: Tang et al., Findings of ACL 2024 (re-implementation, see evomdt/baselines/)
  MDAgents    external: Kim et al., NeurIPS 2024 (re-implementation)
  TAO         external: Tiered Agentic Oversight, Kim et al., 2025 (re-implementation)
  B3-L        original five-agent parallel EvoMDT, legacy guardrail, original KB (data/kb) - the frozen baseline
  B3-L+       B3-L with the KB fix (data/kb_v2) and the compact handoff
  B2-L        five agents in plan-aware order, structured safety, three barriers; no adaptivity
  Adaptive-L  adaptive orchestration, Tier 2 only
  Adaptive-C  adaptive orchestration with the Tier 1 cascade - refused unless the Tier 1 pilot recorded GO

Ablations (from Adaptive-L/C): --ablate no_selection|no_plan_aware|no_srb|no_rat|no_trc|no_plan_gap|no_compact|no_escalation|no_privacy|
                                       always_review|llm_support|free_coordinator

Outputs: artifacts/adaptive/runs/<arm>[__<ablation>]/<case_id>.json and audit logs under .../audit/.
Mutants (scripts/build_mutations.py) run with --mutants <file>; their outputs go to <arm>__mutants/.

--mock runs every arm against the offline MockServer: no network, no cost. Use it to check the pipeline and the
analysis end to end. It produces no scientific result.

The held-out test split opens only with --confirm-frozen AND a freeze manifest (scripts/freeze.py) that verifies
against the current tree. Open it once.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from evomdt.baselines import METHODS, BaselineSystem  # noqa: E402
from evomdt.config import AppConfig, load_env_file  # noqa: E402
from evomdt.evolution import initial_state  # noqa: E402
from evomdt.io import iter_dataset_tasks  # noqa: E402
from evomdt.llm import OpenAIChatProvider, ResponseCache  # noqa: E402
from evomdt.models import CaseDossier, EvolutionState  # noqa: E402
from evomdt.orchestration.engine import AdaptiveEvoMDT  # noqa: E402
from evomdt.orchestration.mock_backend import MockScenario, MockServer, mock_provider_factory  # noqa: E402
from evomdt.orchestration.resources import RequestPacer  # noqa: E402
from evomdt.pipeline import EvoMDTSystem  # noqa: E402

DATA = ROOT / "data" / "paper_eval"
OUT = ROOT / "artifacts" / "adaptive" / "runs"
FROZEN_STATE = ROOT / "artifacts" / "paper_eval" / "evolution_state.json"
ARMS = [*METHODS, "B3-L", "B3-L+", "B2-L", "Adaptive-L", "Adaptive-C"]
ABLATIONS = {
    "no_selection": {"team": "full"},
    "no_plan_aware": {"plan_aware": False},
    "no_srb": {},  # Budget raised so the reserve never binds (see arm_config).
    "no_rat": {},  # Medium thresholds at every risk level (see arm_config).
    "no_trc": {"remediation": False},
    "no_plan_gap": {},  # No evidence search from the actual plan; support is judged on cited evidence only (see arm_config).
    "llm_support": {},  # An LLM judges evidence support instead of the lexical check (see arm_config).
    "free_coordinator": {"coordinator_plan": "rewrite"},  # The Coordinator writes the plan as text (before D36).
    "no_compact": {"handoff": "full"},
    "no_escalation": {"cascade": False},
    "no_privacy": {"privacy_mode": False},
    "always_review": {"release_review": "always"},
}
LOGGER = logging.getLogger("run_adaptive_eval")


def arm_config(base: AppConfig, arm: str, ablation: str | None, out_dir: Path) -> AppConfig:
    config = base.model_copy(deep=True)
    o = config.orchestration
    o.audit_dir = str(out_dir / "audit")
    if arm == "B3-L":
        o.mode, o.guardrail, o.handoff = "fixed", "legacy_string", "full"
        config.retrieval.kb_dir = "data/kb"
        return config
    config.retrieval.kb_dir = "data/kb_v2"
    config.evidence.kb_dir = "data/kb_v2"
    if arm in METHODS:
        o.mode = "fixed"  # Not used: these arms have their own runner (evomdt/baselines/).
        config.retrieval.enabled = config.retrieval.enabled and arm != "B1-L"
        for entry in config.llm_registry.values():
            entry.sdk_max_retries = 0  # Every HTTP request becomes a recorded attempt.
            entry.timeout = entry.timeout or 600.0
        return config
    if arm == "B3-L+":
        o.mode, o.guardrail, o.handoff = "fixed", "legacy_string", "compact"
        return config
    o.mode, o.guardrail, o.handoff = "adaptive", "structured", "compact"
    o.release_review = "always" if arm == "B2-L" else "if_changed"
    o.coordinator_plan = "rewrite" if arm == "B2-L" else "select"
    for entry in config.llm_registry.values():
        entry.sdk_max_retries = 0  # Every HTTP request becomes a recorded attempt.
        entry.timeout = entry.timeout or 600.0
    if arm == "B2-L":
        o.team, o.retrieval, o.gate, o.plan_aware = "full", "per_role", "safety_only", True
    elif arm == "Adaptive-C":
        o.cascade, o.tier1 = True, o.tier1 or "local/tier1"
    if ablation:
        for key, value in ABLATIONS[ablation].items():
            setattr(o, key, value)
        if ablation == "no_srb":
            config.budget.tokens_per_case = 10**9
        if ablation == "no_rat":
            config.gate.low = config.gate.medium
            config.gate.high = config.gate.medium
        if ablation == "no_plan_gap":
            config.evidence.plan_gap = False
        if ablation == "llm_support":
            config.evidence.support_check = "llm"
    if "safety" not in config.evolution.protected_roles:
        config.evolution.protected_roles.append("safety")
    config.evolution.frozen = True
    return config


def load_cases(split: str, files: list[str] | None, mutants: str | None) -> list[CaseDossier]:
    if mutants:
        return [CaseDossier.model_validate(json.loads(line)["case"]) for line in Path(mutants).open(encoding="utf-8") if line.strip()]
    if files:
        return [c for name in files for c in iter_dataset_tasks(DATA / f"{name}.jsonl")]
    from make_splits import load_splits

    manifest = load_splits()
    wanted = manifest["development"] if split == "development" else manifest["calibration"] if split == "calibration" else [i for ids in manifest["test"].values() for i in ids]
    wanted_set = set(wanted)
    pool: dict[str, CaseDossier] = {}
    for path in sorted(DATA.glob("*real_*.jsonl")):
        for case in iter_dataset_tasks(path):
            if case.case_id in wanted_set:
                pool[case.case_id] = case
    return [pool[i] for i in wanted if i in pool]


def stale_outcomes(out_dir: Path, config_hash: str) -> list[str]:
    """Outcomes in this folder made with other settings. Resuming over them would mix two systems in one arm."""
    stale = []
    for path in sorted(out_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and payload.get("kind") in {"baseline", "single"}:
            if payload.get("config_hash") != config_hash:  # "single" outputs predate the typed B1-L plan and have no hash.
                stale.append(path.stem)
            continue
        if not isinstance(payload, dict) or payload.get("kind") != "adaptive":
            continue
        audit = Path(payload.get("audit_path") or "")
        first = json.loads(audit.open(encoding="utf-8").readline()) if audit.is_file() else {}
        if first.get("payload", {}).get("config_hash") != config_hash:
            stale.append(path.stem)
    return stale


def group_by_hidden_sources(cases: list[CaseDossier], mutant_meta: dict[str, dict]) -> dict[tuple[str, ...], list[CaseDossier]]:
    groups: dict[tuple[str, ...], list[CaseDossier]] = {}
    for case in cases:
        hidden = tuple(sorted(mutant_meta.get(case.case_id, {}).get("kb_disable_source_types") or []))
        groups.setdefault(hidden, []).append(case)
    return groups


def check_test_split_allowed(args) -> None:
    if args.split != "test":
        return
    from freeze import verify_freeze

    if not args.confirm_frozen:
        raise SystemExit("REFUSED: the held-out test split needs --confirm-frozen (open it once, after the freeze).")
    problems = verify_freeze()
    if problems:
        raise SystemExit(f"REFUSED: freeze manifest does not match the current tree: {problems[:5]}")


def real_provider_factory(config: AppConfig):
    pacers: dict[str, RequestPacer] = {}
    cache = ResponseCache(config.cache.directory) if config.cache.enabled else None

    def factory(model_key: str) -> OpenAIChatProvider:
        entry = config.llm_for(model_key)
        pacer = None if entry.local else pacers.setdefault(entry.base_url, RequestPacer(config.budget.rpm))
        return OpenAIChatProvider(entry, cache=cache, pacer=pacer)

    return factory


async def run_arm(args) -> int:
    base = AppConfig.load(ROOT / "config.toml")
    arm, ablation = args.arm, args.ablate
    if arm == "Adaptive-C" and not args.mock:
        pilot = ROOT / "results" / "adaptive" / "tier1_pilot.json"
        if not pilot.exists() or json.loads(pilot.read_text(encoding="utf-8")).get("decision") != "GO":
            raise SystemExit("REFUSED: Adaptive-C needs a recorded Tier 1 pilot decision of GO (scripts/tier1_pilot.py).")
    tag = (arm + (f"__{ablation}" if ablation else "") + ("__mutants" if args.mutants else "") + ("__rules_off" if args.rules_off else "")
           + ("__holdout" if args.holdout_rules else "") + (f"__budget{args.budget}" if args.budget else "") + ("__mock" if args.mock else ""))
    out_dir = Path(args.out) / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    config = arm_config(base, arm, ablation, out_dir)
    if args.rules_off or args.holdout_rules:
        # Blueprint 6.10: rules written by the study team could overlap with mutants. Report H1 with the held-out
        # rules disabled at runtime, and with all rules off.
        payload = json.loads(Path(config.rules.rules_path).read_text(encoding="utf-8"))
        held = set(json.loads(Path(args.holdout_rules).read_text(encoding="utf-8"))["held_out_rule_ids"]) if args.holdout_rules else set()
        payload["rules"] = [] if args.rules_off else [r for r in payload["rules"] if r["id"] not in held]
        variant = out_dir / "rules_runtime.json"
        variant.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        config.rules.rules_path = str(variant)
    if args.budget:
        config.budget.tokens_per_case = args.budget
    cases = load_cases(args.split, args.files, args.mutants)[: args.limit]
    mutant_meta = {}
    if args.mutants:
        mutant_meta = {json.loads(l)["case"]["case_id"]: json.loads(l) for l in Path(args.mutants).open(encoding="utf-8") if l.strip()}
    pending = [c for c in cases if not (out_dir / f"{c.case_id}.json").exists()]
    print(f"{tag}: {len(cases)} selected, {len(pending)} to run", flush=True)

    if args.mock:
        server = MockServer(MockScenario(chaos=args.mock_chaos), seed=7)
        factory = mock_provider_factory(server)
        config.retrieval.enabled = config.retrieval.enabled and Path(config.retrieval.kb_dir, "atoms.jsonl").exists()
    else:
        factory = real_provider_factory(config)
    stale = stale_outcomes(out_dir, config.config_hash()) if config.orchestration.mode == "adaptive" or arm in METHODS else []
    if stale:
        raise SystemExit(f"REFUSED: {len(stale)} result(s) in {out_dir} were made with other settings, e.g. {stale[:3]}. "
                         "Move that folder away, or choose a new folder with --out.")
    state = EvolutionState.model_validate_json(FROZEN_STATE.read_text(encoding="utf-8")) if FROZEN_STATE.exists() else initial_state(config)

    knowledge_base = None
    if config.retrieval.enabled:
        from evomdt.retrieval import KnowledgeBase

        knowledge_base = KnowledgeBase(config.retrieval)
    fixed = EvoMDTSystem(config, provider_factory=factory, knowledge_base=knowledge_base) if config.orchestration.mode == "fixed" and arm not in METHODS else None
    comparison = BaselineSystem(config, factory, knowledge_base, state) if arm in METHODS else None
    adaptive = AdaptiveEvoMDT(config, provider_factory=factory, knowledge_base=knowledge_base) if config.orchestration.mode == "adaptive" else None
    gate = asyncio.Semaphore(args.concurrency)
    failures: dict[str, str] = {}
    started = time.perf_counter()

    async def one(case: CaseDossier) -> None:
        async with gate:
            meta = mutant_meta.get(case.case_id, {})
            try:
                t0 = time.perf_counter()
                if comparison is not None:
                    payload = await comparison.run_case(case, arm)
                elif fixed is not None:
                    result = await fixed.run_case(case, persist=False, state=state)
                    payload = json.loads(result.model_dump_json())
                    payload["kind"] = "fixed"
                else:
                    outcome = await adaptive.run_case(case, state=state)
                    payload = json.loads(outcome.model_dump_json())
                    payload["kind"] = "adaptive"
                payload.update({"arm": arm, "ablation": ablation, "case_id": case.case_id, "mutant": meta.get("mutant"),
                                "wall_seconds_total": round(time.perf_counter() - t0, 3), "mock": args.mock})
                (out_dir / f"{case.case_id}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
            except Exception as exc:  # Recorded and retried on the next run; never silently dropped.
                failures[case.case_id] = f"{type(exc).__name__}: {str(exc)[:300]}"
                LOGGER.warning("%s failed: %s", case.case_id, failures[case.case_id])

    # Cases that hide a source class (M2) share one knowledge base with the rest, so they run as their own group.
    # Hiding it per case left it hidden for every M1 and control case that followed.
    for hidden, group in group_by_hidden_sources(pending, mutant_meta).items():
        if knowledge_base is not None:
            knowledge_base.disabled[:] = False
            if hidden:
                knowledge_base.disable(source_types=set(hidden))
        await asyncio.gather(*(one(c) for c in group))
    failure_path = out_dir / "failures.json"
    existing = json.loads(failure_path.read_text(encoding="utf-8")) if failure_path.exists() else {}
    existing = {k: v for k, v in existing.items() if not (out_dir / f"{k}.json").exists()}
    existing.update(failures)
    failure_path.write_text(json.dumps(existing, indent=1), encoding="utf-8")
    print(f"done: {len(pending) - len(failures)} ok, {len(failures)} failed, wall {time.perf_counter() - started:.0f}s", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--ablate", choices=sorted(ABLATIONS))
    parser.add_argument("--split", choices=["development", "calibration", "test"], default="development")
    parser.add_argument("--files", nargs="+", help="Case files under data/paper_eval instead of a split.")
    parser.add_argument("--mutants", help="JSONL from scripts/build_mutations.py.")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--budget", type=int, help="Override budget.tokens_per_case.")
    parser.add_argument("--rules-off", action="store_true", help="Run with no deterministic safety rules (H1 sensitivity).")
    parser.add_argument("--holdout-rules", help="results/adaptive/mutation_holdout_rules.json: disable these rules at runtime.")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--confirm-frozen", action="store_true")
    parser.add_argument("--mock", action="store_true", help="Offline MockServer backend (no scientific result).")
    parser.add_argument("--mock-chaos", type=float, default=0.0)
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    if args.ablate and not args.arm.startswith("Adaptive"):
        parser.error("--ablate applies to the Adaptive arms only")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    load_env_file(ROOT / ".env")
    check_test_split_allowed(args)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return asyncio.run(run_arm(args))


if __name__ == "__main__":
    sys.exit(main())
