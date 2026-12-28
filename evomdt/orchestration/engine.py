"""AdaptiveEvoMDT: blocks 1-6 of the target architecture (blueprint Figure 3). The only path to RELEASED.

profile -> C/R/U score -> minimum safe team -> task DAG + SRB admission -> specialists (plan-aware Safety,
evidence by need) -> four-condition gate with remediation -> Coordinator (compact handoff) -> barrier-3
release review -> ``release.finalize``. Every run ends with exactly one of RELEASED, HUMAN_REVIEW or DEFERRED.

Scope: oncology plan tasks (``task_type == "plan_eval"``), the paper's primary endpoint. MCQ and short-answer
benchmarks run on the fixed pipeline (see docs/adaptive/04_deviations.md).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..config import AppConfig, RetrievalConfig
from ..evolution import initial_state
from ..llm import ChatMessage, OpenAIChatProvider, ResponseCache, parse_json_content
from ..models import AgentOutput, CaseDossier, CoordinatorOutput, EvolutionState
from ..normalization import normalize_agent_output_payload, normalize_coordinator_output_payload
from ..pipeline import _bind_citations, _bind_output_citations
from ..prompts import build_user_prompt, case_prompt_payload
from ..retrieval import CANCER_TAGS, KnowledgeBase, retrieve_for_role
from .audit import AuditLog, plan_hash
from .calibration import Calibrator
from .dag import Task, TaskDAG, build_plan_dag, llm_task
from .evidence import EvidenceEngine, EvidenceLedger, evidence_coverage, therapy_actions
from .gate import GateInput, action_agreement, calibrated_confidence, evaluate_gate, specialist_signals, text_agreement
from .gateway import LLMGateway
from .handoff import PlanSelection, compact_handoff, full_handoff, merge_plan, pac_scores, resolve_selection
from .lexicon import Lexicon
from .profiling import build_profile, load_red_flags
from .prompting import (
    RECONSULT_TASK,
    RELEASE_REVIEW_SCHEMA,
    RELEASE_REVIEW_TASK,
    SAFETY_REVIEW_TASK,
    SUPPORT_CHECK_SYSTEM,
    coordinator_system_prompt,
    peer_context_plan,
    reconsult_context,
    render_plan,
    render_plan_lines,
    render_rule_findings,
    specialist_system_prompt,
    TEAM_ACTIONS_TASK,
    parse_support_judgements,
    support_check_prompt,
)
from .release import finalize
from .remediation import max_llm_calls, next_remedy
from .resources import Deadline, RequestPacer, ResourceMonitor
from .router import TierRouter, forbidden_texts, privacy_payload
from .safety import (
    RuleSet,
    apply_structured_guardrail,
    barrier1_constraints,
    build_verdict,
    coordinator_diff,
    normalize_actions,
    render_constraints,
)
from .scheduler import BudgetExhausted, BudgetLedger, Scheduler
from .schemas import (
    CaseProfile,
    Constraint,
    GateReport,
    RoutingScore,
    RunOutcome,
    SafetyBlock,
    SafetyVerdict,
    StructuredAction,
    SupportJudgement,
    TeamDecision,
)
from .scoring import RiskRatchet, score_case
from .selection import select_team

LOGGER = logging.getLogger("evomdt.adaptive")
ROLE_NEEDS = {
    "treatment": {"treatment", "diagnostic"},
    "safety": {"safety", "treatment"},
    "monitoring": {"monitoring", "treatment"},
    "diagnostic": {"diagnostic"},
}


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5).stdout.strip() or "unknown"
    except Exception:  # Not a git checkout, or git missing: record that rather than fail the run.
        return "unknown"


def _file_hash(path: str | Path) -> str | None:
    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


@dataclass
class RunState:
    case: CaseDossier
    profile: CaseProfile
    score: RoutingScore
    ratchet: RiskRatchet
    team: TeamDecision
    dag: TaskDAG
    weights: dict[str, float]
    refinements: dict[str, list[str]]
    constraints: list[Constraint] = field(default_factory=list)
    role_evidence: dict[str, list[str]] = field(default_factory=dict)
    retrieval_coverage: float | None = None
    outputs: dict[str, AgentOutput] = field(default_factory=dict)
    first_round: dict[str, list[StructuredAction]] = field(default_factory=dict)
    first_outputs: dict[str, AgentOutput] = field(default_factory=dict)  # For text agreement (first round only).
    role_actions: dict[str, list[StructuredAction]] = field(default_factory=dict)
    plan: list[StructuredAction] = field(default_factory=list)  # Treatment's current plan (reviewed at the gate).
    verdict: SafetyVerdict | None = None
    verdicts: list[SafetyVerdict] = field(default_factory=list)
    also_shown: list[StructuredAction] = field(default_factory=list)  # Other agents' actions the current verdict's review saw.
    carried: list[SafetyBlock] = field(default_factory=list)
    gate_reports: list[GateReport] = field(default_factory=list)
    gate_failed: list[str] = field(default_factory=list)
    used_remedies: set[str] = field(default_factory=set)
    gate_round: int = 0
    remedy_counter: int = 0
    final_plan: list[StructuredAction] = field(default_factory=list)
    final_verdict: SafetyVerdict | None = None
    coordinator: CoordinatorOutput | None = None
    fallback_used: bool = False
    human_review: list[str] = field(default_factory=list)
    unexplained_changes: list[dict] = field(default_factory=list)


class AdaptiveEvoMDT:
    """Adaptive, resource-aware and safety-gated orchestration. ``EvoMDTSystem`` remains the fixed baseline."""

    def __init__(
        self,
        config: AppConfig,
        provider_factory: Callable[[str], Any] | None = None,
        knowledge_base: KnowledgeBase | None = None,
        *,
        calibrator: Calibrator | None = None,
        resource_monitor: ResourceMonitor | None = None,
        pilot_roles: set[str] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.config = config
        self.lexicon = Lexicon.load(config.rules.lexicon_path)
        self.rules = RuleSet.load(config.rules.rules_path)
        self.red_flags = load_red_flags(config.rules.red_flags_path)
        self.knowledge_base = knowledge_base
        if self.knowledge_base is None and config.retrieval.enabled:
            retrieval = RetrievalConfig(**{**config.retrieval.model_dump(), "kb_dir": config.evidence.kb_dir or config.retrieval.kb_dir})
            self.knowledge_base = KnowledgeBase(retrieval)
        self.calibrator = calibrator
        if self.calibrator is None and config.gate.calibration_path and Path(config.gate.calibration_path).exists():
            self.calibrator = Calibrator.load(config.gate.calibration_path)
        self.resource_monitor = resource_monitor or ResourceMonitor()
        self.pilot_roles = pilot_roles or set()
        self._pacers: dict[str, RequestPacer] = {}
        self.provider_factory = provider_factory or self._default_provider_factory
        self._clock = clock

    def _default_provider_factory(self, model_key: str) -> OpenAIChatProvider:
        entry = self.config.llm_for(model_key)
        pacer = None
        if not entry.local:  # One pacer per hosted endpoint: the limit is per account, across models.
            pacer = self._pacers.setdefault(entry.base_url, RequestPacer(self.config.budget.rpm))
        cache = ResponseCache(self.config.cache.directory) if self.config.cache.enabled else None
        return OpenAIChatProvider(entry, cache=cache, pacer=pacer)

    # ------------------------------------------------------------------------------------------------
    async def run_case(self, case: CaseDossier, *, state: EvolutionState | None = None, run_id: str | None = None, persist: bool = True) -> RunOutcome:
        if case.task_type != "plan_eval":
            raise ValueError("AdaptiveEvoMDT runs oncology plan tasks; run MCQ and short-answer tasks on EvoMDTSystem.")
        started = time.perf_counter()
        run_id = run_id or f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{case.case_id}_{uuid.uuid4().hex[:6]}"
        audit_path = Path(self.config.orchestration.audit_dir) / f"{run_id}.jsonl" if persist else None
        audit = AuditLog(audit_path)
        cfg, budget = self.config, self.config.budget
        state = state or initial_state(cfg)
        kb_manifest = getattr(self.knowledge_base, "manifest_path", None)
        audit.append(
            "run_start", case_id=case.case_id, run_id=run_id, git_commit=_git_commit(), config_hash=cfg.config_hash(),
            kb_manifest_hash=_file_hash(kb_manifest) if kb_manifest else None, rules_sha256=self.rules.sha256,
            lexicon_sha256=_file_hash(cfg.rules.lexicon_path), budget=budget.model_dump(), seed=cfg.llm_for(cfg.tier2_key).seed,
            orchestration=cfg.orchestration.model_dump(), calibrator=self.calibrator.method if self.calibrator else None,
        )
        deadline = Deadline(budget.deadline_seconds, clock=self._clock)
        ledger = BudgetLedger(remaining=budget.tokens_per_case)
        gateway = LLMGateway(cfg, self.provider_factory, audit, ledger,
                             forbidden_texts=forbidden_texts(case) if cfg.orchestration.privacy_mode else None)
        router = TierRouter(cfg, pilot_roles=self.pilot_roles)

        # Blocks 1-3: profile, score, team, DAG.
        profile = build_profile(case, self.lexicon, self.red_flags)
        audit.append("profile", facts=len(profile.facts), conditions=profile.conditions, negated=profile.negated_conditions,
                     critical_missing=profile.critical_missing, conflicts=profile.conflicts, red_flags=[f.model_dump() for f in profile.red_flags],
                     drugs=profile.drugs_mentioned, evidence_needs=[n.need_id for n in profile.evidence_needs])
        score = score_case(profile, cfg.scoring)
        audit.append("score", **score.model_dump())
        team = select_team(profile, score, mode=cfg.orchestration.team, cascade=router.cascade)
        audit.append("team", selected=team.selected, skipped=team.skipped, reasons=team.reasons, needs=team.needs, tiers=team.tiers)
        dag = build_plan_dag(team, budget, plan_aware=cfg.orchestration.plan_aware,
                             support_check_llm=cfg.evidence.support_check == "llm" and self.knowledge_base is not None,
                             handoff=cfg.orchestration.handoff, safety_sees_team=cfg.orchestration.release_review == "if_changed")
        if cfg.orchestration.team == "full":  # Fixed-team arm (B2-L): every specialist is part of the mandatory path.
            for role in ("diagnostic", "monitoring"):
                if role in dag.tasks:
                    dag.tasks[role] = Task(**{**dag.tasks[role].__dict__, "mandatory": True})
        audit.append("plan_dag", tasks=dag.describe())
        st = RunState(case=case, profile=profile, score=score, ratchet=RiskRatchet(score), team=team, dag=dag,
                      weights=dict(state.role_weights), refinements={k: list(v) for k, v in state.prompt_refinements.items()})

        common = dict(routing=score, team=team)
        if not ledger.admit_case(dag.mandatory):
            audit.append("defer", reserve=ledger.reserve, remaining=ledger.remaining, reason="mandatory path cannot be funded at intake")
            return self._finish(st, audit, gateway, started, run_id, deferred=f"budget {budget.tokens_per_case} cannot fund the mandatory reserve {ledger.reserve}", **common)
        audit.append("admit", reserve=ledger.reserve, remaining=ledger.remaining)

        engine = _Run(self, st, audit, gateway, router, ledger, deadline)
        scheduler = Scheduler(ledger, max_parallel=budget.max_parallel, deadline=deadline, on_event=lambda kind, p: audit.append(f"sched_{kind}", **p))
        result = await scheduler.run(dag, engine.run_task)

        for role in ("diagnostic", "monitoring"):
            if role in team.selected and role not in result.done:
                why = result.failed.get(role) or "refused by the budget"
                st.human_review.append(f"selected role {role} did not run ({why}); its clinical need is unmet")
        if result.deferred_reason:
            return self._finish(st, audit, gateway, started, run_id, deferred=result.deferred_reason, **common)
        failed_mandatory = [t for t in result.failed if dag.tasks[t].mandatory]
        if "coordinator" in failed_mandatory:
            st.fallback_used = True
            st.final_plan = engine.handoff_plan()
            audit.append("fallback", reason=result.failed["coordinator"], plan_hash=plan_hash(st.final_plan))
            return self._finish(st, audit, gateway, started, run_id, **common)
        if failed_mandatory:
            reason = "; ".join(f"{t}: {result.failed[t]}" for t in failed_mandatory)
            return self._finish(st, audit, gateway, started, run_id, deferred=f"mandatory task failed: {reason}", **common)
        return self._finish(st, audit, gateway, started, run_id, **common)

    def _finish(self, st: RunState, audit: AuditLog, gateway: LLMGateway, started: float, run_id: str, *, deferred: str | None = None, **extra) -> RunOutcome:
        plan = st.final_plan or st.plan
        outcome = finalize(
            run_id=run_id, case_id=st.case.case_id, plan=plan, verdict=st.final_verdict, gate_passed=not st.gate_failed,
            fallback_used=st.fallback_used, deferred_reason=deferred,
            human_review_reasons=[*([f"gate failed: {st.gate_failed}"] if st.gate_failed else []), *st.human_review],
            gate_reports=st.gate_reports, rounds=max(1, st.gate_round), llm_calls=gateway.stats.calls,
            total_tokens=gateway.stats.tokens, hosted_tokens=gateway.stats.hosted_tokens,
            wall_seconds=round(time.perf_counter() - started, 3),
            final_answer=(st.coordinator.final_answer if st.coordinator else ""),
            **extra,
        )
        outcome.response_text = render_outcome(st, outcome)
        audit.append("release", status=outcome.status, plan_hash=outcome.plan_hash, verdict_plan_hash=outcome.verdict_plan_hash,
                     reasons=outcome.reasons, citations=outcome.citations, total_tokens=outcome.total_tokens,
                     hosted_tokens=outcome.hosted_tokens, llm_calls=outcome.llm_calls, wall_seconds=outcome.wall_seconds,
                     risk_history=st.ratchet.history, tokens_by_task=gateway.stats.by_task)
        outcome.audit_head = audit.head
        if audit.path is not None:
            outcome.audit_path = str(audit.path)
            audit.path.with_suffix(".outcome.json").write_text(outcome.model_dump_json(indent=1), encoding="utf-8")
        return outcome


class _Run:
    """Task runners for one case. Kept separate so ``AdaptiveEvoMDT`` itself holds no per-case state."""

    def __init__(self, system: AdaptiveEvoMDT, st: RunState, audit: AuditLog, gateway: LLMGateway, router: TierRouter, ledger: BudgetLedger, deadline: Deadline):
        self.system, self.st, self.audit, self.gateway, self.router, self.ledger, self.deadline = system, st, audit, gateway, router, ledger, deadline
        self.cfg = system.config
        self.lexicon = system.lexicon
        self.ledger_evidence = EvidenceLedger()
        cancer = CANCER_TAGS.get((st.case.cancer_type or "").lower())
        self.evidence = EvidenceEngine(system.knowledge_base, self.cfg.evidence, self.ledger_evidence, audit, cancer=cancer, lexicon=self.lexicon)

    # --- dispatch -------------------------------------------------------------------------------------
    async def run_task(self, task: Task) -> Any:
        handler = {
            "profile": self._noop, "retrieve": self._retrieve, "constraints": self._constraints, "diagnostic": self._diagnostic,
            "treatment": self._treatment, "monitoring": self._monitoring, "safety_review": self._safety_review,
            "support_check": self._support_check, "gate": self._gate, "coordinator": self._coordinator,
            "safety_release": self._safety_release, "release": self._noop,
        }.get(task.id)
        if handler is None:
            raise KeyError(f"no runner for task {task.id}")
        return await handler(task)

    async def _noop(self, task: Task) -> None:
        return None

    # --- evidence -------------------------------------------------------------------------------------
    async def _retrieve(self, task: Task) -> None:
        st, kb = self.st, self.system.knowledge_base
        if kb is None:
            self.audit.append("retrieval", trigger="none", reason="retrieval disabled; evidence condition will fail")
            return
        if self.cfg.orchestration.retrieval == "per_role":
            for role in [r for r in st.team.selected if r != "coordinator"]:
                hits = await asyncio.to_thread(retrieve_for_role, kb, st.case, role, self.cfg.retrieval.top_k)
                for rank, hit in enumerate(hits):
                    self.ledger_evidence.add(hit, round_no=1, trigger="per_role", query=f"role:{role}", need_id=None, rank=rank)
                st.role_evidence[role] = [h.evidence_id for h in hits]
            return
        needs = [n for n in st.profile.evidence_needs if n.role in st.team.selected]
        target = self.cfg.gate.for_level(st.ratchet.level).evidence
        state = await asyncio.to_thread(self.evidence.sufficiency_loop, needs, st.ratchet.level, target)
        st.retrieval_coverage = state.coverage
        for role in st.team.selected:
            wanted = ROLE_NEEDS.get(role, {role})
            ids: list[str] = []
            for need in needs:
                if need.role in wanted:
                    ids += [s.evidence_id for s in state.results.get(need.need_id, [])]
            st.role_evidence[role] = list(dict.fromkeys(ids))

    async def _constraints(self, task: Task) -> None:
        self.st.constraints = barrier1_constraints(self.st.profile, self.system.rules, self.lexicon)
        self.audit.append("constraints", barrier=1, constraints=[c.model_dump() for c in self.st.constraints])

    # --- specialists ----------------------------------------------------------------------------------
    def _payload(self, model_key: str) -> tuple[dict | None, list[str]]:
        if self.cfg.orchestration.privacy_mode and not self.gateway.is_local(model_key):
            payload = privacy_payload(self.st.case, self.st.profile)
            return payload, sorted(payload)
        return None, ["full_dossier"]

    async def _call_specialist(self, task: Task, role: str, *, peer: str | None = None, extra_task: str | None = None, evidence_ids: list[str] | None = None,
                               schema: str | None = None, render_chars: int | None = None) -> AgentOutput:
        st = self.st
        sample = self.system.resource_monitor.sample() if self.router.cascade else None
        route = self.router.route(role, st.ratchet.level, resources=sample)
        payload, fields = self._payload(route.model_key)
        has_kb = self.system.knowledge_base is not None
        ids = evidence_ids if evidence_ids is not None else st.role_evidence.get(role, [])
        evidence_text = self.ledger_evidence.render(ids, task.id, render_chars or self.cfg.evidence.render_chars) if has_kb else None
        system = specialist_system_prompt(st.case, role, st.refinements.get(role, []), with_evidence=has_kb, task=extra_task, schema=schema)
        user = build_user_prompt(st.case, role, evidence_text, peer_context=peer, case_payload=payload)  # type: ignore[arg-type]
        messages = [ChatMessage(role="system", content=system), ChatMessage(role="user", content=user)]
        parser = lambda content: AgentOutput.model_validate(normalize_agent_output_payload(parse_json_content(content), role))  # noqa: E731
        self.audit.append("route", task=task.id, role=role, model_key=route.model_key, tier=route.tier, reason=route.reason)
        trace, _ = await self.gateway.call(task, messages, parser, model_key=route.model_key, purpose=role, egress_fields=fields)
        output = AgentOutput.model_validate(trace.parsed)
        output.role = role  # type: ignore[assignment]
        dropped = _bind_output_citations(output, self.ledger_evidence.snippets) if has_kb else 0
        for holder in output.required_actions:
            holder.citations, extra_dropped = _bind_citations(holder.citations, self.ledger_evidence.snippets)
            dropped += extra_dropped
        self.audit.append("agent_output", task=task.id, role=role, tier=route.tier, model=trace.model_name,
                          dropped_citations=dropped, output=output.model_dump(mode="json"))
        return output

    def _structured(self, output: AgentOutput, role: str, prefix: str) -> list[StructuredAction]:
        return normalize_actions(output.candidate_actions, self.lexicon, prefix=prefix, owner_role=role)

    async def _diagnostic(self, task: Task) -> None:
        output = await self._call_specialist(task, "diagnostic")
        self._record(output, "diagnostic", "d1_")

    def _record(self, output: AgentOutput, role: str, prefix: str, *, first_round: bool = True) -> list[StructuredAction]:
        actions = self._structured(output, role, prefix)
        self.st.outputs[role] = output
        self.st.role_actions[role] = actions
        if first_round:
            self.st.first_round.setdefault(role, actions)
            self.st.first_outputs.setdefault(role, output)
        return actions

    async def _treatment(self, task: Task, *, replace_note: str | None = None, prefix: str = "t1_") -> None:
        st = self.st
        parts = [f"Pre-planning safety constraints (barrier 1, deterministic):\n{render_constraints(st.constraints)}"]
        if "diagnostic" in st.outputs:
            parts.append(f"Diagnostic agent summary: {st.outputs['diagnostic'].summary}")
        if replace_note:
            parts.append(replace_note)
        output = await self._call_specialist(task, "treatment", peer="\n\n".join(parts))
        st.plan = self._record(output, "treatment", prefix, first_round=replace_note is None)

    async def _monitoring(self, task: Task) -> None:
        peer = peer_context_plan(self.st.plan, "Treatment plan to follow up") if self.cfg.orchestration.plan_aware else None
        output = await self._call_specialist(task, "monitoring", peer=peer)
        self._record(output, "monitoring", "m1_")

    async def _safety_review(self, task: Task, *, prefix: str = "s") -> SafetyVerdict:
        st = self.st
        plan_aware = self.cfg.orchestration.plan_aware
        pre = build_verdict(st.plan, st.profile, self.system.rules, self.lexicon, barrier=2, agent_output=None)
        peer = None
        shown: list[StructuredAction] = []
        review_task = SAFETY_REVIEW_TASK if plan_aware else None
        if plan_aware:
            parts = [peer_context_plan(st.plan), render_rule_findings(pre), "Barrier-1 constraints:\n" + render_constraints(st.constraints)]
            if self.cfg.orchestration.release_review == "if_changed":
                shown = [a for role in ("diagnostic", "monitoring") for a in st.role_actions.get(role, [])]
                if shown:
                    parts.append("Actions from other agents:\n" + render_plan(shown))
                    review_task = f"{SAFETY_REVIEW_TASK} {TEAM_ACTIONS_TASK}"
            peer = "\n\n".join(parts)
        evidence_ids = list(dict.fromkeys(st.role_evidence.get("safety", []) + [e for a in st.plan for e in a.evidence_ids]))
        output = await self._call_specialist(task, "safety", peer=peer, extra_task=review_task, evidence_ids=evidence_ids)
        st.outputs["safety"] = output
        # Safety's required mitigations name the drugs it accepted ("screen HBV before rituximab"), so they count
        # toward agreement; its avoid actions feed the polarity check.
        st.role_actions["safety"] = normalize_actions([*output.candidate_actions, *output.required_actions], self.lexicon, prefix=f"{prefix}_", owner_role="safety")
        st.first_round.setdefault("safety", st.role_actions["safety"])
        st.first_outputs.setdefault("safety", output)
        verdict = build_verdict(st.plan, st.profile, self.system.rules, self.lexicon, barrier=2, agent_output=output,
                                model_name=task.id, tier=2, carried_blocks=st.carried, also_shown=shown)
        st.also_shown = shown
        self._store_verdict(verdict, task.id)
        return verdict

    def _store_verdict(self, verdict: SafetyVerdict, task_id: str) -> None:
        st = self.st
        st.verdict = verdict
        st.verdicts.append(verdict)
        known = {(tuple(b.concepts), b.reason) for b in st.carried}
        st.carried += [b for b in verdict.blocks if b.source == "agent" and (tuple(b.concepts), b.reason) not in known]
        self.audit.append("safety_verdict", task=task_id, barrier=verdict.barrier, plan_hash=verdict.plan_hash,
                          blocks=[b.model_dump() for b in verdict.blocks], flags=[f.model_dump() for f in verdict.flags],
                          required=[r.text for r in verdict.required_actions], missing_required=verdict.missing_required,
                          rules_checked=len(verdict.rules_checked), rules_complete=verdict.rules_complete, agent_reviewed=verdict.agent_reviewed,
                          derived_from=verdict.derived_from)

    # --- support check ----------------------------------------------------------------------------------
    async def _support_check(self, task: Task | None, *, actions: list[StructuredAction] | None = None, widen: bool = False, trigger: str = "plan_gap") -> None:
        st = self.st
        targets = actions if actions is not None else (therapy_actions(st.plan) or st.plan)
        if not targets or self.system.knowledge_base is None:
            return
        found = await asyncio.to_thread(self.evidence.plan_gap, targets, trigger=trigger, widen=widen) if self.cfg.evidence.plan_gap else {}
        pairs: list[dict[str, str]] = []
        # Same action, same text, temperature 0: a pair the LLM has judged is never sent again.
        judged = {(j.action_id, j.evidence_id) for j in self.ledger_evidence.support if j.method == "llm"}
        for action in targets:
            candidates = list(dict.fromkeys(action.evidence_ids + [s.evidence_id for s in found.get(action.action_id, [])[:3]]))
            for evidence_id in [e for e in candidates if (action.action_id, e) not in judged][:4]:
                snippet = self.ledger_evidence.snippets.get(evidence_id)
                if snippet is not None:
                    pairs.append({"action_id": action.action_id, "action": action.text, "evidence_id": evidence_id,
                                  "evidence": snippet.text[: self.cfg.evidence.render_chars], "source_type": snippet.source_type})
        if not pairs:
            return
        by_id = {a.action_id: a for a in targets}
        lexical = {}
        for pair in pairs:
            lexical[(pair["action_id"], pair["evidence_id"])] = await asyncio.to_thread(
                self.evidence.lexical_support, by_id[pair["action_id"]], self.ledger_evidence.snippets[pair["evidence_id"]])
        judgements: list[SupportJudgement] = []
        # Text that neither names the action's concept nor is on topic counts as unsupported without an LLM call. The
        # shortcut runs in that direction only: the lexical check is too generous to be trusted for "supported".
        to_judge = [p for p in pairs if lexical[(p["action_id"], p["evidence_id"])] != "unsupported"]
        if self.cfg.evidence.support_check == "llm" and task is not None and to_judge:
            route = self.router.route("support_check", st.ratchet.level)
            messages = [ChatMessage(role="system", content=SUPPORT_CHECK_SYSTEM), ChatMessage(role="user", content=support_check_prompt(to_judge))]
            try:
                trace, _ = await self.gateway.call(
                    task, messages, lambda content: parse_support_judgements(parse_json_content(content)), model_key=route.model_key, purpose="support_check")
                allowed = {(p["action_id"], p["evidence_id"]) for p in to_judge}
                for action_id, evidence_id, verdict in trace.parsed:
                    if (action_id, evidence_id) in allowed and verdict in {"supported", "partial", "unsupported"}:  # Fabricated pairs are ignored.
                        judgements.append(SupportJudgement(action_id=action_id, evidence_id=evidence_id, verdict=verdict, method="llm"))
            except BudgetExhausted:
                raise
            except Exception as exc:  # A failed support call falls back to the lexical check; the failure is audited.
                self.audit.append("support_check_failed", error=f"{type(exc).__name__}: {str(exc)[:200]}")
        if judgements:  # The LLM ran: only the pre-screened pairs take a lexical verdict, always "unsupported".
            judgements += [SupportJudgement(action_id=a, evidence_id=e, verdict="unsupported", method="lexical") for (a, e), v in lexical.items() if v == "unsupported"]
        else:
            judgements = [SupportJudgement(action_id=a, evidence_id=e, verdict=v, method="lexical") for (a, e), v in lexical.items()]
        self.ledger_evidence.support += judgements
        self.audit.append("support_check", pairs=len(pairs), judgements=[j.model_dump() for j in judgements],
                          actions={a.action_id: a.text for a in targets})

    # --- gate and remediation ---------------------------------------------------------------------------
    def _gate_report(self, *, advance: bool = True) -> GateReport:
        st = self.st
        if advance:
            st.gate_round += 1
        others = {role: acts for role, acts in st.first_round.items() if role != "treatment"}
        avoid = {role: {c for a in acts if a.intent == "avoid" for c in self.lexicon.match(a.text).excluded + [x for x in a.concepts if not x.startswith("text:")]}
                 for role, acts in st.role_actions.items() if role != "treatment"}
        concept_agreement, polarity, agreement_detail = action_agreement(st.first_round.get("treatment", st.plan), others, avoid)
        # The recommend-versus-avoid polarity check stays concept-based: it is a safety signal, not the share.
        _, polarity_now, polarity_detail = action_agreement(st.plan, others, avoid)
        if self.cfg.gate.agreement_method == "text":
            agreement = text_agreement(st.first_outputs)  # Pre-registered definition (Appendix A), first round only.
        else:
            agreement = concept_agreement
        agreement_detail = {**agreement_detail, "method": self.cfg.gate.agreement_method, "concept_agreement": concept_agreement,
                            "disagreement_D": round(1 - agreement, 4)}
        signals = specialist_signals({r: o for r, o in st.outputs.items()}, agreement)
        confidence, method = calibrated_confidence(signals, self.system.calibrator)
        coverage, uncovered, support = evidence_coverage(st.plan, self.ledger_evidence)
        current = plan_hash(st.plan)
        verdict = st.verdict
        unresolved = verdict.unresolved_blocks(st.plan) if verdict else 0
        complete = bool(verdict and verdict.rules_complete and verdict.agent_reviewed)
        g = GateInput(risk=st.ratchet.level, calibrated_confidence=confidence, agreement=agreement, polarity_conflict=polarity_now,
                      evidence_coverage=coverage, uncovered_critical_actions=uncovered,
                      safety_plan_hash=verdict.plan_hash if verdict else None, current_plan_hash=current,
                      unresolved_blocks=unresolved, safety_complete=complete)
        thresholds = self.cfg.gate.for_level(st.ratchet.level)
        failed = evaluate_gate(g, thresholds, mode=self.cfg.orchestration.gate)
        report = GateReport(
            round=st.gate_round, risk_level=st.ratchet.level, confidence=confidence, agreement=agreement, polarity_conflict=polarity_now,
            evidence_coverage=coverage, uncovered_critical_actions=uncovered, safety_current=g.safety_plan_hash == current,
            unresolved_blocks=unresolved, thresholds=thresholds.model_dump(), failed=failed,
            signals={**signals, "confidence_method": method, "support": support, "agreement_detail": agreement_detail,
                     "polarity_detail": polarity_detail, "retrieval_coverage": st.retrieval_coverage},
        )
        return report

    async def _gate(self, task: Task) -> None:
        st = self.st
        if self.system.knowledge_base is not None and not self.ledger_evidence.support:
            await self._support_check(None)  # Lexical mode, or the optional LLM check was refused or failed.
        max_rounds = self.cfg.orchestration.max_rounds if self.cfg.orchestration.remediation else 1
        if not self.router.cascade:
            # Tier 2 only (decision 2026-11-08): "rerun Safety on Tier 2" and "escalate model" would repeat the same
            # call on the same model. Marking them used lets the ladder reach a remedy that can change something.
            st.used_remedies |= {"rerun_safety_tier2", "escalate_model"}
            self.audit.append("remediation_skipped", remedies=["rerun_safety_tier2", "escalate_model"], reason="Tier 2 only: no higher tier")
        while True:
            report = self._gate_report()
            verdict = st.verdict
            absolute = sum(1 for b in (verdict.blocks if verdict else []) if b.severity == "absolute")
            major_alerts = sum(1 for o in st.outputs.values() for a in o.risks_or_alerts if a.severity in {"absolute", "major"})
            low_conf = report.signals["lowest_confidence"] < 0.5
            if st.ratchet.after_execution(absolute_blocks=absolute, major_alerts=major_alerts, polarity_conflict=report.polarity_conflict, low_confidence=low_conf):
                self.audit.append("risk_escalation", level=st.ratchet.level, pathway=st.ratchet.pathway, history=st.ratchet.history[-1])
                report = self._gate_report(advance=False)  # Same round, re-evaluated at the (higher) thresholds.
            remedy = next_remedy(report.failed, st.used_remedies, report.round, max_rounds)
            report.next_action = remedy
            st.gate_reports.append(report)
            self.audit.append("gate", **report.model_dump())
            if remedy == "release":
                st.gate_failed = []
                return
            if remedy == "human_review":
                st.gate_failed = report.failed
                return
            st.used_remedies.add(remedy)
            applied = await self._apply_remedy(remedy, report)
            self.audit.append("remediation", remedy=remedy, applied=applied, round=report.round)

    def _remedy_task(self, role: str, cap_key: str, *, mandatory: bool, reason: str) -> Task | None:
        """New task for a remedy, added to the DAG (add-only) and funded through SRB."""
        st = self.st
        st.remedy_counter += 1
        task = llm_task(f"{role}_r{st.remedy_counter}", role, cap_key, self.cfg.budget, mandatory=mandatory, deps=("treatment",), round_no=st.gate_round + 1, reason=reason)
        task = Task(**{**task.__dict__, "external": True})
        if mandatory:
            st.dag.add(task, reason=reason)
            if not self.ledger.reserve_new(task):
                self.audit.append("budget_refused", task=task.id, reason="remedy cannot be funded on top of the mandatory reserve")
                return None
        else:
            if not self.ledger.can_dispatch(task):
                self.audit.append("budget_refused", task=task.id, reason="optional remedy refused by SRB")
                return None
            st.dag.add(task, reason=reason)
            self.ledger.hold(task)
        return task

    async def _run_remedy_task(self, task: Task, coro) -> bool:
        try:
            await coro
            return True
        except BudgetExhausted as exc:
            if task.mandatory:
                raise
            self.audit.append("budget_refused", task=task.id, reason=str(exc))
            return False
        except Exception as exc:  # A failed remedy does not hide: it is audited and the ladder moves on.
            self.audit.append("remedy_failed", task=task.id, error=f"{type(exc).__name__}: {str(exc)[:200]}")
            return False
        finally:
            self.ledger.settle(task)

    async def _remedy_support(self, reason: str, **kwargs) -> bool:
        """The lexical check spends no tokens, so the budget cannot refuse it."""
        if self.cfg.evidence.support_check == "lexical":
            await self._support_check(None, **kwargs)
            return True
        task = self._remedy_task("support_check", "support_check", mandatory=False, reason=reason)
        return bool(task) and await self._run_remedy_task(task, self._support_check(task, **kwargs))

    async def _apply_remedy(self, remedy: str, report: GateReport) -> bool:
        st = self.st
        if remedy == "rerun_safety_tier2":
            self.router.escalate("safety")
            task = self._remedy_task("safety", "safety", mandatory=True, reason="gate: safety failed; rerun Safety on the current plan")
            return bool(task) and await self._run_remedy_task(task, self._safety_review(task, prefix=f"s{st.remedy_counter}"))
        if remedy == "replace_blocked_action":
            blocked = [b for b in st.verdict.blocks] if st.verdict else []
            note = "Safety blocked part of your previous plan. Replace each blocked action with a safe alternative, keep all protective actions:\n" + "\n".join(
                f"- {', '.join(b.concepts)} ({b.severity}): {b.reason}" for b in blocked)
            treat = self._remedy_task("treatment", "treatment", mandatory=True, reason="gate: replace blocked action")
            if not treat or not await self._run_remedy_task(treat, self._treatment(treat, replace_note=note, prefix=f"t{st.remedy_counter}_")):
                return False
            safety = self._remedy_task("safety", "safety", mandatory=True, reason="new plan needs a fresh Safety verdict")
            if not safety or not await self._run_remedy_task(safety, self._safety_review(safety, prefix=f"s{st.remedy_counter}")):
                return False
            await self._remedy_support("support check for the replacement plan")
            return True
        if remedy in {"targeted_retrieval", "widen_source_types"}:
            support = report.signals.get("support", {})
            uncovered = [a for a in (therapy_actions(st.plan) or st.plan) if (support.get(a.action_id) or "unsupported") != "supported"]
            return await self._remedy_support(f"gate: evidence failed; {remedy}", actions=uncovered, widen=remedy == "widen_source_types", trigger="gate_remedy")
        if remedy == "targeted_reconsult":
            return await self._reconsult(report)
        if remedy == "escalate_model":
            weakest = min((r for r in st.outputs if r not in {"safety"}), key=lambda r: st.outputs[r].confidence, default=None)
            if weakest is None or not self.router.escalate(weakest):
                self.audit.append("remediation_skipped", remedy=remedy, reason="no lower-tier role to escalate (Tier 2 only)")
                return False
            task = self._remedy_task(weakest, weakest, mandatory=False, reason=f"escalate {weakest} to Tier 2")
            if not task:
                return False
            handler = {"diagnostic": self._diagnostic, "monitoring": self._monitoring}.get(weakest)
            return handler is not None and await self._run_remedy_task(task, handler(task))
        if remedy == "add_agent":
            missing = [r for r in ("diagnostic", "monitoring") if r not in st.outputs]
            if not missing:
                return False
            role = missing[0]
            task = self._remedy_task(role, role, mandatory=False, reason=f"gate: confidence failed; add skipped {role}")
            if not task:
                return False
            if role not in st.team.selected:
                st.team.selected.append(role)
            handler = self._diagnostic if role == "diagnostic" else self._monitoring
            return await self._run_remedy_task(task, handler(task))
        return False

    async def _reconsult(self, report: GateReport) -> bool:
        """Targeted re-consultation: only the roles in conflict, shown the claim and its evidence, never confidence.
        A changed position must cite a new evidence ID, or it is recorded as unexplained and not counted."""
        st = self.st
        conflicts = report.signals.get("polarity_detail", {}).get("conflicts", [])
        roles = sorted({c["role"] for c in conflicts if c["role"] in st.outputs and c["role"] != "safety"})
        if not roles:
            return False
        changed_any = False
        for role in roles:
            task = self._remedy_task(role, "reconsult", mandatory=False, reason=f"targeted re-consultation of {role}")
            if not task:
                continue
            before = st.outputs[role]
            disputed = [c for c in conflicts if c["role"] == role]
            claims = [{"action": a.text, "intent": a.intent, "evidence_ids": a.evidence_ids} for a in st.plan if any(a.action_id == c["action_id"] for c in disputed)]
            own = "; ".join(a.action for a in before.candidate_actions if a.stance == "avoid") or before.summary
            peer = reconsult_context(", ".join(sorted({x for c in disputed for x in c["concepts"]})), own, claims)

            async def call(task=task, role=role, peer=peer) -> AgentOutput:
                return await self._call_specialist(task, role, peer=peer, extra_task=RECONSULT_TASK)

            holder: dict[str, AgentOutput] = {}

            async def run(call=call, holder=holder):
                holder["out"] = await call()

            if not await self._run_remedy_task(task, run()):
                continue
            after = holder["out"]
            old_ids = {c.evidence_id for a in before.candidate_actions for c in a.citations}
            new_ids = {c.evidence_id for a in after.candidate_actions for c in a.citations} - old_ids
            if new_ids:
                st.outputs[role] = after
                st.role_actions[role] = self._structured(after, role, f"{role[0]}r{st.remedy_counter}_")
                changed_any = True
            else:
                st.unexplained_changes.append({"role": role, "reason": "position change without a new evidence ID is not counted"})
                self.audit.append("reconsult_unexplained", role=role)
        return changed_any

    # --- coordinator and release -----------------------------------------------------------------------
    def handoff_plan(self) -> list[StructuredAction]:
        """Treatment's plan, Safety's required mitigations (code-added, never optional), and other roles' actions."""
        st = self.st
        required = list(st.verdict.required_actions) if st.verdict else []
        extra = {r: acts for r, acts in st.role_actions.items() if r in {"diagnostic", "monitoring"}}
        return merge_plan(list(st.plan) + required, extra)

    async def _coordinator(self, task: Task) -> None:
        st = self.st
        plan = self.handoff_plan()
        route = self.router.route("coordinator", st.ratchet.level)
        payload, fields = self._payload(route.model_key)
        case_payload = payload if payload is not None else case_prompt_payload(st.case)
        support = {a.action_id: self.ledger_evidence.support_of(a.action_id) for a in plan}
        consensus = pac_scores(plan, st.role_actions, st.outputs, st.weights, {k: v for k, v in support.items() if v})
        builder = compact_handoff if self.cfg.orchestration.handoff == "compact" else full_handoff
        body = builder(case_payload=case_payload, plan=plan, outputs=st.outputs, verdict=st.verdict, roles_skipped=st.team.skipped,
                       critical_missing=st.profile.critical_missing, conflicts=st.profile.conflicts, consensus=consensus,
                       support={k: v for k, v in support.items() if v})
        has_kb = self.system.knowledge_base is not None
        cited = [e for a in plan for e in a.evidence_ids]
        evidence_text = self.ledger_evidence.render(cited, task.id, self.cfg.evidence.coordinator_render_chars) if has_kb else None
        roles_ran = sorted(st.outputs)
        select = self.cfg.orchestration.coordinator_plan == "select"
        selection = PlanSelection()
        system = coordinator_system_prompt(st.case, st.refinements.get("coordinator", []), with_evidence=has_kb, roles_ran=roles_ran, roles_skipped=st.team.skipped, select=select)
        user = f"Role: coordinator\nSynthesize the handoff into the final plan.\n\n{json.dumps(body, ensure_ascii=False, indent=1)}"
        if evidence_text is not None:
            user += f"\n\nRetrieved evidence:\n{evidence_text or '(none cited)'}"
        messages = [ChatMessage(role="system", content=system), ChatMessage(role="user", content=user)]

        def parser(content: str) -> CoordinatorOutput:
            nonlocal selection
            payload = parse_json_content(content)
            if select:  # The final plan is built from the handoff actions, not from the Coordinator's text.
                selection = resolve_selection(payload, plan, self.lexicon)
                if not selection.actions:
                    raise ValueError(f"Coordinator selected no valid action (unknown IDs: {selection.unknown_ids})")
                payload = {**payload, "final_plan": [
                    {"action": a.text, "owner_role": a.owner_role, "rationale": a.rationale or a.origin, "priority": a.priority, "intent": a.intent,
                     "concepts": a.concepts, "condition": a.condition, "citations": [{"evidence_id": e} for e in a.evidence_ids]} for a in selection.actions]}
            return CoordinatorOutput.model_validate(normalize_coordinator_output_payload(payload, st.case))

        self.audit.append("handoff", mode=self.cfg.orchestration.handoff, chars=len(user), plan_actions=len(plan), consensus=consensus)
        trace, _ = await self.gateway.call(task, messages, parser, model_key=route.model_key, purpose="coordinator", egress_fields=fields)
        output = CoordinatorOutput.model_validate(trace.parsed)
        dropped = _bind_output_citations(output, self.ledger_evidence.snippets) if has_kb else 0
        if not output.final_plan:
            raise ValueError("Coordinator returned an empty final plan")
        st.coordinator = output
        if select:
            st.final_plan = selection.actions
            for action in st.final_plan:  # New actions may cite evidence that does not exist.
                action.evidence_ids = [e for e in action.evidence_ids if e in self.ledger_evidence.snippets] if has_kb else action.evidence_ids
            self.audit.append("plan_selection", selected=selection.selected, new=selection.new, omitted=selection.omitted, unknown_ids=selection.unknown_ids)
        else:
            st.final_plan = normalize_actions(output.final_plan, self.lexicon, prefix="f", origin="coordinator")
            for action, item in zip(st.final_plan, output.final_plan):
                action.owner_role = item.owner_role
        self.audit.append("agent_output", task=task.id, role="coordinator", model=trace.model_name, dropped_citations=dropped,
                          output=output.model_dump(mode="json"), final_plan_hash=plan_hash(st.final_plan))

    async def _safety_release(self, task: Task) -> None:
        """Barrier 3: re-run the rules on the final plan, apply the structured guardrail (re-adding any required
        mitigation the Coordinator dropped), then get a fresh Safety review of the exact plan to be released."""
        st = self.st
        final = list(st.final_plan)
        reviewed_hashes = {v.plan_hash: v for v in st.verdicts if v.agent_reviewed}
        required = list(st.verdict.required_actions) if st.verdict else []
        pre = build_verdict(final, st.profile, self.system.rules, self.lexicon, barrier=3, agent_output=None, carried_blocks=st.carried)
        pre.required_actions = [*pre.required_actions, *[r for r in required if r.origin == "safety_required"]]
        guarded = apply_structured_guardrail(final, pre, self.lexicon)
        self._audit_guardrail(guarded, barrier=3)
        final = guarded.actions
        verdict = reviewed_hashes.get(plan_hash(final))
        if verdict is None:
            carried = self._carry_reviewed_verdict(final)
            if carried is not None:
                final, verdict = carried
                self._store_verdict(verdict, f"{task.id}_unchanged")
        attempts = 0
        current_task: Task | None = task
        while verdict is None or verdict.plan_hash != plan_hash(final):
            if current_task is None:
                st.human_review.append("final plan changed after the last affordable Safety review")
                break
            attempts += 1
            peer = "\n\n".join([
                f"Final plan to release:\n{render_plan_lines(final)}",
                render_rule_findings(build_verdict(final, st.profile, self.system.rules, self.lexicon, barrier=3, agent_output=None, carried_blocks=st.carried)),
            ])
            # Short prompt (D37): the whole plan, dossier and rule findings, but evidence only for what can be blocked.
            label_ids = [e for a in final if a.blockable for e in a.evidence_ids] + [e for b in st.carried for e in b.evidence_ids] + st.role_evidence.get("safety", [])[:3]
            output = await self._call_specialist(current_task, "safety", peer=peer, extra_task=RELEASE_REVIEW_TASK, evidence_ids=list(dict.fromkeys(label_ids)),
                                                 schema=RELEASE_REVIEW_SCHEMA, render_chars=self.cfg.evidence.release_render_chars)
            verdict = build_verdict(final, st.profile, self.system.rules, self.lexicon, barrier=3, agent_output=output,
                                    model_name=current_task.id, tier=2, carried_blocks=st.carried)
            self._store_verdict(verdict, current_task.id)
            again = apply_structured_guardrail(final, verdict, self.lexicon)
            if plan_hash(again.actions) == plan_hash(final):
                break
            self._audit_guardrail(again, barrier=3)
            derived = self._derive_verdict(verdict, again.actions)
            final = again.actions
            if derived is not None:
                verdict = derived  # The only change is Safety's own verdict applied by code: no second review needed.
                self._store_verdict(verdict, f"{current_task.id}_derived")
                break
            if attempts >= 2:
                st.human_review.append("Safety kept changing the final plan; no verdict covers the last version")
                break
            if current_task is not task:
                self.ledger.settle(current_task)
            current_task = self._remedy_task("safety", "safety_release", mandatory=True, reason="final plan changed by Safety; fresh verdict needed")
        if current_task is not None and current_task is not task:
            self.ledger.settle(current_task)
        st.final_plan = final
        st.final_verdict = verdict

    def _carry_reviewed_verdict(self, final: list[StructuredAction]) -> tuple[list[StructuredAction], SafetyVerdict] | None:
        """Skip the LLM release review when the Coordinator left the content Safety reviewed unchanged (deviation D31).
        The rules still run on the exact final plan, and every decision is audited. None means a review is needed."""
        st = self.st
        if self.cfg.orchestration.release_review != "if_changed":
            return None
        verdict = st.verdict
        if not self.cfg.orchestration.plan_aware or verdict is None or not verdict.agent_reviewed or not verdict.rules_complete or verdict.plan_hash != plan_hash(st.plan):
            self.audit.append("release_review", skipped=False, changes=["no current Safety agent verdict on the reviewed plan"])
            return None
        reviewed = apply_structured_guardrail(st.plan, verdict, self.lexicon).actions  # The verdict applied: blocks out, requirements in.
        diff = coordinator_diff(final, reviewed, st.also_shown, self.lexicon)
        plan = [*final, *diff.restore]
        carried = None
        if not diff.changes:
            carried = self._derive_verdict(verdict, plan)
            if carried is None:
                diff.changes.append("the deterministic rules or an open block need a fresh review of the final plan")
        self.audit.append("release_review", skipped=carried is not None, changes=diff.changes, restored=[a.text for a in diff.restore],
                          new_passive=diff.new_passive, plan_hash=plan_hash(plan))
        return (plan, carried) if carried is not None else None

    def _derive_verdict(self, verdict: SafetyVerdict, derived_plan: list[StructuredAction]) -> SafetyVerdict | None:
        """Carry a verdict to the plan produced by applying that same verdict (its blocked actions removed, its
        protective requirements added), if the deterministic rules find nothing new there. Found necessary in the
        first live run: each release review added protective items, which changed the hash and demanded another
        review the budget could not fund. Any other change to the plan still needs a fresh review (I3)."""
        check = build_verdict(derived_plan, self.st.profile, self.system.rules, self.lexicon, barrier=3, agent_output=None, carried_blocks=self.st.carried)
        if check.flags or check.missing_required or verdict.unresolved_blocks(derived_plan) or check.unresolved_blocks(derived_plan):
            return None
        return verdict.model_copy(update={
            "plan_hash": plan_hash(derived_plan), "derived_from": verdict.plan_hash, "barrier": 3, "flags": check.flags,
            "missing_required": check.missing_required, "rules_checked": check.rules_checked, "rules_complete": check.rules_complete})

    def _audit_guardrail(self, result, *, barrier: int) -> None:
        if result.removed or result.added:
            self.audit.append("guardrail", barrier=barrier, removed=[{"action": a.text, "intent": a.intent, "reason": r} for a, r in result.removed],
                              added=[a.text for a in result.added], plan_hash=plan_hash(result.actions))


def render_outcome(st: RunState, outcome: RunOutcome) -> str:
    lines = [f"Case: {st.case.case_id} ({st.case.cancer_type or st.case.domain})", f"Status: {outcome.status}"]
    if outcome.status != "RELEASED":
        lines.append("Draft withheld from release. Reasons:")
        lines += [f"- {r}" for r in outcome.reasons]
    if outcome.final_answer:
        lines += ["", f"Integrated MDT Recommendation: {outcome.final_answer}"]
    lines += ["", "Plan:" if outcome.status == "RELEASED" else "Draft plan (not released):"]
    for action in outcome.plan:
        evidence = f" | Evidence: {', '.join(action.evidence_ids)}" if action.evidence_ids else ""
        condition = f" [{action.condition}]" if action.condition else ""
        lines.append(f"- [{action.intent}] {action.text}{condition} (priority {action.priority}, {action.owner_role}){evidence}")
    lines += ["", f"Risk level: {st.ratchet.level}; pathway: {st.ratchet.pathway}; team: {', '.join(st.team.selected)}",
              "Research prototype. Not a medical device. Not for clinical use."]
    return "\n".join(lines)
