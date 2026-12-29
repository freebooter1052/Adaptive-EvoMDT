"""SCRA conference policy: Biju and Pushpalakshmi, "SCRA-Adaptive EvoMDT" (ICSMDI 2027), Algorithm 1, on real LLM agents.

complexity -> team {Dx, Saf} | {Dx, Tx, Saf} | {Dx, Tx, Saf, Mon} -> raw EvoMDT agents, Safety in parallel -> five-condition
gate -> on failure add one agent and test again, never repeating a call -> human review when no agent is left ->
Coordinator with EvoMDT's own safety override. The agents, prompts, evidence and guardrail are the original EvoMDT's.

What the paper leaves open, and the choice made here (docs/adaptive/04_deviations.md, D40):
* Weights of S = D_sem + R_risk + I_impl: not published. EvoMDT publishes none either. Default 0.3 / 0.5 / 0.2, the values
  this repository already uses for EvoMDT's conflict score (consensus.CONFLICT_*). Set them in [baselines].
* S for a case: the largest score over its conflicts. A conflict is an action one agent recommends and Safety or another
  agent objects to. D_sem is the objectors' share of the agents that took a position.
* Complexity features and ridge weights: the paper's features x1-x4 are not in the dossiers and its weights are not
  published. The repository's complexity score is used, min-max normalized over the calibration split as in the paper.
* Completeness test: Treatment must have run (every plan task asks for management), and when the question asks for
  follow-up, some agent must propose monitoring.
* The memory-aware scheduler is left out: hosted models have no GPU limit to schedule against.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from ..config import AppConfig, BaselinesConfig
from ..consensus import SEVERITY_RISK, apply_safety_guardrail
from ..llm import ChatMessage
from ..models import AgentOutput, CaseDossier, CoordinatorDecision, CoordinatorOutput, EvolutionState
from ..normalization import normalize_agent_output_payload
from ..orchestration.lexicon import Lexicon
from ..orchestration.profiling import build_profile, load_red_flags
from ..orchestration.safety import blocks_from_agent, normalize_actions
from ..orchestration.schemas import CaseProfile, block_applies
from ..orchestration.scoring import score_case
from ..pipeline import _bind_output_citations
from ..prompts import build_coordinator_system_prompt, build_coordinator_user_prompt, build_system_prompt, build_user_prompt
from ..retrieval import EvidenceSnippet, KnowledgeBase, render_evidence, retrieve_for_role
from .common import Session, plan_parser

ORDER = ("diagnostic", "treatment", "safety", "monitoring")
LOW, MEDIUM, HIGH = ("diagnostic", "safety"), ("diagnostic", "treatment", "safety"), ORDER


@dataclass
class GateResult:
    failed: list[str] = field(default_factory=list)
    lowest_confidence: float = 0.0
    disagreement: float = 0.0
    contraindications: list[str] = field(default_factory=list)
    conflicts: list[dict] = field(default_factory=list)


def normalized_complexity(raw: float, cfg: BaselinesConfig) -> float:
    low, high = cfg.scra_complexity_range
    return min(1.0, max(0.0, (raw - low) / (high - low)))


def initial_team(complexity: float, risk: float, cfg: BaselinesConfig) -> list[str]:
    team = LOW if complexity < cfg.scra_low else MEDIUM if complexity < cfg.scra_high else HIGH
    chosen = set(team) | ({"safety"} if risk >= cfg.scra_risk else set())  # Invariant I1. Every team already has Safety.
    return [role for role in ORDER if role in chosen]


def evaluate_gate(outputs: dict[str, AgentOutput], profile: CaseProfile, lexicon: Lexicon, cfg: BaselinesConfig) -> GateResult:
    """The paper's five conditions: (i) Safety ran, (ii) no open contraindication, (iii) complete, (iv) confidence, (v) disagreement."""
    result = GateResult()
    safety = outputs.get("safety")
    if safety is None:
        result.failed.append("safety_ran")
    actions = {role: normalize_actions(o.candidate_actions, lexicon, prefix=f"{role[0]}", owner_role=role) for role, o in outputs.items()}
    proposed = [a for role, items in actions.items() if role != "safety" for a in items if a.blockable]
    blocks = {role: blocks_from_agent(o, proposed, lexicon) for role, o in outputs.items()}
    alpha, beta, gamma = cfg.scra_weights
    for action in proposed:
        against = {role: hits for role, items in blocks.items() if role != action.owner_role and (hits := [b for b in items if set(b.concepts) & set(action.concepts)])}
        if not against:
            continue
        backers = {role for role, items in actions.items() if role not in against for a in items if a.blockable and set(a.concepts) & set(action.concepts)}
        semantic = len(against) / len(against | dict.fromkeys(backers))
        severity = max(SEVERITY_RISK[b.severity] for hits in against.values() for b in hits)
        # EvoMDT marks a conflict as an implementation one only in the Coordinator's reply, after this gate: always 0 here.
        score = round(alpha * semantic + beta * severity + gamma * 0.0, 4)
        result.conflicts.append({"action": action.text, "objectors": sorted(against), "score": score})
        if any(b.severity == "absolute" and block_applies(b, action) for b in against.get("safety", [])):
            result.contraindications.append(action.text)
    if result.contraindications:
        result.failed.append("contraindication")
    monitored = "monitoring" in outputs or any(a.intent == "monitor" for items in actions.values() for a in items)
    if "treatment" not in outputs or ("follow_up" in profile.question_topics and not monitored):
        result.failed.append("completeness")
    result.lowest_confidence = min((o.confidence for role, o in outputs.items() if role != "safety"), default=0.0)
    if result.lowest_confidence < cfg.scra_confidence:
        result.failed.append("confidence")
    result.disagreement = max((c["score"] for c in result.conflicts), default=0.0)
    if result.disagreement > cfg.scra_disagreement:
        result.failed.append("disagreement")
    return result


def next_agent(failed: list[str], ran: set[str]) -> str | None:
    """Safety first when it has not run or found something; otherwise Treatment, Monitoring, then Safety."""
    order = ("safety", "treatment", "monitoring") if {"safety_ran", "contraindication"} & set(failed) else ("treatment", "monitoring", "safety")
    return next((role for role in order if role not in ran), None)


async def run(session: Session, config: AppConfig, state: EvolutionState, kb: KnowledgeBase | None, case: CaseDossier, trace: dict) -> tuple[CoordinatorDecision, str, list[str], dict[str, EvidenceSnippet], int]:
    cfg = config.baselines
    lexicon = Lexicon.load(config.rules.lexicon_path)
    profile = build_profile(case, lexicon, load_red_flags(config.rules.red_flags_path))
    score = score_case(profile, config.scoring)
    complexity = normalized_complexity(score.complexity, cfg)
    team = initial_team(complexity, score.risk, cfg)
    trace.update(complexity=round(complexity, 4), raw_complexity=score.complexity, risk=score.risk, initial_team=list(team), gates=[])
    outputs: dict[str, AgentOutput] = {}
    evidence: dict[str, EvidenceSnippet] = {}
    dropped = 0

    async def specialist(role: str) -> None:
        nonlocal dropped
        hits = None
        if kb is not None:
            hits = await asyncio.to_thread(retrieve_for_role, kb, case, role, state.retrieval_top_k.get(role, config.retrieval.top_k))
            evidence.update({h.evidence_id: h for h in hits})
        peer = None
        if role == "monitoring":  # The task graph has edges from Diagnostic and Treatment to Monitoring.
            peer = "\n".join(f"{r.capitalize()} agent summary: {outputs[r].summary}" for r in ("diagnostic", "treatment") if r in outputs) or None
        messages = [
            ChatMessage(role="system", content=build_system_prompt(case, role, state.prompt_refinements.get(role, []), with_evidence=hits is not None)),
            ChatMessage(role="user", content=build_user_prompt(case, role, render_evidence(hits) if hits is not None else None, peer_context=peer)),
        ]
        output = (await session.call(messages, lambda p: AgentOutput.model_validate(normalize_agent_output_payload(p, role)), role)).parsed
        output.role = role
        if hits is not None:
            dropped += _bind_output_citations(output, {h.evidence_id: h for h in hits})
        outputs[role] = output

    pending = list(team)
    while True:
        await asyncio.gather(*(specialist(r) for r in pending if r != "monitoring"))
        if "monitoring" in pending:
            await specialist("monitoring")
        gate = evaluate_gate(outputs, profile, lexicon, cfg)
        added = next_agent(gate.failed, set(outputs)) if gate.failed else None
        trace["gates"].append({**gate.__dict__, "team": [r for r in ORDER if r in outputs], "added": added})
        if added is None:
            break
        pending = [added]
    ordered = [outputs[r] for r in ORDER if r in outputs]
    text = render_evidence(list(evidence.values()), max_chars=600) if kb is not None else None
    messages = [
        ChatMessage(role="system", content=build_coordinator_system_prompt(case, state.prompt_refinements.get("coordinator", []), with_evidence=kb is not None)),
        ChatMessage(role="user", content=build_coordinator_user_prompt(case, ordered, evidence_text=text)),
    ]
    output: CoordinatorOutput = (await session.call(messages, plan_parser(case), "coordinator")).parsed
    if kb is not None:
        dropped += _bind_output_citations(output, evidence)
    decision = apply_safety_guardrail(case, ordered, output, state.role_weights)
    status = "HUMAN_REVIEW" if gate.failed or not decision.final_plan else "RELEASED"
    return decision, status, [o.role for o in ordered], evidence, dropped
