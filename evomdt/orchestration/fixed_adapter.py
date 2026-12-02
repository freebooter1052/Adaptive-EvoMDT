"""Structured guardrail for the fixed pipeline (``orchestration.guardrail = "structured"`` with mode "fixed").

This isolates the guardrail change from every other adaptive change, for ablation. The Safety agent here
still runs blind (no plan-aware order), so blocks come from its avoid actions and alerts via the legacy
derivation in ``safety.blocks_from_agent``. The plan-aware arm is B2-L, which runs on the adaptive engine.
"""
from __future__ import annotations

from ..config import AppConfig
from ..consensus import apply_safety_guardrail
from ..models import AgentOutput, CaseDossier, ConflictRecord, CoordinatorDecision, CoordinatorOutput, SpecialistRoleName
from .lexicon import Lexicon
from .profiling import build_profile, load_red_flags
from .safety import RuleSet, apply_structured_guardrail, build_verdict, normalize_actions, to_plan_items


def compact_coordinator_prompt(config: AppConfig, case: CaseDossier, outputs: list[AgentOutput], consensus: dict | None) -> tuple[str, list[str]]:
    """User prompt for the fixed pipeline's Coordinator with the compact handoff. Returns (prompt, cited IDs)."""
    import json

    from ..prompts import case_prompt_payload, output_contract_instructions
    from .handoff import compact_handoff, merge_plan

    lexicon = Lexicon.load(config.rules.lexicon_path)
    by_role = {o.role: o for o in outputs}
    actions = {o.role: normalize_actions(o.candidate_actions, lexicon, prefix=f"{o.role[0]}_", owner_role=o.role) for o in outputs}
    plan = merge_plan(actions.get("treatment", []), {r: a for r, a in actions.items() if r != "treatment"})
    payload = compact_handoff(case_payload=case_prompt_payload(case), plan=plan, outputs=by_role, verdict=None, roles_skipped={},
                              critical_missing=[], conflicts=[], consensus={}, support={})
    if consensus is not None:
        payload["weighted_consensus"] = consensus
    body = (
        "Role: coordinator\nSynthesize the specialist outputs into a final answer and supporting plan.\n"
        "The specialist outputs are given in compact form: actions, stances, priorities, evidence IDs and short alerts.\n\n"
        f"{json.dumps(payload, indent=1, ensure_ascii=False)}"
    )
    contract = output_contract_instructions(case)
    if contract:
        body = f"{body}\n\nTask output contract:\n{contract}"
    cited = list(dict.fromkeys(e for a in plan for e in a.evidence_ids))
    return body, cited


def structured_guardrail_decision(
    config: AppConfig,
    case: CaseDossier,
    specialist_outputs: list[AgentOutput],
    coordinator_output: CoordinatorOutput,
    role_weights: dict[SpecialistRoleName, float],
) -> CoordinatorDecision:
    lexicon = Lexicon.load(config.rules.lexicon_path)
    rules = RuleSet.load(config.rules.rules_path)
    profile = build_profile(case, lexicon, load_red_flags(config.rules.red_flags_path))
    safety = next(output for output in specialist_outputs if output.role == "safety")  # Fail closed without Safety.
    plan = normalize_actions(coordinator_output.final_plan, lexicon, prefix="p")
    verdict = build_verdict(plan, profile, rules, lexicon, barrier=2, agent_output=safety)
    result = apply_structured_guardrail(plan, verdict, lexicon)

    by_id = {action.action_id: item for action, item in zip(plan, coordinator_output.final_plan)}
    kept_items = [by_id[a.action_id] for a in result.actions if a.action_id in by_id]
    for item, action in zip(kept_items, [a for a in result.actions if a.action_id in by_id]):
        item.intent, item.concepts, item.condition = action.intent, action.concepts, action.condition
    filtered = coordinator_output.model_copy(deep=True)
    filtered.final_plan = kept_items + to_plan_items(result.added)
    filtered.accepted_actions = [item.action for item in filtered.final_plan]
    for action, reason in result.removed:
        filtered.rejected_actions.append(action.text)
        filtered.conflicts.append(
            ConflictRecord(action=action.text, recommenders=[action.owner_role], objectors=["safety"], severity="major",
                           conflict_type="risk", outcome="rejected", rationale=f"Structured guardrail: {reason}")
        )
        filtered.audit_trace.append(f"Structured guardrail removed '{action.text}' ({action.intent}): {reason}")
    for action in result.added:
        filtered.audit_trace.append(f"Structured guardrail added required protective action '{action.text}' ({action.intent}).")
    decision = apply_safety_guardrail(case, specialist_outputs, filtered, role_weights, vetoes={})
    decision.audit_trace.append(f"Guardrail mode: structured; plan hash reviewed {verdict.plan_hash[:12]}; rules sha {rules.sha256[:12]}.")
    return decision
