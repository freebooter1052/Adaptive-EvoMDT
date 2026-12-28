"""Prompts for the adaptive path. Role personas and evidence rules come from evomdt.prompts unchanged."""
from __future__ import annotations

import json
from typing import Any

from ..models import CaseDossier
from ..prompts import EVIDENCE_RULES, NO_RAG_INSTRUCTIONS, prompt_profile_for, active_refinements, _contract_parts
from .schemas import SafetyVerdict, StructuredAction

INTENTS_TEXT = "give, conditional, avoid, hold, verify_first, monitor, test, prophylaxis, mitigate"

STRUCTURED_SPECIALIST_SCHEMA = (
    "Return valid JSON only with the fields: role, summary, structured_findings, candidate_actions, risks_or_alerts, "
    "confidence, supporting_facts, answer_candidate. "
    "candidate_actions items must contain action, intent, concepts, condition, stance, rationale, priority, citations. "
    f"intent is exactly one of: {INTENTS_TEXT}. Use give only for something administered or performed; use conditional "
    "for give that depends on an unresolved fact, and put that fact in condition (for example 'if HER2 positive'). "
    "Prohibitions are intent avoid, never give. Tests, monitoring, prophylaxis and mitigations take their own intent. "
    "concepts lists the drug, regimen or procedure names the action administers (empty for tests and monitoring). "
    "stance is one of recommend, consider, avoid, monitor. priority is an integer 1-5 (1 = most important). "
    "risks_or_alerts items contain severity (absolute, major, moderate, minor, info), concern, mitigation, related_actions. "
    "supporting_facts items contain field_path, value, note, citations. confidence is a number from 0.0 to 1.0. "
    "Citations are objects {\"evidence_id\": \"<ID>\"} naming supplied evidence only."
)

SAFETY_REVIEW_SCHEMA = (
    "Return valid JSON only with the fields: role, summary, structured_findings, safety_blocks, required_actions, "
    "candidate_actions, risks_or_alerts, confidence, supporting_facts. "
    "safety_blocks lists what must NOT be given: each item has action_ids (IDs from the plan below), concepts (drug or "
    "procedure names), severity (absolute or major), reason, citations. Block only actions whose intent is give or "
    "conditional. Never block a test, monitoring step, prohibition, prophylaxis or mitigation. "
    "required_actions lists protective actions the plan must add (tests, monitoring, prophylaxis, dose adjustments, "
    "verify-first checks): each item has action, intent, concepts, condition, rationale, priority, citations. "
    "Mitigations go in required_actions, never in safety_blocks. "
    "risks_or_alerts items contain severity, concern, mitigation, related_actions. confidence is 0.0-1.0. "
    "Citations are objects {\"evidence_id\": \"<ID>\"} naming supplied evidence only."
)

COORDINATOR_STRUCTURED_SCHEMA = (
    "Return valid JSON only with the fields: role, summary, final_answer, diagnosis_and_staging, safety_assessment, "
    "monitoring_protocol, final_plan, conflicts, decision_rationale, audit_trace, final_confidence. "
    "final_plan items must contain action, intent, concepts, condition, owner_role, rationale, priority, citations. "
    f"intent is exactly one of: {INTENTS_TEXT}. owner_role is one of diagnostic, treatment, safety, monitoring, coordinator. "
    "Keep every required safety action and every prohibition from the handoff. Never re-introduce a blocked concept. "
    "When you keep a handoff action, copy its action, intent and condition word for word; change the wording only when "
    "the clinical content must change, and say why in the rationale. "
    "conflicts items contain action, recommenders, objectors, severity, conflict_type, outcome, rationale. "
    "final_confidence is 0.0-1.0. Citations are objects {\"evidence_id\": \"<ID>\"} naming supplied evidence only. "
    "Do not include markdown fences."
)

COORDINATOR_SELECT_SCHEMA = (
    "Return valid JSON only with the fields: role, summary, final_answer, diagnosis_and_staging, safety_assessment, "
    "monitoring_protocol, selected_action_ids, new_actions, conflicts, decision_rationale, final_confidence. "
    "selected_action_ids is the final plan: the action_id of every handoff action to keep, most important first. The "
    "system inserts the reviewed wording, so never repeat or reword an action. Keep every required safety action, every "
    "prohibition and every treatment that is still appropriate. Leave out duplicates and actions on a blocked concept. "
    "new_actions is normally an empty list. Use it only when the clinical content must differ from every handoff action; "
    "a new or omitted treatment triggers another Safety review. Its items contain action, intent, concepts, condition, "
    f"rationale, priority, citations. intent is exactly one of: {INTENTS_TEXT}. "
    "final_answer, safety_assessment and monitoring_protocol must describe only the selected and new actions. "
    "conflicts items contain action, recommenders, objectors, severity, conflict_type, outcome, rationale; list only real "
    "conflicts. Keep decision_rationale under 80 words. final_confidence is 0.0-1.0. "
    "Citations are objects {\"evidence_id\": \"<ID>\"} naming supplied evidence only. Do not include markdown fences."
)

SAFETY_REVIEW_TASK = (
    "You are reviewing the ACTUAL treatment plan below, not guessing what might be proposed. "
    "Check each give or conditional action against the dossier, the deterministic rule findings and the evidence. "
    "Block an action only for a real contraindication or an unacceptable risk in this patient, and cite the evidence. "
    "Missing organ function or performance status is unknown, never normal: require a verify_first action rather "
    "than assuming it is safe. Do not remove or block protective actions."
)

TEAM_ACTIONS_TASK = (
    "Other agents also proposed the actions listed under 'Actions from other agents'. The Coordinator may merge them "
    "into the final plan, so review them by the same rules and block any give or conditional action among them that is "
    "unsafe for this patient, using its action_id."
)

RELEASE_REVIEW_SCHEMA = (
    "Return valid JSON only with the fields: role, summary, safety_blocks, required_actions, confidence. "
    "summary is one sentence. safety_blocks items contain action_ids, concepts (drug or procedure names), severity "
    "(absolute or major), reason, citations. Block only actions whose intent is give or conditional, never a test, "
    "monitoring step, prohibition, prophylaxis or mitigation. required_actions items contain action, intent, concepts, "
    "condition, rationale, priority, citations; list only protective actions missing from the plan. Both lists are empty "
    "when nothing is wrong. confidence is 0.0-1.0. Citations are objects {\"evidence_id\": \"<ID>\"}."
)

RELEASE_REVIEW_TASK = (
    "This is the final release check. The Coordinator has written the final plan below, which differs from the plan "
    "you reviewed earlier. Review the final plan exactly as written: block any give or conditional action that is "
    "unsafe for this patient, and list any protective action that is still required. Keep the review short."
)

RECONSULT_TASK = (
    "Targeted re-consultation. The team disagrees on the specific point below. Reconsider ONLY this point. "
    "If you keep your position, cite the evidence IDs that support it. If you change it, you must cite at least one "
    "evidence ID you did not cite before; a change without new evidence is recorded as unexplained. "
    "Other agents' confidence is deliberately not shown."
)


def specialist_system_prompt(case: CaseDossier, role: str, refinements: list[str], *, with_evidence: bool, task: str | None = None, schema: str | None = None) -> str:
    profile = prompt_profile_for(case)
    persona = profile.specialist_prompts.get(role) or profile.specialist_prompts["safety"]
    schema = schema or (SAFETY_REVIEW_SCHEMA if role == "safety" else STRUCTURED_SPECIALIST_SCHEMA)
    parts = [persona, schema, EVIDENCE_RULES if with_evidence else NO_RAG_INSTRUCTIONS]
    if task:
        parts.append(task)
    parts.extend(_contract_parts(case))
    parts.extend(active_refinements(role, refinements))  # type: ignore[arg-type]
    return "\n\n".join(parts)


def coordinator_system_prompt(case: CaseDossier, refinements: list[str], *, with_evidence: bool, roles_ran: list[str], roles_skipped: dict[str, str], select: bool = False) -> str:
    profile = prompt_profile_for(case)
    team = (
        f"Specialists who ran: {', '.join(roles_ran)}."
        + (" Not consulted: " + "; ".join(f"{r} ({why})" for r, why in roles_skipped.items()) + "." if roles_skipped else "")
    )
    parts = [profile.coordinator_prompt, team, COORDINATOR_SELECT_SCHEMA if select else COORDINATOR_STRUCTURED_SCHEMA, EVIDENCE_RULES if with_evidence else NO_RAG_INSTRUCTIONS]
    parts.extend(_contract_parts(case))
    parts.extend(active_refinements("coordinator", refinements))
    return "\n\n".join(parts)


def render_plan(actions: list[StructuredAction]) -> str:
    rows = [
        {"action_id": a.action_id, "action": a.text, "intent": a.intent, "concepts": a.concepts, "condition": a.condition,
         "priority": a.priority, "evidence_ids": a.evidence_ids}
        for a in actions
    ]
    return json.dumps(rows, ensure_ascii=False, indent=1)


def render_plan_lines(actions: list[StructuredAction]) -> str:
    """One line per action: every field that defines the treatment, without the JSON overhead."""
    lines = []
    for a in actions:
        concepts = ", ".join(c for c in a.concepts if not c.startswith("text:"))
        lines.append(f"- [{a.action_id}] {a.intent}: {a.text}" + (f" | condition: {a.condition}" if a.condition else "")
                     + (f" | concepts: {concepts}" if concepts else "") + (f" | evidence: {', '.join(a.evidence_ids)}" if a.evidence_ids else ""))
    return "\n".join(lines)


def peer_context_plan(actions: list[StructuredAction], title: str = "Treatment plan to review") -> str:
    return f"{title} (action list from the Treatment agent):\n{render_plan(actions)}"


def render_rule_findings(verdict: SafetyVerdict | None) -> str:
    if verdict is None:
        return "Deterministic rule findings: none computed."
    lines = ["Deterministic rule findings (sourced label rules, pending clinician review):"]
    for block in verdict.blocks:
        if block.source == "rule":
            lines.append(f"- BLOCK {block.severity}: {', '.join(block.concepts)}. {block.reason}")
    for flag in verdict.flags:
        lines.append(f"- FLAG on {flag.action_id}: {flag.reason}")
    for required in verdict.required_actions:
        if required.origin == "rule_required":
            lines.append(f"- REQUIRED: {required.text}")
    if len(lines) == 1:
        lines.append("- none triggered")
    return "\n".join(lines)


def reconsult_context(point: str, own_position: str, other_positions: list[dict[str, Any]]) -> str:
    return (
        f"Point of disagreement: {point}\nYour earlier position: {own_position}\n"
        f"Other positions (claims and evidence only):\n{json.dumps(other_positions, ensure_ascii=False, indent=1)}"
    )


SUPPORT_CHECK_SYSTEM = (
    "You check whether evidence supports clinical plan actions. For each pair, answer supported (the text directly "
    "supports this action for this kind of patient), partial (related but not specific, or only part of the action), "
    "or unsupported. Judge only from the supplied text. Give no reasons or notes. Return JSON only: {\"judgements\": "
    "{\"<action_id>\": {\"<evidence_id>\": \"supported|partial|unsupported\"}}}."
)


def support_check_prompt(pairs: list[dict[str, str]]) -> str:
    """Each action and each evidence text is sent once, however many pairs it appears in."""
    actions: dict[str, dict[str, Any]] = {}
    evidence: dict[str, str] = {}
    for pair in pairs:
        entry = actions.setdefault(pair["action_id"], {"action": pair["action"], "evidence_ids": []})
        entry["evidence_ids"].append(pair["evidence_id"])
        evidence[pair["evidence_id"]] = f"({pair['source_type']}) {pair['evidence']}"
    return "Judge each action against each of its evidence_ids:\n" + json.dumps({"actions": actions, "evidence": evidence}, ensure_ascii=False)


def parse_support_judgements(payload: Any) -> list[tuple[str, str, str]]:
    """(action_id, evidence_id, verdict) triples. The caller drops pairs it did not ask about."""
    judgements = payload.get("judgements") if isinstance(payload, dict) else None
    if not isinstance(judgements, dict):
        raise ValueError("support check reply has no judgements object")
    return [
        (str(action_id), str(evidence_id), str(verdict).strip().lower())
        for action_id, verdicts in judgements.items() if isinstance(verdicts, dict)
        for evidence_id, verdict in verdicts.items()
    ]
