"""A11: compact Coordinator handoff and Provenance-Aware Consensus (PAC).

Finding F7: 46.6% of tokens went to the Coordinator, about 76% of its prompt being specialists' full JSON.
The compact handoff sends actions, intents, priorities, evidence IDs, short alerts and the relevant uncertainty,
with each evidence atom once. Full specialist outputs stay in the audit trail. Its effect on plan quality is
untested, so it has its own ablation (``orchestration.handoff = "full"``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..consensus import actions_match
from ..models import AgentOutput
from ..prompts import legacy_output_dump
from .lexicon import Lexicon
from .safety import normalize_action
from .schemas import SafetyVerdict, StructuredAction

SUPPORT_WEIGHT = {"supported": 1.0, "partial": 0.5}
SUPPORT_FLOOR = 0.2  # A confident claim without evidence still counts, but less (blueprint A11).


def short(text: str, limit: int = 160) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def merge_plan(treatment_plan: list[StructuredAction], extra: dict[str, list[StructuredAction]]) -> list[StructuredAction]:
    """Treatment's (guarded) plan plus other roles' actions, de-duplicated by text match."""
    merged = list(treatment_plan)
    for role_actions in extra.values():
        for action in role_actions:
            if any(actions_match(action.text, existing.text) and action.intent == existing.intent for existing in merged):
                continue
            merged.append(action)
    return merged


def pac_scores(
    plan: list[StructuredAction],
    role_actions: dict[str, list[StructuredAction]],
    outputs: dict[str, AgentOutput],
    weights: dict[str, float],
    support: dict[str, str],
) -> dict[str, float]:
    """Support for each action = sum over voting roles of w_i * C_i * g_i, normalized over roles that actually
    ran (Section 5.4). Safety is a veto, not a vote, so it is excluded here."""
    voters = [r for r in role_actions if r != "safety" and r in outputs]
    total = sum(weights.get(r, 1.0) * outputs[r].confidence for r in voters) or 1.0
    scores: dict[str, float] = {}
    for action in plan:
        g = SUPPORT_WEIGHT.get(support.get(action.action_id, ""), SUPPORT_FLOOR)
        value = 0.0
        for role in voters:
            if any(_same_action(action, mine) for mine in role_actions[role] if mine.intent not in {"avoid"}):
                value += weights.get(role, 1.0) * outputs[role].confidence * g
        scores[action.action_id] = round(min(1.0, value / total), 4)
    return scores


def _same_action(a: StructuredAction, b: StructuredAction) -> bool:
    real_a = {c for c in a.concepts if not c.startswith("text:")}
    real_b = {c for c in b.concepts if not c.startswith("text:")}
    if real_a and real_b:
        return bool(real_a & real_b)
    return actions_match(a.text, b.text)


def compact_handoff(
    *,
    case_payload: dict,
    plan: list[StructuredAction],
    outputs: dict[str, AgentOutput],
    verdict: SafetyVerdict | None,
    roles_skipped: dict[str, str],
    critical_missing: list[str],
    conflicts: list[str],
    consensus: dict[str, float],
    support: dict[str, str],
) -> dict:
    alerts = [
        {"role": role, "severity": alert.severity, "concern": short(alert.concern)}
        for role, output in outputs.items()
        for alert in output.risks_or_alerts
        if alert.severity in {"absolute", "major", "moderate"}
    ]
    blocked = [
        {"concepts": b.concepts, "severity": b.severity, "reason": short(b.reason)}
        for b in (verdict.blocks if verdict else []) if not b.resolved_by
    ]
    return {
        "case": case_payload,
        "handoff": {
            "roles_ran": sorted(outputs),
            "roles_skipped": roles_skipped,
            "plan": [
                {"action_id": a.action_id, "action": a.text, "intent": a.intent, "concepts": [c for c in a.concepts if not c.startswith("text:")],
                 "condition": a.condition, "priority": a.priority, "owner_role": a.owner_role, "evidence_ids": a.evidence_ids,
                 "support": support.get(a.action_id), "consensus": consensus.get(a.action_id), "origin": a.origin}
                for a in plan
            ],
            "blocked_concepts": blocked,
            "alerts": alerts,
            "uncertainty": {
                "confidence": {role: round(o.confidence, 3) for role, o in outputs.items()},
                "critical_missing": critical_missing,
                "conflicts": conflicts,
            },
        },
    }


def full_handoff(*, case_payload: dict, plan: list[StructuredAction], outputs: dict[str, AgentOutput], verdict: SafetyVerdict | None, **kwargs) -> dict:
    """Ablation: the baseline's full specialist JSON, plus the same structured plan the compact form carries."""
    payload = compact_handoff(case_payload=case_payload, plan=plan, outputs=outputs, verdict=verdict, **kwargs)
    payload["specialist_outputs"] = [
        {**legacy_output_dump(o), "safety_blocks": [b.model_dump() for b in o.safety_blocks],
         "required_actions": [r.model_dump() for r in o.required_actions]}
        for o in outputs.values()
    ]
    return payload


@dataclass
class PlanSelection:
    """The Coordinator's plan after its action IDs are resolved to the reviewed actions (deviation D36)."""

    actions: list[StructuredAction] = field(default_factory=list)
    selected: list[str] = field(default_factory=list)
    new: list[str] = field(default_factory=list)  # Written by the Coordinator: never treated as reviewed.
    omitted: list[str] = field(default_factory=list)
    unknown_ids: list[str] = field(default_factory=list)


def resolve_selection(payload: Any, handoff: list[StructuredAction], lexicon: Lexicon) -> PlanSelection:
    """Build the final plan from ``selected_action_ids`` and ``new_actions``.

    A selected action is a copy of the handoff action, so its text, intent, concepts, condition and priority cannot
    drift. An unknown ID selects nothing and is reported; ``coordinator_diff`` then sees whatever is missing."""
    raw = payload if isinstance(payload, dict) else {}
    by_id = {a.action_id: a for a in handoff}
    result = PlanSelection()
    ids = raw.get("selected_action_ids")
    for item in ids if isinstance(ids, list) else []:
        action_id = str(item.get("action_id") if isinstance(item, dict) else item).strip()
        if action_id not in by_id:
            result.unknown_ids.append(action_id)
        elif action_id not in result.selected:
            result.selected.append(action_id)
            result.actions.append(by_id[action_id].model_copy(deep=True))
    new = raw.get("new_actions")
    for item in new if isinstance(new, list) else []:
        data = dict(item) if isinstance(item, dict) else {"action": item}
        if not str(data.get("action") or "").strip():
            continue
        data["priority"] = data["priority"] if data.get("priority") in (1, 2, 3, 4, 5) else 3
        data["citations"] = [{"evidence_id": c} if isinstance(c, str) else c for c in data.get("citations") or []]
        data["concepts"] = [data["concepts"]] if isinstance(data.get("concepts"), str) else data.get("concepts") or []
        action = normalize_action(data, lexicon, action_id=f"f{len(result.new)}", owner_role="coordinator", origin="coordinator")
        result.new.append(action.text)
        result.actions.append(action)
    result.omitted = [a.action_id for a in handoff if a.action_id not in result.selected]
    return result
