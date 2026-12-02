"""A9: four-condition release gate with risk-adaptive thresholds (RAT) (gap G4, findings F5, F6, F14).

Conjunction, not compensation: every condition must pass, and high confidence can never offset a failed Safety
check or missing evidence. Thresholds never fall as risk rises (enforced when the config loads), and the risk
level only rises during a run.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..config import GateLevel
from ..consensus import actions_match
from ..models import AgentOutput
from .calibration import Calibrator
from .schemas import BLOCKABLE_INTENTS, RiskLevel, SafetyVerdict, StructuredAction

CONDITIONS = ("confidence", "agreement", "evidence", "safety")


@dataclass(frozen=True)
class GateInput:
    risk: RiskLevel
    calibrated_confidence: float
    agreement: float
    polarity_conflict: bool  # One agent recommends what another says to avoid.
    evidence_coverage: float
    uncovered_critical_actions: int  # Therapy actions with no supporting guideline or label.
    safety_plan_hash: str | None  # Hash of the plan that Safety actually reviewed.
    current_plan_hash: str
    unresolved_blocks: int  # Open absolute or major blocks, plus open flags.
    safety_complete: bool = True  # All rules ran and the agent reviewed. Fallback output is never complete.


def evaluate_gate(g: GateInput, t: GateLevel, *, mode: str = "four_condition") -> list[str]:
    """Returns the failed conditions. An empty list means PASS."""
    failed = []
    if mode == "four_condition":
        if g.calibrated_confidence < t.confidence:
            failed.append("confidence")
        if g.agreement < t.agreement or g.polarity_conflict:
            failed.append("agreement")
        if g.evidence_coverage < t.evidence or g.uncovered_critical_actions:
            failed.append("evidence")
    if g.safety_plan_hash != g.current_plan_hash or g.unresolved_blocks or not g.safety_complete:
        failed.append("safety")
    return failed


def _real(concepts: list[str]) -> set[str]:
    return {c for c in concepts if not c.startswith("text:")}


def action_agreement(
    treatment: list[StructuredAction],
    others: dict[str, list[StructuredAction]],
    avoid_concepts: dict[str, set[str]],
) -> tuple[float, bool, dict]:
    """Share of Treatment's give/conditional actions corroborated by another role, by concept (finding F6).

    ``avoid_concepts`` maps role -> concepts it says not to give; giving one of them is a polarity conflict.
    """
    gives = [a for a in treatment if a.intent in BLOCKABLE_INTENTS]
    details: dict = {"corroborated": [], "uncorroborated": [], "conflicts": []}
    if not gives:
        return 1.0, False, {**details, "note": "no therapy actions to corroborate"}
    corroborated = 0
    for action in gives:
        concepts = _real(action.concepts)
        hit = False
        for role, actions in others.items():
            for other in actions:
                if other.intent == "avoid":
                    continue
                other_concepts = _real(other.concepts)  # Includes context concepts, e.g. 'Monitor LVEF during trastuzumab'.
                if (concepts and concepts & other_concepts) or (not concepts and actions_match(action.text, other.text)):
                    hit = True
        (details["corroborated"] if hit else details["uncorroborated"]).append(action.action_id)
        corroborated += hit
        for role, concepts_avoided in avoid_concepts.items():
            if concepts & concepts_avoided:
                details["conflicts"].append({"action_id": action.action_id, "role": role, "concepts": sorted(concepts & concepts_avoided)})
    return round(corroborated / len(gives), 4), bool(details["conflicts"]), details


def text_agreement(outputs: dict[str, AgentOutput]) -> float:
    """Blueprint Appendix A: mean, over the other roles that ran, of the share of Treatment's non-avoid actions
    with an ``actions_match`` partner among that role's actions. Same definition as the calibration features in
    scripts/fit_calibration.py, so the calibrated model sees at runtime what it was fitted on."""
    treatment = outputs.get("treatment")
    if treatment is None:
        return 0.0
    mine = [a.action for a in treatment.candidate_actions if a.stance != "avoid"]
    others = [role for role in outputs if role != "treatment"]
    if not mine or not others:
        return 0.0
    shares = [
        sum(any(actions_match(text, other.action) for other in outputs[role].candidate_actions) for text in mine) / len(mine)
        for role in others
    ]
    return round(sum(shares) / len(shares), 4)


def specialist_signals(outputs: dict[str, AgentOutput], agreement: float) -> dict[str, float]:
    """Signals for the calibrated confidence model. Coordinator confidence is excluded (blueprint A9)."""
    confidences = [o.confidence for role, o in outputs.items() if role != "coordinator"]
    if not confidences:
        return {"lowest_confidence": 0.0, "confidence_spread": 1.0, "agreement": agreement}
    return {
        "lowest_confidence": min(confidences),
        "confidence_spread": max(confidences) - min(confidences),
        "agreement": agreement,
    }


def calibrated_confidence(signals: dict[str, float], calibrator: Calibrator | None) -> tuple[float, str]:
    """P(acceptable) from the calibration model. Without one, a conservative stand-in: the lowest specialist
    confidence times agreement, flagged as uncalibrated in the audit (never self-reported confidence alone)."""
    if calibrator is not None:
        return calibrator.predict(signals), calibrator.method
    return round(signals["lowest_confidence"] * signals["agreement"], 4), "uncalibrated_min_conf_x_agreement"


def safety_inputs(plan: list[StructuredAction], verdict: SafetyVerdict | None, current_hash: str) -> dict:
    if verdict is None:
        return {"safety_plan_hash": None, "unresolved_blocks": 0, "safety_complete": False}
    present = {a.action_id for a in plan}
    missing = [r for r in verdict.missing_required if f"req_{r}" not in present]
    return {
        "safety_plan_hash": verdict.plan_hash,
        "unresolved_blocks": verdict.unresolved_blocks(plan) + len(missing),
        "safety_complete": verdict.rules_complete and verdict.agent_reviewed,
    }
