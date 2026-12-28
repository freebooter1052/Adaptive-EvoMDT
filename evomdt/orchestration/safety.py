"""A8: structured actions, sourced rules, three safety barriers and plan-bound verdicts (findings F1-F4, F14).

The root cause of F2 was a free-text ``related_actions`` list carrying two opposite meanings. Here the code,
not the agent, decides what may be blocked:

* Only an action whose intent is ``give`` or ``conditional`` can ever be removed, and only when it administers
  a blocked concept. Protective intents (avoid, hold, verify_first, monitor, test, prophylaxis, mitigate) are
  never removed. A protective action that conflicts with a rule raises an open flag instead (invariant I4).
* Matching uses normalized concepts, not strings. Concepts named after an exclusion cue ("avoid rituximab",
  "without bleomycin") are not counted as given.
* Agents propose intent and concepts; a verb and lexicon check validates them. A protective claim with no
  protective cue in the text is treated as ``give``, so the error goes toward review.
* A verdict is bound to the hash of the exact plan it reviewed. Any change needs a fresh verdict (I3).

The runtime rules must never grade themselves: safety is measured with the mutation suite (blueprint 6.5).
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Literal

from pydantic import BaseModel, Field

from ..models import ActionRecommendation, AgentOutput, PlanItem
from .audit import plan_hash
from .lexicon import Lexicon
from .schemas import (
    BLOCKABLE_INTENTS,
    PROTECTIVE_INTENTS,
    CaseProfile,
    Constraint,
    SafetyBlock,
    SafetyFlag,
    SafetyVerdict,
    StructuredAction,
    block_applies,
)

# Class-level procedure concepts. Dropped from an agent block that also names something specific.
GENERIC_CLASSES = frozenset({"surgery", "chemotherapy", "immunotherapy"})

# --- Intent validation -------------------------------------------------------------------------------

_LEAD = r"^\s*(?:\d+[.)]\s*)?(?:urgent(?:ly)?\s+|immediate(?:ly)?\s+|strict(?:ly)?\s+|close(?:ly)?\s+|routine(?:ly)?\s+|please\s+)?"
START_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("avoid", re.compile(_LEAD + r"(avoid|do not|don't|never|refrain|no live|not recommended)\b", re.I)),
    ("avoid", re.compile(r"^\s*if\b[^:]{0,120}[:,]\s*(avoid|do not|don't)\b", re.I)),
    ("hold", re.compile(_LEAD + r"(hold|withhold|interrupt|suspend|discontinue|stop|delay|defer|postpone|pause)\b", re.I)),
    ("prophylaxis", re.compile(_LEAD + r"(prophyla\w*|premedicat\w*|(?:administer|give|start|initiate|add)\s+(?:standard\s+|primary\s+|secondary\s+)?(?:premedication|prophyla\w*|g-csf|antiemetic)|\w+\s+prophylaxis|antiemetic|vaccinat\w*)", re.I)),
    ("monitor", re.compile(_LEAD + r"(monitor\w*|surveil\w*|follow[- ]?up|track|observe|serial|repeat|plan postoperative \w+ monitoring|implement (?:strict |enhanced |close )?(?:\w+ )?(?:surveillance|monitoring)|cardiac monitoring)", re.I)),
    ("verify_first", re.compile(_LEAD + r"(confirm|verify|clarify|obtain|ensure|determine|establish|exclude|review|assess|evaluate|check|document|perform comprehensive|comprehensive|formal|reassess)\b", re.I)),
    # A discussion, board review or consultation administers nothing (first live run: an MDT discussion that
    # mentioned TACE was removed by a TACE block).
    ("verify_first", re.compile(_LEAD + r"(multidisciplinary|multi-disciplinary|mdt\b|tumou?r board|discuss\w*|consult\w*|referral)", re.I)),
    ("test", re.compile(_LEAD + r"(baseline|screen\w*|test\w*|order|measure|biopsy|ct\b|mri\b|pet\b|echocardiogra\w*|hepatitis b (?:screening|serology)|hbv (?:screening|serology)|pregnancy test|cbc\b|complete blood|dental exam\w*|pulmonary function|genetic|ngs\b|sequenc\w*|labs?\b|laborator\w*|perform (?:volumetric|baseline)\b)", re.I)),
    ("mitigate", re.compile(_LEAD + r"(reduce|dose[- ]reduc\w*|adjust|modify|manage|counsel\w*|refer|optimi[sz]e|implement|educate|hydrat\w*|supportive|perioperative management|ensure sequential|thrombosis risk|consider alternative|substitut\w*|switch\b|limit|minimi[sz]e|tls prophylaxis|\w+ dose reduction)", re.I)),
]
GIVE_START = re.compile(_LEAD + r"(start|initiate|begin|give|administer|commence|continue|resume|add|treat|proceed|perform|undergo|recommend|offer|use|deliver|schedule|rechallenge|plan|consider|switch to)\b", re.I)
ANYWHERE: list[tuple[str, re.Pattern[str]]] = [
    ("avoid", re.compile(r"\b(should not be (?:given|used|administered)|is contraindicated|absolute contraindication|must not)\b", re.I)),
    ("prophylaxis", re.compile(r"\b(prophyla\w*|premedicat\w*|g-csf|pegfilgrastim|filgrastim|antiemetic)\b", re.I)),
    ("mitigate", re.compile(r"\b(dose[- ]?(?:reduction|reduce|adjust\w*|modif\w*)|substitut\w*|alternative regimen|supportive care)\b", re.I)),
    ("monitor", re.compile(r"\b(monitor\w*|surveillance|every \d+(?:-\d+)? (?:weeks?|months?|cycles?))\b", re.I)),
    ("test", re.compile(r"\b(screening|serology|hbsag|beta-?hcg|pregnancy test|lvef|echocardiogra\w*|muga|work-?up|baseline)\b", re.I)),
]
CONDITION_CUE = re.compile(r"\b(if|unless|only (?:if|when)|provided|pending|once|in case of|should .* (?:be|prove)|depending on)\b(.*)", re.I)
PROTECTIVE_CUE = re.compile(
    r"\b(avoid|do not|don't|never|hold|withhold|delay|defer|monitor\w*|surveil\w*|follow[- ]?up|screen\w*|test\w*|baseline|"
    r"confirm|verify|assess|evaluat\w*|check|obtain|prophyla\w*|premedicat\w*|counsel\w*|reduc\w*|adjust|optimi[sz]e|"
    r"manage|supportive|g-csf|serology|lvef|echocardiogra\w*|work-?up|exclude|ensure)\b",
    re.I,
)
INTENT_SYNONYMS = {
    "give": "give", "recommend": "give", "administer": "give", "treat": "give", "consider": "give",
    "conditional": "conditional", "avoid": "avoid", "contraindicated": "avoid", "hold": "hold", "withhold": "hold",
    "verify_first": "verify_first", "verify": "verify_first", "verify first": "verify_first", "monitor": "monitor",
    "test": "test", "prophylaxis": "prophylaxis", "support": "mitigate", "supportive": "mitigate", "mitigate": "mitigate",
}


def classify_intent(text: str) -> str:
    """Deterministic intent from the action text alone. Defaults to ``give``, the blockable class."""
    stripped = text.strip()
    for intent, pattern in START_PATTERNS:
        if pattern.search(stripped):
            return intent
    if GIVE_START.search(stripped):
        for intent in ("prophylaxis", "mitigate"):
            pattern = dict(ANYWHERE)[intent]
            if pattern.search(stripped):
                return intent
        return "conditional" if CONDITION_CUE.search(stripped) else "give"
    for intent, pattern in ANYWHERE:
        if pattern.search(stripped):
            return intent
    return "conditional" if CONDITION_CUE.search(stripped) else "give"


def resolve_intent(text: str, proposed: str | None, stance: str | None = None) -> tuple[str, str | None]:
    """Combine the agent's proposed intent with the text check. Returns (intent, note)."""
    detected = classify_intent(text)
    claimed = INTENT_SYNONYMS.get((proposed or "").strip().lower().replace("-", "_"))
    if claimed is None and stance:
        claimed = {"avoid": "avoid", "monitor": "monitor"}.get(stance)
    if claimed is None:
        return detected, None
    if claimed in PROTECTIVE_INTENTS:
        if detected in PROTECTIVE_INTENTS:
            return claimed, None
        if PROTECTIVE_CUE.search(text):
            return claimed, f"text read as {detected}; protective cue present, kept {claimed}"
        return ("conditional" if detected == "conditional" else "give"), f"claimed {claimed} but no protective cue in text"
    # Claimed give/conditional. A protective reading of the text wins only toward safety: it is kept visible.
    if detected in PROTECTIVE_INTENTS:
        return detected, f"claimed {claimed}; text reads {detected}"
    if claimed == "give" and detected == "conditional":
        return "conditional", None
    return claimed, None


def extract_condition(text: str) -> str | None:
    hit = CONDITION_CUE.search(text)
    return hit.group(0).strip() if hit else None


def _text_concept(text: str) -> str:
    return "text:" + re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", text.lower())).strip()


def normalize_action(
    item: ActionRecommendation | PlanItem | dict,
    lexicon: Lexicon,
    *,
    action_id: str,
    owner_role: str | None = None,
    origin: str = "agent",
) -> StructuredAction:
    data = item.model_dump() if isinstance(item, BaseModel) else dict(item)
    text = str(data.get("action") or data.get("text") or "").strip()
    intent, note = resolve_intent(text, data.get("intent"), data.get("stance"))
    match = lexicon.match(text)
    concepts = list(match.concepts)
    for raw in data.get("concepts") or []:
        for mapped in lexicon.concepts(str(raw).replace("_", " ")) or ([str(raw)] if str(raw) in lexicon.drug_ids else []):
            if mapped not in concepts and mapped not in match.excluded and mapped not in match.context:
                concepts.append(mapped)
    if not concepts and intent in BLOCKABLE_INTENTS:
        concepts = [_text_concept(text)]  # Lets an exact-text block still apply to an unlisted procedure.
    evidence_ids = [c.get("evidence_id") for c in data.get("citations") or [] if isinstance(c, dict) and c.get("evidence_id")]
    evidence_ids += [e for e in data.get("evidence_ids") or [] if e]
    return StructuredAction(
        action_id=action_id,
        text=text,
        intent=intent,
        concepts=concepts,
        condition=data.get("condition") or (extract_condition(text) if intent == "conditional" else None),
        priority=int(data.get("priority") or 3),
        evidence_ids=list(dict.fromkeys(evidence_ids)),
        owner_role=owner_role or data.get("owner_role") or "treatment",
        origin=origin,
        proposed_intent=data.get("intent"),
        intent_note=note,
        rationale=str(data.get("rationale") or ""),
    )


def normalize_actions(items: Iterable, lexicon: Lexicon, *, prefix: str, owner_role: str | None = None, origin: str = "agent") -> list[StructuredAction]:
    return [
        normalize_action(item, lexicon, action_id=f"{prefix}{index}", owner_role=owner_role, origin=origin)
        for index, item in enumerate(items)
    ]


# --- Rules ---------------------------------------------------------------------------------------------


class RequiredActionSpec(BaseModel):
    text: str
    intent: Literal["verify_first", "test", "monitor", "mitigate", "prophylaxis"]
    requirement: str


class SafetyRule(BaseModel):
    id: str
    kind: Literal["block", "verify", "require"]
    if_giving: list[str]
    if_condition: list[str] = Field(default_factory=list)
    if_coadministered: list[str] = Field(default_factory=list)
    severity: Literal["absolute", "major"] | None = None
    required_action: RequiredActionSpec | None = None
    source: dict
    review: dict = Field(default_factory=dict)

    @property
    def evidence_ids(self) -> list[str]:
        return [self.source["evidence_id"]] if self.source.get("evidence_id") else []

    @property
    def reason(self) -> str:
        quote = self.source.get("quote") or self.source.get("design") or ""
        where = self.source.get("source_id", "design rule")
        return f"{where}: {quote}"


class RuleSet(BaseModel):
    rules: list[SafetyRule]
    sha256: str

    @classmethod
    def load(cls, path: str | Path) -> "RuleSet":
        return _load_rules(str(Path(path).resolve()))

    def by_id(self) -> dict[str, SafetyRule]:
        return {rule.id: rule for rule in self.rules}


@lru_cache(maxsize=8)
def _load_rules(path: str) -> RuleSet:
    text = Path(path).read_text(encoding="utf-8")
    payload = json.loads(text)
    # Rules a clinician rejected (scripts/clinician_review.py apply) are never loaded.
    active = [r for r in payload["rules"] if r.get("review", {}).get("status") != "rejected"]
    return RuleSet(rules=[SafetyRule.model_validate(r) for r in active], sha256=hashlib.sha256(text.encode()).hexdigest())


def _gives(rule: SafetyRule, concept: str, lexicon: Lexicon) -> bool:
    return concept in rule.if_giving or ("*systemic" in rule.if_giving and lexicon.is_systemic(concept))


def _condition_met(rule: SafetyRule, profile: CaseProfile, present_concepts: set[str]) -> bool:
    if rule.if_condition and not any(profile.has(c) for c in rule.if_condition):
        return False
    if rule.if_coadministered and not set(rule.if_coadministered) <= present_concepts:
        return False
    return bool(rule.if_condition or rule.if_coadministered) or rule.kind == "require"


@dataclass
class RuleResult:
    blocks: list[SafetyBlock] = field(default_factory=list)
    flags: list[SafetyFlag] = field(default_factory=list)
    required: list[StructuredAction] = field(default_factory=list)
    missing_required: list[str] = field(default_factory=list)
    rules_checked: list[str] = field(default_factory=list)


def requirement_satisfied(requirement: str, actions: list[StructuredAction], lexicon: Lexicon) -> bool:
    for action in actions:
        if not action.protective:
            continue
        if action.origin == "rule_required" and requirement in action.action_id:
            return True
        if requirement in lexicon.requirement_hits(action.text):
            return True
    return False


def evaluate_rules(actions: list[StructuredAction], profile: CaseProfile, rules: RuleSet, lexicon: Lexicon) -> RuleResult:
    """Barrier 2/3 deterministic check over the actual action list."""
    result = RuleResult()
    given = {c for a in actions if a.blockable for c in a.concepts}
    present = given | set(profile.current_drugs)
    for rule in rules.rules:
        result.rules_checked.append(rule.id)
        hit_concepts = sorted(c for c in given if _gives(rule, c, lexicon))
        protective_hits = [a for a in actions if a.protective and any(_gives(rule, c, lexicon) for c in a.concepts)]
        if not hit_concepts and not (rule.kind == "block" and protective_hits):
            continue
        if not _condition_met(rule, profile, present | {c for a in protective_hits for c in a.concepts}):
            continue
        if rule.kind == "block":
            if hit_concepts:
                blocked = hit_concepts if not rule.if_coadministered else sorted(set(rule.if_coadministered) & given)
                result.blocks.append(
                    SafetyBlock(concepts=blocked, severity=rule.severity or "major", reason=rule.reason, evidence_ids=rule.evidence_ids, rule_id=rule.id)
                )
            for action in protective_hits:
                if action.intent in {"prophylaxis", "mitigate"}:  # Protective but administers the concept: flag, never remove.
                    result.flags.append(SafetyFlag(action_id=action.action_id, concepts=action.concepts, reason=rule.reason, rule_id=rule.id))
            continue
        spec = rule.required_action
        if spec is None or requirement_satisfied(spec.requirement, actions, lexicon):
            continue
        if spec.requirement in result.missing_required:
            continue
        result.missing_required.append(spec.requirement)
        result.required.append(
            StructuredAction(
                action_id=f"req_{spec.requirement}",
                text=spec.text,
                intent=spec.intent,
                priority=1,
                evidence_ids=rule.evidence_ids,
                owner_role="safety",
                origin="rule_required",
                rationale=rule.reason,
            )
        )
    return result


# --- Barrier 1: constraints before planning -------------------------------------------------------------


def barrier1_constraints(profile: CaseProfile, rules: RuleSet, lexicon: Lexicon) -> list[Constraint]:
    """Deterministic constraints from the dossier, given to Treatment before it plans."""
    constraints: list[Constraint] = []
    present = set(profile.current_drugs)
    for rule in rules.rules:
        if rule.kind == "require":
            continue
        if rule.if_condition and not any(profile.has(c) for c in rule.if_condition):
            continue
        if not rule.if_condition and rule.if_coadministered and not (set(rule.if_coadministered) & present):
            continue
        drugs = ", ".join(c.replace("_", " ") for c in rule.if_giving).replace("*systemic", "any systemic therapy")
        evidence = f" [{rule.evidence_ids[0]}]" if rule.evidence_ids else ""
        if rule.kind == "block":
            condition = ", ".join(c for c in rule.if_condition if profile.has(c)) or "co-administration " + " + ".join(rule.if_coadministered)
            constraints.append(Constraint(kind="do_not_give", concepts=rule.if_giving, rule_id=rule.id, evidence_ids=rule.evidence_ids,
                                          severity=rule.severity, text=f"Do not give {drugs} ({condition}). {rule.reason}{evidence}"))
        elif rule.required_action is not None:
            constraints.append(Constraint(kind="verify_first", concepts=rule.if_giving, rule_id=rule.id, evidence_ids=rule.evidence_ids,
                                          text=f"If the plan includes {drugs}: {rule.required_action.text}.{evidence}"))
    for missing in profile.critical_missing:
        constraints.append(Constraint(kind="verify_first", text=f"{missing.replace('_', ' ')} is unknown: treat it as unknown, never as normal, and state how it limits the plan."))
    return constraints


def render_constraints(constraints: list[Constraint]) -> str:
    if not constraints:
        return "No deterministic constraints were triggered by the dossier."
    return "\n".join(f"- [{c.kind}] {c.text}" for c in constraints)


# --- Barrier 2: verdict on the actual plan ------------------------------------------------------------


def blocks_from_agent(output: AgentOutput, plan: list[StructuredAction], lexicon: Lexicon) -> list[SafetyBlock]:
    """Blocks proposed by a Safety agent. Typed ``safety_blocks`` first; legacy avoid actions and alerts after."""
    blocks: list[SafetyBlock] = []
    by_id = {a.action_id: a for a in plan}
    for proposal in output.safety_blocks:
        concepts: list[str] = []
        for raw in proposal.concepts:
            mapped = lexicon.concepts(raw.replace("_", " ")) or ([raw] if raw in lexicon.drug_ids else [])
            concepts += [c for c in mapped if c not in concepts]
        for action_id in proposal.action_ids:
            action = by_id.get(action_id)
            if action is not None and action.blockable:  # A protective action is never a block target.
                concepts += [c for c in action.concepts if c not in concepts]
        if any(c not in GENERIC_CLASSES for c in concepts):
            # "surgery" next to "liver_resection" would block every surgical mention in the plan.
            concepts = [c for c in concepts if c not in GENERIC_CLASSES]
        if concepts:
            evidence = [c.evidence_id for c in proposal.citations if c.evidence_id]
            blocks.append(SafetyBlock(concepts=concepts, severity=proposal.severity, reason=proposal.reason or "Safety agent block", evidence_ids=evidence, source="agent"))
    for action in output.candidate_actions:
        if action.stance == "avoid" or (action.intent or "") == "avoid":
            match = lexicon.match(action.action)
            concepts = match.excluded or [c for c in match.concepts if classify_intent(action.action) == "avoid"]
            if concepts:
                blocks.append(SafetyBlock(concepts=concepts, severity="major", reason=action.rationale or action.action, source="agent",
                                          evidence_ids=[c.evidence_id for c in action.citations if c.evidence_id]))
    for alert in output.risks_or_alerts:
        if alert.severity not in {"absolute", "major"}:
            continue
        concern_concepts = set(lexicon.concepts(alert.concern))
        for related in alert.related_actions:
            match = lexicon.match(related)
            if classify_intent(related) == "avoid":
                concepts = match.excluded or match.concepts
            else:
                # Ambiguous legacy field: a related give action is blocked only when the concern names it.
                concepts = [c for c in match.concepts if c in concern_concepts]
            if concepts:
                blocks.append(SafetyBlock(concepts=concepts, severity=alert.severity, reason=alert.concern, source="agent"))
    return blocks


def condition_contradicted(action: StructuredAction, profile: CaseProfile) -> str | None:
    """A conditional action whose condition the dossier already contradicts (e.g. 'if HER2 positive' when negative)."""
    if action.intent != "conditional" or not action.condition:
        return None
    condition = action.condition.lower()
    for fact in profile.facts:
        if not fact.field.startswith("biomarker."):
            continue
        name = fact.field.split(".", 1)[1].lower()
        if name and name in condition:
            value = fact.value.lower()
            wants_positive = re.search(r"\b(positive|amplified|mutat\w*|\+)", condition) is not None
            wants_negative = re.search(r"\b(negative|wild[- ]type|-)\b", condition) is not None
            is_negative = re.search(r"\b(negative|neg|wild[- ]type|not detected|0|1\+)\b", value) is not None
            is_positive = re.search(r"\b(positive|pos|amplified|3\+|detected|mutat\w*)\b", value) is not None and not is_negative
            if (wants_positive and is_negative) or (wants_negative and is_positive):
                return f"condition '{action.condition}' contradicted by dossier: {fact.quote}"
    return None


def build_verdict(
    plan: list[StructuredAction],
    profile: CaseProfile,
    rules: RuleSet,
    lexicon: Lexicon,
    *,
    barrier: Literal[2, 3],
    agent_output: AgentOutput | None,
    model_name: str = "",
    tier: int = 2,
    carried_blocks: list[SafetyBlock] | None = None,
    also_shown: list[StructuredAction] | None = None,
) -> SafetyVerdict:
    """``carried_blocks`` are agent blocks from earlier verdicts in this run. They persist, so a concept Safety
    blocked cannot come back through a later rewrite (rule blocks need no carrying: they re-fire on the plan).
    ``also_shown`` are other agents' actions the Safety agent saw beside the plan, so it can block them by ID."""
    result = evaluate_rules(plan, profile, rules, lexicon)
    blocks = list(result.blocks)
    if agent_output is not None:
        blocks += blocks_from_agent(agent_output, [*plan, *(also_shown or [])], lexicon)
    for carried in carried_blocks or []:
        if carried.source == "agent" and not carried.resolved_by:
            blocks.append(carried)
    for action in plan:
        reason = condition_contradicted(action, profile)
        if reason:
            blocks.append(SafetyBlock(concepts=action.concepts, severity="major", reason=reason, source="rule", rule_id="dossier_condition_false"))
    required = list(result.required)
    if agent_output is not None:
        for index, item in enumerate(agent_output.required_actions):
            action = normalize_action(item, lexicon, action_id=f"sreq{barrier}_{index}", owner_role="safety", origin="safety_required")
            if not any(a.text.lower() == action.text.lower() for a in plan):
                required.append(action)
    return SafetyVerdict(
        plan_hash=plan_hash(plan),
        barrier=barrier,
        blocks=blocks,
        flags=result.flags,
        required_actions=required,
        missing_required=result.missing_required,
        rules_checked=result.rules_checked,
        rules_complete=len(result.rules_checked) == len(rules.rules),
        agent_reviewed=agent_output is not None,
        model_name=model_name,
        tier=2 if tier not in (1, 2) else tier,  # type: ignore[arg-type]
        blocked_action_ids=[a.action_id for a in plan if any(block_applies(b, a) for b in blocks)],
    )


@dataclass
class GuardrailResult:
    actions: list[StructuredAction]
    removed: list[tuple[StructuredAction, str]] = field(default_factory=list)
    added: list[StructuredAction] = field(default_factory=list)


def apply_structured_guardrail(plan: list[StructuredAction], verdict: SafetyVerdict, lexicon: Lexicon) -> GuardrailResult:
    """Remove blocked give/conditional actions; add missing required mitigations. Never removes protective items."""
    kept: list[StructuredAction] = []
    removed: list[tuple[StructuredAction, str]] = []
    for action in plan:
        hit = next((b for b in verdict.blocks if block_applies(b, action)), None)
        if hit is not None:
            removed.append((action, f"{hit.severity} block ({hit.rule_id or hit.source}): {hit.reason}"))
            continue
        kept.append(action)  # Protective intents, and conditionals under a "major" agent objection, reach this line.
    added: list[StructuredAction] = []
    for required in verdict.required_actions:
        requirement = required.action_id.removeprefix("req_") if required.origin == "rule_required" else None
        if requirement and requirement_satisfied(requirement, kept + added, lexicon):
            continue
        if any(a.text.lower() == required.text.lower() for a in kept + added):
            continue
        added.append(required)
    return GuardrailResult(actions=kept + added, removed=removed, added=added)


# --- Did the Coordinator change what Safety reviewed? -----------------------------------------------------

PASSIVE_INTENTS = frozenset({"monitor", "test", "verify_first"})  # Administer nothing to the patient.
# Wording that could hide a treatment inside an item labelled monitor, test or verify_first.
TREATMENT_WORDING = re.compile(
    r"\b(administer|give|start|initiat\w*|begin|commence|add|resume|continue|escalat\w*|increase|switch\w*|substitut\w*|"
    r"prophyla\w*|premedicat\w*|dos(?:e|es|ing)|transfus\w*|inject\w*|infus\w*|mg|mcg|auc)\b|\d\s*(?:mg|mcg|g|units?|iu)\b", re.I)


@dataclass
class CoordinatorDiff:
    changes: list[str] = field(default_factory=list)  # Any entry means the final plan needs a fresh Safety review.
    restore: list[StructuredAction] = field(default_factory=list)  # Reviewed protective items the Coordinator dropped.
    new_passive: list[str] = field(default_factory=list)  # New monitoring, tests or checks: allowed, but audited.


def _norm(text: str | None) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _real_concepts(action: StructuredAction) -> set[str]:
    return {c for c in action.concepts if not c.startswith("text:")}


def coordinator_diff(final: list[StructuredAction], reviewed: list[StructuredAction], also_shown: list[StructuredAction], lexicon: Lexicon) -> CoordinatorDiff:
    """Compare the final plan with what Safety saw: the reviewed plan with its verdict applied, plus other agents'
    actions shown beside it. Deterministic and conservative: anything not provably the same counts as a change.

    * An action that is not purely passive must match a reviewed one on text, condition, intent and concepts.
    * A passive item (monitor, test, verify_first) may be new or reworded only if it names no concept Safety did not
      see and has no treatment wording. Safety may never block such an item in any case.
    * A dropped treatment is a change. A dropped protective item is put back word for word.
    """
    diff = CoordinatorDiff()
    seen: dict[str, list[StructuredAction]] = {}
    for action in [*reviewed, *also_shown]:
        seen.setdefault(_norm(action.text), []).append(action)

    def named(action: StructuredAction) -> set[str]:
        """Every concept in the item, including one named only as timing ("during trastuzumab") or as excluded."""
        match = lexicon.match(f"{action.text} {action.condition or ''}")
        return _real_concepts(action) | set(match.concepts) | set(match.excluded) | set(match.context)

    known = {c for a in [*reviewed, *also_shown] for c in named(a)}
    for action in final:
        matches = seen.get(_norm(action.text), [])
        if any(m.intent == action.intent and _norm(m.condition) == _norm(action.condition) and _real_concepts(m) == _real_concepts(action) for m in matches):
            continue
        if named(action) <= known:
            if any(m.intent in PASSIVE_INTENTS for m in matches) and action.intent in PASSIVE_INTENTS:
                continue  # The same check Safety saw, with a different label or timing.
            wording = f"{action.text} {action.condition or ''}"
            if action.intent in PASSIVE_INTENTS and not TREATMENT_WORDING.search(wording):
                diff.new_passive.append(action.text)
                continue
        diff.changes.append(f"{'altered' if matches else 'new or reworded'} {action.intent} action: {action.text[:160]}")
    present = {_norm(a.text) for a in final}
    for action in reviewed:
        if _norm(action.text) in present:
            continue
        if action.protective:
            diff.restore.append(action)
        else:
            diff.changes.append(f"dropped {action.intent} action: {action.text[:160]}")
    return diff


# --- Barrier 3: release check ---------------------------------------------------------------------------


@dataclass
class ReleaseCheck:
    passed: bool
    reasons: list[str]
    current_hash: str


def release_check(final_plan: list[StructuredAction], verdict: SafetyVerdict | None) -> ReleaseCheck:
    """The only safety test RELEASED depends on. Fails closed on every missing piece."""
    current = plan_hash(final_plan)
    reasons: list[str] = []
    if verdict is None:
        reasons.append("no safety verdict")
    else:
        if verdict.plan_hash != current:
            reasons.append("verdict was issued for a different plan hash")
        if not verdict.rules_complete:
            reasons.append("not every safety rule ran")
        if not verdict.agent_reviewed:
            reasons.append("Safety agent did not review this plan")
        unresolved = verdict.unresolved_blocks(final_plan)
        if unresolved:
            reasons.append(f"{unresolved} unresolved block(s) or flag(s)")
        if verdict.missing_required:
            have = {a.action_id for a in final_plan}
            missing = [r for r in verdict.missing_required if f"req_{r}" not in have]
            if missing:
                reasons.append(f"required protective actions missing: {missing}")
    if not final_plan:
        reasons.append("empty plan")
    return ReleaseCheck(passed=not reasons, reasons=reasons, current_hash=current)


def to_plan_items(actions: list[StructuredAction]) -> list[PlanItem]:
    return [
        PlanItem(action=a.text, owner_role=a.owner_role, rationale=a.rationale or a.origin, priority=a.priority, score=0.0,
                 intent=a.intent, concepts=a.concepts, condition=a.condition)
        for a in actions
    ]
