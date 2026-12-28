"""Pydantic contracts for the adaptive path (blueprint A8 listing, extended where the brief asks for more)."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from ..models import ActionIntent, RoleName

RunStatus = Literal["RELEASED", "HUMAN_REVIEW", "DEFERRED"]
RiskLevel = Literal["low", "medium", "high"]
Pathway = Literal["light", "standard", "full"]
RISK_ORDER: dict[str, int] = {"low": 0, "medium": 1, "high": 2}
PATHWAY_ORDER: dict[str, int] = {"light": 0, "standard": 1, "full": 2}

# Only these intents administer something, so only they can ever be blocked (blueprint A8 rule 1).
BLOCKABLE_INTENTS: frozenset[str] = frozenset({"give", "conditional"})
PROTECTIVE_INTENTS: frozenset[str] = frozenset({"avoid", "hold", "verify_first", "monitor", "test", "prophylaxis", "mitigate"})


class ExtractedFact(BaseModel):
    field: str  # e.g. "organ_function.bilirubin" or "condition.pregnancy"
    value: str
    quote: str  # Verbatim substring of the dossier text; facts without one are discarded.
    source: Literal["structured", "lexicon", "llm"] = "structured"


class RedFlag(BaseModel):
    flag: str
    condition: str
    quote: str


class EvidenceNeed(BaseModel):
    need_id: str
    role: RoleName
    description: str
    query: str
    source_types: list[str] = Field(default_factory=list)
    weight: float = 1.0
    critical: bool = False
    concept: str | None = None


class CaseProfile(BaseModel):
    case_id: str
    cancer_type: str | None = None
    task_type: str = "plan_eval"
    age: int | None = None
    facts: list[ExtractedFact] = Field(default_factory=list)
    conditions: dict[str, str] = Field(default_factory=dict)  # condition -> supporting quote
    negated_conditions: dict[str, str] = Field(default_factory=dict)  # condition -> negating quote
    drugs_mentioned: list[str] = Field(default_factory=list)
    current_drugs: list[str] = Field(default_factory=list)  # Being taken now (concomitant), from the dossier.
    critical_missing: list[str] = Field(default_factory=list)  # stage, pathology, organ_function, performance_status
    missing_items: list[str] = Field(default_factory=list)
    conflicts: list[str] = Field(default_factory=list)
    red_flags: list[RedFlag] = Field(default_factory=list)
    risk_terms: list[str] = Field(default_factory=list)
    evidence_needs: list[EvidenceNeed] = Field(default_factory=list)
    lesion_count: int = 0
    biomarker_count: int = 0
    prior_lines: int = 0
    comorbidity_count: int = 0
    question_topics: list[str] = Field(default_factory=list)  # diagnosis, management, follow_up (MCQ routing)

    def has(self, condition: str) -> bool:
        return condition in self.conditions


class RoutingScore(BaseModel):
    complexity: float = Field(ge=0, le=1)
    risk: float = Field(ge=0, le=1)
    uncertainty: float = Field(ge=0, le=1)
    level: RiskLevel
    pathway: Pathway
    contributions: dict[str, float] = Field(default_factory=dict)  # Audit: why this score.
    reasons: list[str] = Field(default_factory=list)
    red_flags: list[str] = Field(default_factory=list)


class TeamDecision(BaseModel):
    selected: list[RoleName]
    skipped: dict[str, str] = Field(default_factory=dict)  # role -> reason
    reasons: dict[str, str] = Field(default_factory=dict)  # role -> why selected
    tiers: dict[str, int] = Field(default_factory=dict)  # role -> preferred tier
    needs: dict[str, bool] = Field(default_factory=dict)


class StructuredAction(BaseModel):
    action_id: str
    text: str
    intent: ActionIntent  # Only "give" and "conditional" can ever be blocked.
    concepts: list[str] = Field(default_factory=list)  # Normalized drug or procedure IDs.
    condition: str | None = None  # "if HER2 positive"; an unresolved condition stays visible.
    priority: int = Field(default=3, ge=1, le=5)
    evidence_ids: list[str] = Field(default_factory=list)
    owner_role: RoleName = "treatment"
    origin: Literal["agent", "safety_required", "rule_required", "coordinator"] = "agent"
    proposed_intent: str | None = None  # What the agent claimed, kept for audit when the validator overrode it.
    intent_note: str | None = None
    rationale: str = ""

    @property
    def blockable(self) -> bool:
        return self.intent in BLOCKABLE_INTENTS

    @property
    def protective(self) -> bool:
        return self.intent in PROTECTIVE_INTENTS


class SafetyBlock(BaseModel):
    concepts: list[str]  # What must not be given.
    severity: Literal["absolute", "major"]
    reason: str
    evidence_ids: list[str] = Field(default_factory=list)
    rule_id: str | None = None
    source: Literal["rule", "agent"] = "rule"
    resolved_by: str | None = None


class SafetyFlag(BaseModel):
    """A protective action that conflicts with a rule. It is never removed; it stays open for review."""

    action_id: str
    concepts: list[str]
    reason: str
    rule_id: str | None = None


class Constraint(BaseModel):
    """Barrier 1 output: what Treatment must respect before it plans."""

    kind: Literal["do_not_give", "verify_first", "require", "label_none"]
    concepts: list[str] = Field(default_factory=list)
    text: str
    rule_id: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    severity: str | None = None


def block_applies(block: "SafetyBlock", action: "StructuredAction") -> bool:
    """Whether a block removes (or counts against) an action. A plain give is blocked by any block on a concept it
    administers. A conditional action stays visible with its condition (blueprint A8) unless the block is a sourced
    rule (a label contraindication, or a condition the dossier already contradicts) or an absolute agent block:
    a "major" agent objection such as "verify liver reserve first" is what the condition already expresses."""
    if block.resolved_by or not set(block.concepts) & set(action.concepts):
        return False
    if action.intent == "give":
        return True
    return action.intent == "conditional" and (block.source == "rule" or block.severity == "absolute")


class SafetyVerdict(BaseModel):
    plan_hash: str  # Valid only for this exact plan. Any change invalidates it (invariant I3).
    # Set when this verdict was carried to the plan produced by applying this same verdict (its own blocks removed,
    # its own protective requirements added). Any other change still needs a fresh verdict.
    derived_from: str | None = None
    barrier: Literal[2, 3]
    blocks: list[SafetyBlock] = Field(default_factory=list)
    flags: list[SafetyFlag] = Field(default_factory=list)
    required_actions: list[StructuredAction] = Field(default_factory=list)  # Mitigations to add.
    missing_required: list[str] = Field(default_factory=list)  # Requirement IDs the plan does not yet meet.
    rules_checked: list[str] = Field(default_factory=list)
    rules_complete: bool = False
    agent_reviewed: bool = False
    model_name: str = ""
    tier: Literal[1, 2] = 2
    blocked_action_ids: list[str] = Field(default_factory=list)

    def unresolved_blocks(self, actions: list[StructuredAction]) -> int:
        """Blocks still violated by these actions, plus open flags. Zero means nothing is left to resolve."""
        violations = sum(1 for a in actions if any(block_applies(b, a) for b in self.blocks))
        return violations + len(self.flags)


class EvidenceRecord(BaseModel):
    evidence_id: str  # The KB's existing content-hash ID. Never rewritten.
    source_id: str
    source_type: str
    round: int
    trigger: Literal["initial", "need_gap", "plan_gap", "gate_remedy", "per_role"]
    query: str
    need_id: str | None = None
    rank: int
    dense_cosine: float | None  # Absolute score. The min-max hybrid score is not comparable across queries.
    hybrid_score: float | None = None
    rendered_chars: int = 0  # What the agent actually saw.
    text_chars: int = 0
    consumers: list[str] = Field(default_factory=list)


class SupportJudgement(BaseModel):
    action_id: str
    evidence_id: str
    verdict: Literal["supported", "partial", "unsupported"]
    method: Literal["llm", "lexical"]
    note: str = ""


class GateReport(BaseModel):
    round: int
    risk_level: RiskLevel
    confidence: float
    agreement: float
    polarity_conflict: bool
    evidence_coverage: float
    uncovered_critical_actions: int
    safety_current: bool  # Verdict hash equals the current plan hash.
    unresolved_blocks: int
    thresholds: dict[str, float] = Field(default_factory=dict)
    failed: list[str] = Field(default_factory=list)
    next_action: str = ""
    signals: dict[str, Any] = Field(default_factory=dict)


class RunOutcome(BaseModel):
    """The single result of an adaptive run. Exactly one status (invariant I10)."""

    run_id: str
    case_id: str
    status: RunStatus
    reasons: list[str] = Field(default_factory=list)
    plan: list[StructuredAction] = Field(default_factory=list)  # Released plan, or the withheld draft.
    plan_hash: str | None = None
    verdict_plan_hash: str | None = None
    final_answer: str = ""
    response_text: str = ""
    citations: list[str] = Field(default_factory=list)
    routing: RoutingScore | None = None
    team: TeamDecision | None = None
    gate_reports: list[GateReport] = Field(default_factory=list)
    rounds: int = 0
    llm_calls: int = 0
    total_tokens: int = 0
    hosted_tokens: int = 0
    wall_seconds: float = 0.0
    audit_path: str | None = None
    audit_head: str | None = None
    fallback_used: bool = False
