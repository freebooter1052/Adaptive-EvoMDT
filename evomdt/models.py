from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

RoleName = Literal["diagnostic", "treatment", "safety", "monitoring", "coordinator"]
SpecialistRoleName = Literal["diagnostic", "treatment", "safety", "monitoring"]
TaskType = Literal["plan_eval", "generation", "mcq"]
Severity = Literal["absolute", "major", "moderate", "minor", "info"]
Stance = Literal["recommend", "consider", "avoid", "monitor"]
SourceType = Literal["guideline", "literature", "drug_label", "dossier", "other"]
ConflictType = Literal["semantic", "risk", "implementation"]
# Structured action intents (blueprint A8, extended to the nine in the project brief). Only "give" and
# "conditional" administer something, so only they can ever be blocked; the rest are protective.
ActionIntent = Literal[
    "give", "conditional", "avoid", "hold", "verify_first", "monitor", "test", "prophylaxis", "mitigate"
]
AttemptStatus = Literal["ok", "truncated", "parse_error", "rate_limited", "timeout", "error"]
SPECIALIST_ROLES: tuple[SpecialistRoleName, ...] = ("diagnostic", "treatment", "safety", "monitoring")


class AttemptRecord(BaseModel):
    """One request to a provider (finding F10). Tokens are None only when the provider returned no usage."""

    attempt: int
    model_name: str
    status: AttemptStatus
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    queue_seconds: float = 0.0  # Waiting for a request slot (pacer) before the request was sent.
    service_seconds: float = 0.0  # From sending the request to receiving the reply or the error.
    finish_reason: str | None = None
    max_tokens: int | None = None
    error: str | None = None
    cache_hit: bool = False


class PatientContext(BaseModel):
    age: int | None = None
    sex: str | None = None
    performance_status: str | None = None
    summary: str | None = None


class Lesion(BaseModel):
    site: str
    size_cm: float | None = None
    description: str | None = None
    stage_context: str | None = None


class Biomarker(BaseModel):
    name: str
    value: str


class CitationProvenance(BaseModel):
    evidence_id: str | None = None
    source_id: str | None = None
    anchor: str | None = None
    version: str | None = None
    evidence_grade: str | None = None
    year: int | None = None
    source_type: SourceType | None = None


class CaseDossier(BaseModel):
    case_id: str
    domain: str = "oncology"
    cancer_type: str | None = None
    task_type: TaskType = "plan_eval"
    patient_context: PatientContext = Field(default_factory=PatientContext)
    stage: str | None = None
    stage_system: str | None = None
    pathology_summary: str | None = None
    lesions: list[Lesion] = Field(default_factory=list)
    biomarkers: list[Biomarker] = Field(default_factory=list)
    organ_function: dict[str, str] = Field(default_factory=dict)
    comorbidities: list[str] = Field(default_factory=list)
    prior_treatments: list[str] = Field(default_factory=list)
    line_of_therapy: str | None = None
    treatment_intent: str | None = None
    preferences: list[str] = Field(default_factory=list)
    missing_data: list[str] = Field(default_factory=list)
    monitoring_context: dict[str, str] = Field(default_factory=dict)
    question: str
    options: list[str] | None = None
    reference_answer: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class SupportingFact(BaseModel):
    field_path: str
    value: str
    note: str
    citations: list[CitationProvenance] = Field(default_factory=list)


class ActionRecommendation(BaseModel):
    action: str
    stance: Stance
    rationale: str
    priority: int = Field(default=3, ge=1, le=5)
    citations: list[CitationProvenance] = Field(default_factory=list)
    # Structured fields (adaptive path). None on baseline runs and old artifacts.
    intent: ActionIntent | None = None
    concepts: list[str] = Field(default_factory=list)
    condition: str | None = None


class RiskAlert(BaseModel):
    severity: Severity
    concern: str
    mitigation: str
    related_actions: list[str] = Field(default_factory=list)


class SafetyBlockProposal(BaseModel):
    """A plan-aware Safety agent's request to block concepts from being given. Code decides what it removes."""

    concepts: list[str] = Field(default_factory=list)
    severity: Literal["absolute", "major"] = "major"
    reason: str = ""
    action_ids: list[str] = Field(default_factory=list)
    citations: list[CitationProvenance] = Field(default_factory=list)


class AgentOutput(BaseModel):
    role: SpecialistRoleName
    summary: str
    structured_findings: list[str] = Field(default_factory=list)
    candidate_actions: list[ActionRecommendation] = Field(default_factory=list)
    risks_or_alerts: list[RiskAlert] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    supporting_facts: list[SupportingFact] = Field(default_factory=list)
    answer_candidate: str = ""
    # Plan-aware Safety review only (adaptive path).
    safety_blocks: list[SafetyBlockProposal] = Field(default_factory=list)
    required_actions: list[ActionRecommendation] = Field(default_factory=list)


class PlanItem(BaseModel):
    action: str
    owner_role: RoleName
    rationale: str
    priority: int
    score: float
    citations: list[CitationProvenance] = Field(default_factory=list)
    intent: ActionIntent | None = None
    concepts: list[str] = Field(default_factory=list)
    condition: str | None = None


class ConflictRecord(BaseModel):
    action: str
    recommenders: list[RoleName] = Field(default_factory=list)
    objectors: list[RoleName] = Field(default_factory=list)
    severity: Severity
    conflict_type: ConflictType = "semantic"
    outcome: Literal["accepted", "rejected", "flagged"]
    rationale: str
    severity_score: float | None = None


class CoordinatorOutput(BaseModel):
    role: Literal["coordinator"] = "coordinator"
    summary: str
    final_answer: str = ""
    diagnosis_and_staging: str = ""
    safety_assessment: str = ""
    monitoring_protocol: str = ""
    final_plan: list[PlanItem] = Field(default_factory=list)
    accepted_actions: list[str] = Field(default_factory=list)
    rejected_actions: list[str] = Field(default_factory=list)
    conflicts: list[ConflictRecord] = Field(default_factory=list)
    decision_rationale: str
    audit_trace: list[str] = Field(default_factory=list)
    final_confidence: float = Field(ge=0.0, le=1.0)
    supporting_facts: list[SupportingFact] = Field(default_factory=list)


class CoordinatorDecision(BaseModel):
    final_plan: list[PlanItem] = Field(default_factory=list)
    final_answer: str
    diagnosis_and_staging: str = ""
    safety_assessment: str = ""
    monitoring_protocol: str = ""
    consensus: dict[str, Any] = Field(default_factory=dict)
    accepted_actions: list[str] = Field(default_factory=list)
    rejected_actions: list[str] = Field(default_factory=list)
    conflicts: list[ConflictRecord] = Field(default_factory=list)
    role_weights: dict[SpecialistRoleName, float]
    decision_rationale: str
    audit_trace: list[str] = Field(default_factory=list)
    response_text: str
    final_confidence: float = Field(ge=0.0, le=1.0)
    # True when the deterministic fallback wrote this decision (finding F14). Never releasable in adaptive mode.
    fallback_used: bool = False


class EvaluationResult(BaseModel):
    metrics: dict[str, float | None] = Field(default_factory=dict)
    dimension_scores: dict[str, float] = Field(default_factory=dict)
    feedback_tags: list[str] = Field(default_factory=list)
    summary: str


class EvolutionEvent(BaseModel):
    timestamp: str
    feedback_tags: list[str]
    weight_updates: dict[SpecialistRoleName, float] = Field(default_factory=dict)
    prompt_updates: dict[RoleName, list[str]] = Field(default_factory=dict)
    retrieval_updates: dict[SpecialistRoleName, int] = Field(default_factory=dict)


class EvolutionState(BaseModel):
    role_weights: dict[SpecialistRoleName, float]
    prompt_refinements: dict[RoleName, list[str]]
    retrieval_top_k: dict[SpecialistRoleName, int] = Field(default_factory=dict)
    history: list[EvolutionEvent] = Field(default_factory=list)


class AgentExecutionTrace(BaseModel):
    role: RoleName
    model_name: str
    raw_content: str
    usage: dict[str, Any] = Field(default_factory=dict)
    parsed_output: AgentOutput | CoordinatorOutput
    retrieved_evidence_ids: list[str] = Field(default_factory=list)
    dropped_citations: int = 0
    # Every provider attempt for this call, failures included (findings F10, F12). Empty on old artifacts.
    attempts: list[AttemptRecord] = Field(default_factory=list)
    wall_seconds: float | None = None


class CaseRunResult(BaseModel):
    run_id: str
    case: CaseDossier
    agent_traces: list[AgentExecutionTrace]
    coordinator_decision: CoordinatorDecision
    evaluation: EvaluationResult | None = None
    duration_seconds: float
    artifacts_dir: str


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
