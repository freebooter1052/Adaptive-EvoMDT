"""A5: model-tier router with escalation, resource floors and privacy-aware payloads (gap G3).

Tier 1 is a local OpenAI-compatible endpoint (Ollama); Tier 2 is the configured hosted model. Tier 1 is used
only when ``orchestration.cascade`` is on, which stays off until the Tier 1 go/no-go pilot passes. Safety and
the Coordinator are never downgraded.

Privacy mode is data minimization, not de-identification: a rare presentation can identify someone by itself.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..config import AppConfig
from ..models import CaseDossier
from .resources import ResourceSample
from .schemas import CaseProfile

# role -> tier per risk level (blueprint A5 table). "pilot" means Tier 1 only if the pilot approved that role.
TIER_TABLE: dict[str, dict[str, int]] = {
    "profiler": {"low": 1, "medium": 1, "high": 2},
    "diagnostic": {"low": 1, "medium": 1, "high": 2},
    "monitoring": {"low": 1, "medium": 1, "high": 2},
    "support_check": {"low": 1, "medium": 1, "high": 2},
    "treatment": {"low": 2, "medium": 2, "high": 2},  # Tier 1 at low risk only if the pilot approves it.
    "safety": {"low": 2, "medium": 2, "high": 2},  # Never downgraded.
    "coordinator": {"low": 2, "medium": 2, "high": 2},  # Never downgraded.
}
NEVER_DOWNGRADE = frozenset({"safety", "coordinator"})


@dataclass
class Route:
    model_key: str
    tier: int
    reason: str


class TierRouter:
    def __init__(self, config: AppConfig, *, pilot_roles: set[str] | None = None):
        self.config = config
        self.tier2 = config.tier2_key
        self.tier1 = config.orchestration.tier1
        self.cascade = bool(config.orchestration.cascade and self.tier1)
        self.pilot_roles = pilot_roles or set()  # e.g. {"treatment"} if the pilot approved Tier 1 Treatment.
        self.escalated: set[str] = set()

    def route(self, role: str, risk_level: str, *, resources: ResourceSample | None = None) -> Route:
        if not self.cascade:
            return Route(self.tier2, 2, "Tier 2 only (cascade off until the Tier 1 pilot passes)")
        if role in NEVER_DOWNGRADE:
            return Route(self.tier2, 2, f"{role} is never downgraded")
        if role in self.escalated:
            return Route(self.tier2, 2, "escalated after a failed gate")
        wanted = TIER_TABLE.get(role, {}).get(risk_level, 2)
        if role == "treatment" and risk_level == "low" and "treatment" in self.pilot_roles:
            wanted = 1
        if wanted == 2:
            return Route(self.tier2, 2, f"{role} at {risk_level} risk uses Tier 2")
        budget = self.config.budget
        if resources is not None and not resources.meets(budget.ram_floor_mb, budget.vram_floor_mb):
            if self.config.orchestration.privacy_mode:
                return Route(self.tier1, 1, "resources below floor; privacy mode keeps the task local")
            return Route(self.tier2, 2, f"Tier 1 resources below floor ({resources.ram_free_mb} MB RAM, {resources.vram_free_mb} MB VRAM)")
        return Route(self.tier1, 1, f"{role} at {risk_level} risk uses Tier 1")

    def escalate(self, role: str) -> bool:
        """Move the role to Tier 2. False when it is already at the top (go to re-consult or human review)."""
        if role in self.escalated or not self.cascade or role in NEVER_DOWNGRADE:
            return False
        self.escalated.add(role)
        return True


FREE_TEXT_FIELDS = ("summary", "pathology_summary", "lesions", "preferences", "comorbidities", "prior_treatments", "monitoring_context", "missing_data")


def forbidden_texts(case: CaseDossier) -> list[str]:
    """Raw free-text values that must never reach Tier 2 in privacy mode (gateway canary list)."""
    values = [case.patient_context.summary or "", case.pathology_summary or ""]
    values += [lesion.description or "" for lesion in case.lesions]
    values += case.preferences + case.comorbidities + case.prior_treatments + case.missing_data
    values += list(case.monitoring_context.values())
    return [v for v in values if v and len(v.strip()) >= 12]


def privacy_payload(case: CaseDossier, profile: CaseProfile) -> dict:
    """Structured profile only: no free-text fields, age banded to a decade, conditions as normalized names."""
    age_band = f"{(profile.age // 10) * 10}s" if profile.age is not None else None
    ps = next((f.value for f in profile.facts if f.field == "performance_status"), None)
    payload = {
        "case_id": case.case_id,
        "task_type": case.task_type,
        "question": case.question,
        "cancer_type": case.cancer_type,
        "age_band": age_band,
        "sex": case.patient_context.sex,
        "performance_status_ecog": ps,
        "stage": case.stage,
        "stage_system": case.stage_system,
        "biomarkers": [{"name": b.name, "value": b.value} for b in case.biomarkers],
        "organ_function": case.organ_function,
        "conditions": sorted(c for c in profile.conditions if c != "organ_function_unknown"),
        "drugs_named_in_dossier": profile.drugs_mentioned,
        "prior_lines_of_therapy": profile.prior_lines,
        "line_of_therapy": case.line_of_therapy,
        "critical_missing": profile.critical_missing,
        "pathology_reported": bool(case.pathology_summary),
        "privacy_note": "Privacy mode: free-text fields withheld from the hosted model (data minimization, not de-identification).",
    }
    return {k: v for k, v in payload.items() if v not in (None, [], {}, "")}
