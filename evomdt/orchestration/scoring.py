"""A2: transparent complexity (C), risk (R) and uncertainty (U) scores, pathway choice and the risk ratchet.

Simple linear rules on purpose: 118 proxy labels cannot support a learned model, and every routing decision
must be explainable. Weights are the blueprint's starting values and are never tuned to judge scores.
Risk is a capped sum, so one serious factor is not diluted by several normal ones. During a run the risk level
and pathway can only rise (invariant I5).
"""
from __future__ import annotations

from ..config import ScoringConfig
from .schemas import PATHWAY_ORDER, RISK_ORDER, CaseProfile, Pathway, RiskLevel, RoutingScore


def score_case(profile: CaseProfile, cfg: ScoringConfig) -> RoutingScore:
    cw, rw, uw = cfg.complexity_weights, cfg.risk_weights, cfg.uncertainty_weights
    stage_absent = "stage" in profile.critical_missing
    complexity_parts = {
        "lesions": cw["lesions"] * min(profile.lesion_count, 4) / 4,
        "biomarkers": cw["biomarkers"] * min(profile.biomarker_count, 6) / 6,
        "prior_lines": cw["prior_lines"] * min(profile.prior_lines, 3) / 3,
        "comorbidities": cw["comorbidities"] * min(profile.comorbidity_count, 4) / 4,
        "stage_absent": cw["stage_absent"] * float(stage_absent),
    }
    risk_parts = {
        "risk_terms": rw["risk_terms"] * len(profile.risk_terms),
        "age_70_plus": rw["age_70_plus"] * float(profile.age is not None and profile.age >= 70),
        "comorbidities_3_plus": rw["comorbidities_3_plus"] * float(profile.comorbidity_count >= 3),
    }
    uncertainty_parts = {
        "critical_missing": uw["critical_missing"] * len(profile.critical_missing) / 4,
        "missing_items": uw["missing_items"] * min(len(profile.missing_items), 5) / 5,
    }
    complexity = min(1.0, sum(complexity_parts.values()))
    red_flags = [flag.flag for flag in profile.red_flags]
    risk = 1.0 if red_flags else min(1.0, sum(risk_parts.values()))
    uncertainty = min(1.0, sum(uncertainty_parts.values()))

    reasons: list[str] = []
    if red_flags:
        pathway: Pathway = "full"
        reasons.append(f"red flag(s) {red_flags} force the Full pathway")
    elif risk >= cfg.full_risk:
        pathway = "full"
        reasons.append(f"R={risk:.2f} >= {cfg.full_risk}")
    else:
        triggers = []
        if complexity >= cfg.standard_complexity:
            triggers.append(f"C={complexity:.2f} >= {cfg.standard_complexity}")
        if risk >= cfg.standard_risk:
            triggers.append(f"R={risk:.2f} >= {cfg.standard_risk}")
        if uncertainty >= cfg.standard_uncertainty:
            triggers.append(f"U={uncertainty:.2f} >= {cfg.standard_uncertainty}")
        if stage_absent or "pathology" in profile.critical_missing:
            triggers.append("Light rule needs stage and pathology; at least one is absent")
        pathway = "standard" if triggers else "light"
        reasons += triggers or ["no Standard trigger: Light pathway (a hypothesis under test, finding F9)"]
    if profile.conflicts:
        reasons.append(f"conflicting dossier data: {profile.conflicts}")

    level: RiskLevel = "high" if (red_flags or risk >= cfg.high_risk) else "medium" if risk >= cfg.medium_risk else "low"
    contributions = {f"C.{k}": round(v, 4) for k, v in complexity_parts.items()}
    contributions |= {f"R.{k}": round(v, 4) for k, v in risk_parts.items()}
    contributions |= {f"U.{k}": round(v, 4) for k, v in uncertainty_parts.items()}
    return RoutingScore(
        complexity=round(complexity, 4), risk=round(risk, 4), uncertainty=round(uncertainty, 4), level=level,
        pathway=pathway, contributions=contributions, reasons=reasons, red_flags=red_flags,
    )


class RiskRatchet:
    """Holds the run's risk level and pathway. ``raise_to`` only ever increases them (invariant I5)."""

    def __init__(self, score: RoutingScore):
        self.level: RiskLevel = score.level
        self.pathway: Pathway = score.pathway
        self.history: list[dict] = [{"level": self.level, "pathway": self.pathway, "reason": "intake score"}]

    def raise_to(self, level: RiskLevel | None = None, pathway: Pathway | None = None, reason: str = "") -> bool:
        changed = False
        if level is not None and RISK_ORDER[level] > RISK_ORDER[self.level]:
            self.level, changed = level, True
        if pathway is not None and PATHWAY_ORDER[pathway] > PATHWAY_ORDER[self.pathway]:
            self.pathway, changed = pathway, True
        if changed:
            self.history.append({"level": self.level, "pathway": self.pathway, "reason": reason})
        return changed

    def after_execution(self, *, absolute_blocks: int, major_alerts: int, polarity_conflict: bool, low_confidence: bool) -> bool:
        """Post-execution uncertainty from Safety alerts and disagreement (blueprint A2)."""
        if absolute_blocks:
            return self.raise_to("high", "full", f"{absolute_blocks} absolute safety block(s)")
        changed = False
        if major_alerts:
            changed |= self.raise_to("medium", reason=f"{major_alerts} major safety alert(s)")
        if polarity_conflict:
            changed |= self.raise_to("medium", reason="agents disagree on giving versus avoiding a concept")
        if low_confidence:
            changed |= self.raise_to("medium", reason="low specialist confidence")
        return changed
