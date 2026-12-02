"""A3: minimum safe team. Run the cheapest team that still meets every clinical need (gap G1).

minimise sum(cost(a) * x_a) subject to x_a = 1 for mandatory roles and need(a, profile) => x_a = 1.
With four specialists there are at most sixteen subsets, so direct enumeration is enough (no ILP, no bandit:
exploring on patients' plans would mean deliberately trying weaker teams).
"""
from __future__ import annotations

from itertools import combinations

from .schemas import CaseProfile, RoutingScore, TeamDecision

SPECIALISTS = ("diagnostic", "treatment", "safety", "monitoring")
# Relative cost, from the measured median tokens per role (blueprint Figure 2). Only the ordering matters here.
ROLE_COST = {"diagnostic": 1.0, "treatment": 1.2, "safety": 1.1, "monitoring": 1.0}


def need_flags(profile: CaseProfile, score: RoutingScore) -> dict[str, bool]:
    plan_task = profile.task_type == "plan_eval"
    topics = set(profile.question_topics)
    return {
        "plan_task": plan_task,
        "full_pathway": score.pathway == "full",
        "diagnostic_info_missing_or_conflicting": bool({"stage", "pathology"} & set(profile.critical_missing)) or bool(profile.conflicts),
        "question_diagnosis": "diagnosis" in topics,
        "question_management": "management" in topics,
        "question_follow_up": "follow_up" in topics,
    }


def mandatory_roles(needs: dict[str, bool]) -> set[str]:
    """Safety and Coordinator always (README invariant); Treatment always on plan tasks (amendment 1)."""
    roles = {"safety", "coordinator"}
    if needs["plan_task"]:
        roles.add("treatment")
    return roles


def needed_roles(needs: dict[str, bool]) -> dict[str, str]:
    """Role -> the need that requires it."""
    required: dict[str, str] = {}
    if needs["plan_task"]:
        if needs["full_pathway"]:
            required["diagnostic"] = "Full pathway"
        elif needs["diagnostic_info_missing_or_conflicting"]:
            required["diagnostic"] = "stage or pathology missing, or dossier data conflict"
        # A treatment plan without toxicity follow-up is clinically incomplete: downgrade Monitoring, never drop it.
        required["monitoring"] = "plan tasks need toxicity and response follow-up"
    else:
        if needs["question_diagnosis"]:
            required["diagnostic"] = "question concerns diagnosis or staging"
        if needs["question_management"]:
            required["treatment"] = "question concerns management"
        if needs["question_follow_up"]:
            required["monitoring"] = "question concerns follow-up"
    return required


def select_team(profile: CaseProfile, score: RoutingScore, *, mode: str = "adaptive", cascade: bool = False) -> TeamDecision:
    needs = need_flags(profile, score)
    mandatory = mandatory_roles(needs)
    if mode == "full":
        return TeamDecision(
            selected=[*SPECIALISTS, "coordinator"], needs=needs,
            reasons={role: "fixed full team (ablation or baseline arm)" for role in (*SPECIALISTS, "coordinator")},
        )
    required = needed_roles(needs)
    must = (mandatory | set(required)) - {"coordinator"}
    best: tuple[float, tuple[str, ...]] | None = None
    for size in range(len(SPECIALISTS) + 1):
        for subset in combinations(SPECIALISTS, size):
            if not must <= set(subset):
                continue
            cost = sum(ROLE_COST[r] for r in subset)
            if best is None or cost < best[0]:
                best = (cost, subset)
    assert best is not None  # The full set always satisfies the constraints.
    selected = [r for r in SPECIALISTS if r in best[1]] + ["coordinator"]
    reasons: dict[str, str] = {}
    for role in selected:
        reasons[role] = "mandatory role" if role in mandatory else required.get(role, "selected")
    skipped = {
        role: ("stage and pathology present, no conflict, not Full pathway" if role == "diagnostic" and needs["plan_task"] else "no need flagged for this question")
        for role in SPECIALISTS if role not in selected
    }
    tiers = {role: 2 for role in selected}
    if cascade and score.level == "low" and "monitoring" in selected and needs["plan_task"]:
        tiers["monitoring"] = 1  # Downgraded, not dropped (blueprint A3).
    return TeamDecision(selected=selected, skipped=skipped, reasons=reasons, tiers=tiers, needs=needs)
