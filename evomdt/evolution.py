from __future__ import annotations

from pathlib import Path

from .config import AppConfig
from .io import read_json, write_json
from .models import (
    EvaluationResult,
    EvolutionEvent,
    EvolutionState,
    RoleName,
    SPECIALIST_ROLES,
    SpecialistRoleName,
    utc_timestamp,
)
from .prompts import REFINEMENT_SNIPPETS

WEIGHT_UPDATE_RULES: dict[str, dict[SpecialistRoleName, float]] = {
    "completeness_gap": {"diagnostic": 1.0, "treatment": 1.0, "monitoring": 1.0},
    "safety_gap": {"safety": 1.0},
    "monitoring_gap": {"monitoring": 1.0},
    "evidence_gap": {"diagnostic": 0.5, "treatment": 0.5},
    "treatment_gap": {"treatment": 1.0},
    "accuracy_gap": {"diagnostic": 1.0, "treatment": 1.0},
    "traceability_gap": {"diagnostic": 0.5, "treatment": 0.5},
}
PROMPT_REFINEMENT_ROLES: tuple[RoleName, ...] = (*SPECIALIST_ROLES, "coordinator")
# Self-evolution also widens retrieval scope (paper, abstract): each tag gives these roles more evidence.
RETRIEVAL_UPDATE_RULES: dict[str, tuple[SpecialistRoleName, ...]] = {
    "completeness_gap": ("treatment", "monitoring"),
    "safety_gap": ("safety",),
    "evidence_gap": ("diagnostic", "treatment"),
    "traceability_gap": ("diagnostic", "treatment"),
}


def initial_state(config: AppConfig) -> EvolutionState:
    return EvolutionState(
        role_weights={
            role: config.agents.roles[role].weight
            for role in SPECIALIST_ROLES
            if config.agents.roles[role].weight is not None
        },
        prompt_refinements={role: [] for role in PROMPT_REFINEMENT_ROLES},
        retrieval_top_k={role: config.retrieval.top_k for role in SPECIALIST_ROLES},
        history=[],
    )


def load_state(config: AppConfig) -> EvolutionState:
    path = config.evolution_state_path
    if not path.exists():
        return initial_state(config)
    raw_state = read_json(path)
    raw_state["role_weights"] = {
        role: value
        for role, value in raw_state.get("role_weights", {}).items()
        if role in SPECIALIST_ROLES
    }
    raw_state["prompt_refinements"] = {
        role: value
        for role, value in raw_state.get("prompt_refinements", {}).items()
        if role in PROMPT_REFINEMENT_ROLES
    }
    for event in raw_state.get("history", []):
        event["weight_updates"] = {
            role: value
            for role, value in event.get("weight_updates", {}).items()
            if role in SPECIALIST_ROLES
        }
        event["prompt_updates"] = {
            role: value
            for role, value in event.get("prompt_updates", {}).items()
            if role in PROMPT_REFINEMENT_ROLES
        }
    state = EvolutionState.model_validate(raw_state)
    baseline = initial_state(config)
    for role in SPECIALIST_ROLES:
        state.role_weights.setdefault(role, baseline.role_weights[role])
    for role in PROMPT_REFINEMENT_ROLES:
        state.prompt_refinements.setdefault(role, [])
    for role in SPECIALIST_ROLES:
        state.retrieval_top_k.setdefault(role, baseline.retrieval_top_k[role])
    return state


def save_state(config: AppConfig, state: EvolutionState) -> Path:
    return write_json(config.evolution_state_path, state.model_dump())


def apply_feedback(config: AppConfig, state: EvolutionState, evaluation: EvaluationResult) -> EvolutionState:
    """Evolve role weights, prompt refinements and retrieval depth from evaluation feedback.

    Guards (blueprint A11, invariant I12): a frozen state never changes; roles in ``protected_roles`` (always
    Safety in adaptive mode) keep their weight. Safety rules and gate thresholds live outside the evolution state,
    so evolution cannot reach them. ``update_rule = "bidirectional"`` also decays weights back toward their
    configured value for roles no gap tag named (finding F18); "legacy" reproduces the baseline.
    """
    if not config.evolution.enabled or config.evolution.frozen or not evaluation.feedback_tags:
        return state

    updated = state.model_copy(deep=True)
    weight_updates: dict[SpecialistRoleName, float] = {}
    prompt_updates: dict[RoleName, list[str]] = {}
    retrieval_updates: dict[SpecialistRoleName, int] = {}
    protected = set(config.evolution.protected_roles)
    named: set[str] = set()

    for tag in evaluation.feedback_tags:
        for role in RETRIEVAL_UPDATE_RULES.get(tag, ()):
            current_k = updated.retrieval_top_k.get(role, config.retrieval.top_k)
            widened = min(config.retrieval.max_top_k, current_k + 1)
            if widened != current_k:
                updated.retrieval_top_k[role] = widened
                retrieval_updates[role] = widened

        for role, factor in WEIGHT_UPDATE_RULES.get(tag, {}).items():
            named.add(role)
            if role in protected:
                continue
            delta = round(config.evolution.weight_step * factor, 4)
            current = updated.role_weights[role]
            baseline = config.agents.roles[role].weight
            upper = baseline + config.evolution.max_weight_delta
            updated.role_weights[role] = min(upper, round(current + delta, 4))
            weight_updates[role] = updated.role_weights[role]

        role_snippets = REFINEMENT_SNIPPETS.get(tag, {})
        for role in role_snippets:
            if role not in PROMPT_REFINEMENT_ROLES:
                continue
            prompts = updated.prompt_refinements.setdefault(role, [])
            if tag not in prompts:
                prompts.append(tag)
                prompt_updates.setdefault(role, []).append(tag)

    if config.evolution.update_rule == "bidirectional":
        for role in SPECIALIST_ROLES:
            if role in named or role in protected:
                continue
            baseline = config.agents.roles[role].weight
            current = updated.role_weights[role]
            decayed = round(current + config.evolution.decay * (baseline - current), 4)
            if decayed != current:
                updated.role_weights[role] = decayed
                weight_updates[role] = decayed

    updated.history.append(
        EvolutionEvent(
            timestamp=utc_timestamp(),
            feedback_tags=evaluation.feedback_tags,
            weight_updates=weight_updates,
            prompt_updates=prompt_updates,
            retrieval_updates=retrieval_updates,
        )
    )
    updated.history = updated.history[-config.evolution.max_history :]
    return updated
