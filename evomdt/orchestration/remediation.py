"""A10: failure-specific remediation ladder with targeted re-consultation (TRC).

Safety and evidence come first, because their remedies change the plan or its support and may resolve the
others. Each remedy is used at most once and rounds are capped, so the number of LLM calls is bounded by the
initial tasks plus a fixed maximum per remedy, and every remedy passes through the budget check.
"""
from __future__ import annotations

REMEDY: dict[str, list[str]] = {  # Order is the ladder. Each remedy is used at most once.
    "safety": ["rerun_safety_tier2", "replace_blocked_action"],
    "evidence": ["targeted_retrieval", "widen_source_types"],
    "agreement": ["targeted_reconsult"],
    "confidence": ["escalate_model", "add_agent"],
}
FAIL_PRIORITY = ["safety", "evidence", "agreement", "confidence"]
# LLM calls each remedy may add (support-check reruns included), used for the call-count bound in I10.
REMEDY_CALLS = {
    "rerun_safety_tier2": 1,
    "replace_blocked_action": 3,  # Treatment, Safety review, support check
    "targeted_retrieval": 1,
    "widen_source_types": 1,
    "targeted_reconsult": 3,  # At most the three non-Safety specialists
    "escalate_model": 2,
    "add_agent": 1,
}


def next_remedy(failed: list[str], used: set[str], round_no: int, max_rounds: int) -> str:
    """The next action for a failed gate. Terminates: ``used`` only grows and rounds are capped."""
    if not failed:
        return "release"
    if round_no >= max_rounds:
        return "human_review"
    for condition in FAIL_PRIORITY:
        if condition in failed:
            for action in REMEDY[condition]:
                if action not in used:
                    return action
            return "human_review"  # This condition has no remedies left.
    return "release"


def max_llm_calls(initial_llm_tasks: int, *, release_reviews: int = 2) -> int:
    """Upper bound on LLM calls in one run (each call may itself make several provider attempts)."""
    return initial_llm_tasks + sum(REMEDY_CALLS.values()) + release_reviews
