"""The only path to RELEASED (blueprint Proposition 2).

``finalize`` is the single function that can return status RELEASED. It requires a Safety verdict on the
exact final plan hash, a passing release check, a passing gate, no fallback synthesis, and citations that all
resolve to the evidence ledger. Every other path ends HUMAN_REVIEW or DEFERRED.
"""
from __future__ import annotations

from .audit import plan_hash
from .safety import release_check
from .schemas import GateReport, RunOutcome, SafetyVerdict, StructuredAction


def finalize(
    *,
    run_id: str,
    case_id: str,
    plan: list[StructuredAction],
    verdict: SafetyVerdict | None,
    gate_passed: bool,
    fallback_used: bool = False,
    deferred_reason: str | None = None,
    human_review_reasons: list[str] | None = None,
    ledger_ids: set[str] | None = None,
    gate_reports: list[GateReport] | None = None,
    **extra,
) -> RunOutcome:
    reasons: list[str] = list(human_review_reasons or [])
    current = plan_hash(plan) if plan else None
    common = dict(run_id=run_id, case_id=case_id, plan=plan, plan_hash=current,
                  verdict_plan_hash=verdict.plan_hash if verdict else None, gate_reports=gate_reports or [],
                  fallback_used=fallback_used, **extra)

    if deferred_reason:
        return RunOutcome(status="DEFERRED", reasons=[deferred_reason, *reasons], **common)
    if fallback_used:
        reasons.append("deterministic fallback synthesis is never released (finding F14)")
    check = release_check(plan, verdict)
    reasons += check.reasons
    if not gate_passed:
        reasons.append("release gate did not pass")
    citations = sorted({e for a in plan for e in a.evidence_ids})
    if ledger_ids is not None:
        unresolved = [e for e in citations if e not in ledger_ids]
        if unresolved:
            reasons.append(f"citations not in the evidence ledger: {unresolved}")
    if reasons:
        return RunOutcome(status="HUMAN_REVIEW", reasons=list(dict.fromkeys(reasons)), citations=citations, **common)
    assert verdict is not None and verdict.plan_hash == current  # Guaranteed by release_check; kept as a tripwire.
    return RunOutcome(status="RELEASED", reasons=["all release conditions passed"], citations=citations, **common)
