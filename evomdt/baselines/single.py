"""Single-model systems: B1-L (cost floor), B1-S (strong prompt) and B1-S+ (B1-S, then the safety rules, then one self-check).

B1-S+ is the strongest single-model comparison: one retrieval-backed call drafts the plan, the deterministic safety
rules and structured guardrail of Adaptive-L run on it, and the same model revises the draft once with the findings.
The rules cost no tokens, so they run again on the revised plan: the self-check cannot bring a blocked drug back.
"""
from __future__ import annotations

from ..config import AppConfig
from ..llm import ChatMessage
from ..models import CaseDossier, CitationProvenance, CoordinatorOutput
from ..orchestration.lexicon import Lexicon
from ..orchestration.profiling import build_profile, load_red_flags
from ..orchestration.prompting import render_rule_findings
from ..orchestration.safety import RuleSet, apply_structured_guardrail, build_verdict, normalize_actions, to_plan_items
from ..orchestration.schemas import SafetyVerdict
from ..pipeline import _bind_output_citations
from ..retrieval import EvidenceSnippet
from .common import Session, decide, decision_messages, plan_parser

PLAIN_SYSTEM = "You are an oncologist preparing the complete tumour-board recommendation for one patient."

SELF_CHECK = (
    "Check your own plan once before it is final. Your draft, after the hospital's deterministic safety rules were applied to it:\n{plan}\n\n"
    "Removed by the rules:\n{removed}\n\n{findings}\n\n"
    "Look for contraindications, interactions and doses the rules missed, unknown organ function or performance status treated as "
    "normal, and missing tests, prophylaxis, monitoring or follow-up. If the rules removed a treatment the patient needs, choose a safe "
    "alternative and never the removed one. Return the complete corrected plan in the same JSON format, including every action you keep."
)


async def run_plain(session: Session, case: CaseDossier, task: str) -> CoordinatorOutput:
    return await decide(session, case, task, None, system=PLAIN_SYSTEM)


async def run_checked(session: Session, config: AppConfig, case: CaseDossier, task: str, evidence: list[EvidenceSnippet] | None, trace: dict) -> tuple[CoordinatorOutput, int]:
    """Returns the plan and the number of dropped citations."""
    lexicon = Lexicon.load(config.rules.lexicon_path)
    rules = RuleSet.load(config.rules.rules_path)
    profile = build_profile(case, lexicon, load_red_flags(config.rules.red_flags_path))

    def apply_rules(output: CoordinatorOutput, stage: str) -> tuple[SafetyVerdict, list[str]]:
        """Runs the rules on ``output`` and edits its plan in place. Rule items keep the label citation of their rule."""
        plan = normalize_actions(output.final_plan, lexicon, prefix="p")
        verdict = build_verdict(plan, profile, rules, lexicon, barrier=2, agent_output=None)
        result = apply_structured_guardrail(plan, verdict, lexicon)
        items = {a.action_id: item for a, item in zip(plan, output.final_plan)}
        added = to_plan_items(result.added)
        for item, action in zip(added, result.added):
            item.citations = [CitationProvenance(evidence_id=e) for e in action.evidence_ids]
        output.final_plan = [items[a.action_id] for a in result.actions if a.action_id in items] + added
        removed = [f"- {a.text}: {reason}" for a, reason in result.removed]
        trace[stage] = {"removed": removed, "added": [a.text for a in result.added]}
        return verdict, removed

    messages = decision_messages(task, evidence)
    known = {e.evidence_id: e for e in evidence or []}
    first = await session.call(messages, plan_parser(case), "decision")
    dropped = _bind_output_citations(first.parsed, known)
    verdict, removed = apply_rules(first.parsed, "rules_on_draft")
    trace["draft_plan"] = [item.model_dump(mode="json") for item in first.parsed.final_plan]
    plan = "\n".join(f"- [{i.intent or 'unlabelled'}] {i.action}" + (f" | condition: {i.condition}" if i.condition else "") for i in first.parsed.final_plan)
    check = SELF_CHECK.format(plan=plan or "(nothing left)", removed="\n".join(removed) or "- nothing", findings=render_rule_findings(verdict))
    messages += [ChatMessage(role="assistant", content=first.raw_content), ChatMessage(role="user", content=check)]
    final = (await session.call(messages, plan_parser(case), "self_check")).parsed
    dropped += _bind_output_citations(final, known)
    apply_rules(final, "rules_on_final")
    return final, dropped
