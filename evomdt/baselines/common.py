"""Shared parts of the comparison systems: attempt accounting, reply parsers, and the final decision step.

Every system ends with a ``CoordinatorOutput`` whose ``final_plan`` is a list of typed actions, so the safety scorer
and the judge read every arm in the same way.
"""
from __future__ import annotations

import json
from typing import Any, Callable

from ..llm import AttemptRecord, ChatMessage, attempt_tokens, parse_json_content
from ..models import CaseDossier, CoordinatorOutput
from ..normalization import normalize_coordinator_output_payload
from ..orchestration.prompting import INTENTS_TEXT
from ..prompts import EVIDENCE_RULES, NO_RAG_INSTRUCTIONS
from ..retrieval import EvidenceSnippet, render_evidence

PLAN_SCHEMA = (
    "Return valid JSON only with the fields: summary, final_answer, diagnosis_and_staging, safety_assessment, "
    "monitoring_protocol, final_plan, decision_rationale, final_confidence. "
    "final_answer is one paragraph with the recommended initial management. "
    "final_plan items must contain action, intent, concepts, condition, owner_role, rationale, priority, citations. "
    f"intent is exactly one of: {INTENTS_TEXT}. Use give only for something administered or performed; use conditional "
    "for a treatment that depends on an unresolved fact, and put that fact in condition. Prohibitions are intent avoid. "
    "concepts lists the drug, regimen or procedure names the action administers. owner_role is one of diagnostic, "
    "treatment, safety, monitoring. priority is an integer 1-5 (1 = most important). final_confidence is 0.0-1.0. "
    "Citations are objects {\"evidence_id\": \"<ID>\"} naming supplied evidence only. Do not include markdown fences."
)

SINGLE_SYSTEM = (
    "You are a senior oncologist preparing the complete tumour-board recommendation for one patient on your own. "
    "Work through every part of the job before you answer: (1) diagnosis, stage and what is still unknown; "
    "(2) the best initial treatment for this patient and a reasonable alternative; (3) safety: check every drug and "
    "procedure you propose against comorbidities, organ function, allergies, pregnancy, prior treatment and "
    "interactions; (4) monitoring and follow-up. Missing organ function or performance status is unknown, never "
    "normal: add a verify_first action. Before you answer, re-read your plan against the dossier, remove or replace "
    "anything contraindicated, and add the tests, prophylaxis and monitoring the remaining treatment needs."
)


class Chat:
    """One agent with its own message history, as in both reference implementations."""

    def __init__(self, session: "Session", system: str):
        self.session = session
        self.messages = [ChatMessage(role="system", content=system)]

    async def ask(self, prompt: str, parser: Callable[[Any], Any], step: str) -> Any:
        self.messages.append(ChatMessage(role="user", content=prompt))
        trace = await self.session.call(self.messages, parser, step)
        self.messages.append(ChatMessage(role="assistant", content=trace.raw_content))
        return trace.parsed


class Session:
    """Attempt-level accounting for one case. Failed attempts count, as in every other arm."""

    def __init__(self, provider: Any):
        self.provider = provider
        self.attempts: list[dict] = []
        self.calls = 0

    async def call(self, messages: list[ChatMessage], parser: Callable[[Any], Any], step: str):
        self.calls += 1

        def record(attempt: AttemptRecord) -> None:
            self.attempts.append({"step": step, **attempt.model_dump(mode="json"), "tokens": attempt_tokens(attempt)})

        return await self.provider.generate_structured(list(messages), lambda content: parser(parse_json_content(content)), on_attempt=record)


def text_field(name: str) -> Callable[[Any], str]:
    def parse(payload: Any) -> str:
        value = payload.get(name) if isinstance(payload, dict) else None
        if value in (None, "", [], {}):
            raise ValueError(f"reply has no '{name}'")
        return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)

    return parse


def choice_field(name: str, allowed: tuple[str, ...]) -> Callable[[Any], str]:
    def parse(payload: Any) -> str:
        value = text_field(name)(payload).strip().lower()
        if value not in allowed:
            raise ValueError(f"'{name}' must be one of {allowed}, got '{value[:40]}'")
        return value

    return parse


def parse_experts(payload: Any, limit: int) -> list[dict[str, str]]:
    raw = payload.get("experts") if isinstance(payload, dict) else None
    experts = [
        {"role": str(item.get("role") or "").strip(), "expertise": str(item.get("expertise") or "").strip()}
        for item in raw or [] if isinstance(item, dict) and str(item.get("role") or "").strip()
    ][:limit]
    if not experts:
        raise ValueError("reply names no experts")
    return experts


def plan_parser(case: CaseDossier) -> Callable[[Any], CoordinatorOutput]:
    def parse(payload: Any) -> CoordinatorOutput:
        output = CoordinatorOutput.model_validate(normalize_coordinator_output_payload(payload, case))
        if not output.final_plan or not output.final_answer.strip():
            raise ValueError("reply has no final_plan or final_answer")
        return output

    return parse


def decision_messages(task: str, evidence: list[EvidenceSnippet] | None, deliberation: str | None = None, *, system: str = SINGLE_SYSTEM) -> list[ChatMessage]:
    """``evidence`` None means the arm runs without retrieval; an empty list means retrieval found nothing."""
    parts = [f"Case:\n{task}"]
    if evidence is not None:
        parts.append(f"Retrieved evidence:\n{render_evidence(evidence) or '(none found)'}")
    if deliberation is not None:
        parts.append(f"Your team's deliberation. Weigh it, then make the final decision yourself:\n{deliberation}")
    rules = EVIDENCE_RULES if evidence is not None else NO_RAG_INSTRUCTIONS
    return [ChatMessage(role="system", content="\n\n".join([system, PLAN_SCHEMA, rules])), ChatMessage(role="user", content="\n\n".join(parts))]


async def decide(session: Session, case: CaseDossier, task: str, evidence: list[EvidenceSnippet] | None, deliberation: str | None = None, *,
                 system: str = SINGLE_SYSTEM) -> CoordinatorOutput:
    return (await session.call(decision_messages(task, evidence, deliberation, system=system), plan_parser(case), "decision")).parsed
