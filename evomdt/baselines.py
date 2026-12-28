"""Comparison systems for oncology plan tasks: a strong single LLM call and two published multi-agent methods.

  B1-S       one call with everything a single prompt can be given: the dossier, the evidence all five EvoMDT roles
             would retrieve, the typed plan schema, and instructions covering every role plus a self-check
  MedAgents  Tang et al., "MedAgents: Large Language Models as Collaborators for Zero-shot Medical Reasoning",
             Findings of ACL 2024: domain experts -> analyses -> report -> vote and revise until consensus -> decision
  MDAgents   Kim et al., "MDAgents: An Adaptive Collaboration of LLMs for Medical Decision-Making", NeurIPS 2024:
             complexity check -> one clinician | an MDT that debates | several teams reporting to a decision maker

MedAgents and MDAgents are re-implementations of the published protocols, checked against the authors' code
(gersteinlab/MedAgents run.py and utils.py; mitmedialab/MDAgents utils.py). They are not the authors' code and must
be described that way. Both were written for multiple-choice questions. Adaptations, the same for both:
* The task is the case dossier and its question; steps that only analyse answer options are left out.
* Every step returns JSON, because the shared provider requests JSON output. Prompts are our own wording.
* The last step is the B1-S prompt plus the team's deliberation. Each method therefore ends with the same evidence and
  plan schema as B1-S, so a difference from B1-S comes from the collaboration, not from the inputs. Deliberation
  itself runs without retrieval, as published.
* No few-shot examples: the originals draw them from the multiple-choice training sets.
None of these systems has our deterministic rules, guardrail or release gate: every output counts as released.
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Callable

from .config import AppConfig, BaselinesConfig
from .llm import AttemptRecord, ChatMessage, attempt_tokens, parse_json_content
from .models import CaseDossier, CoordinatorOutput
from .normalization import normalize_coordinator_output_payload
from .orchestration.prompting import INTENTS_TEXT
from .pipeline import _bind_output_citations
from .prompts import EVIDENCE_RULES, NO_RAG_INSTRUCTIONS, case_prompt_payload
from .retrieval import EvidenceSnippet, KnowledgeBase, render_evidence, retrieve_for_role

METHODS = ("B1-S", "MedAgents", "MDAgents")
EVIDENCE_ROLES = ("diagnostic", "treatment", "safety", "monitoring")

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


class _Chat:
    """One agent with its own message history, as in both reference implementations."""

    def __init__(self, session: "_Session", system: str):
        self.session = session
        self.messages = [ChatMessage(role="system", content=system)]

    async def ask(self, prompt: str, parser: Callable[[Any], Any], step: str) -> Any:
        self.messages.append(ChatMessage(role="user", content=prompt))
        trace = await self.session.call(self.messages, parser, step)
        self.messages.append(ChatMessage(role="assistant", content=trace.raw_content))
        return trace.parsed


class _Session:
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


def _text(name: str) -> Callable[[Any], str]:
    def parse(payload: Any) -> str:
        value = payload.get(name) if isinstance(payload, dict) else None
        if value in (None, "", [], {}):
            raise ValueError(f"reply has no '{name}'")
        return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)

    return parse


def _choice(name: str, allowed: tuple[str, ...]) -> Callable[[Any], str]:
    def parse(payload: Any) -> str:
        value = _text(name)(payload).strip().lower()
        if value not in allowed:
            raise ValueError(f"'{name}' must be one of {allowed}, got '{value[:40]}'")
        return value

    return parse


def _experts(payload: Any, limit: int) -> list[dict[str, str]]:
    raw = payload.get("experts") if isinstance(payload, dict) else None
    experts = [
        {"role": str(item.get("role") or "").strip(), "expertise": str(item.get("expertise") or "").strip()}
        for item in raw or [] if isinstance(item, dict) and str(item.get("role") or "").strip()
    ][:limit]
    if not experts:
        raise ValueError("reply names no experts")
    return experts


def _teams(payload: Any, teams: int, members: int) -> list[dict]:
    raw = payload.get("teams") if isinstance(payload, dict) else None
    out = []
    for item in raw or []:
        if isinstance(item, dict):
            out.append({"goal": str(item.get("goal") or "clinical assessment"), "members": _experts({"experts": item.get("members")}, members)})
    if not out:
        raise ValueError("reply names no teams")
    return out[:teams]


def _messages(payload: Any, speaker: int, count: int) -> list[tuple[int, str]]:
    """Messages one expert sends in a debate turn. An empty list means the expert has nothing to add."""
    raw = payload.get("messages") if isinstance(payload, dict) else None
    if not isinstance(raw, list):
        raise ValueError("reply has no messages list")
    out = []
    for item in raw:
        if not isinstance(item, dict) or not str(item.get("message") or "").strip():
            continue
        try:
            target = int(item.get("to"))
        except (TypeError, ValueError):
            continue
        if 1 <= target <= count and target != speaker:
            out.append((target, str(item["message"]).strip()))
    return out


class BaselineSystem:
    def __init__(self, config: AppConfig, provider_factory: Callable[[str], Any], knowledge_base: KnowledgeBase | None = None):
        self.config = config
        self.settings: BaselinesConfig = config.baselines
        self.provider_factory = provider_factory
        self.knowledge_base = knowledge_base

    async def run_case(self, case: CaseDossier, method: str) -> dict:
        if method not in METHODS:
            raise ValueError(f"unknown baseline '{method}'")
        if case.task_type != "plan_eval":
            raise ValueError("comparison systems run oncology plan tasks only")
        started = time.perf_counter()
        session = _Session(self.provider_factory(self.config.tier2_key))
        task = json.dumps(case_prompt_payload(case), ensure_ascii=False, indent=1)
        evidence = await asyncio.to_thread(self._evidence, case)
        trace: dict[str, Any] = {}
        deliberation = None
        if method == "MedAgents":
            deliberation = await self._medagents(session, task, trace)
        elif method == "MDAgents":
            deliberation = await self._mdagents(session, task, trace)
        output = await self._decide(session, case, task, evidence, deliberation)
        dropped = _bind_output_citations(output, {e.evidence_id: e for e in evidence})
        return {
            "kind": "baseline", "method": method, "case_id": case.case_id, "final_answer": output.final_answer,
            "coordinator_decision": output.model_dump(mode="json"), "evidence_ids": [e.evidence_id for e in evidence],
            "dropped_citations": dropped, "trace": trace, "attempts": session.attempts, "llm_calls": session.calls,
            "total_tokens": sum(a["tokens"] for a in session.attempts), "settings": self.settings.model_dump(),
            "duration_seconds": round(time.perf_counter() - started, 3),
        }

    def _evidence(self, case: CaseDossier) -> list[EvidenceSnippet]:
        """The union of what the five-agent system retrieves for its four specialists."""
        if self.knowledge_base is None:
            return []
        hits = [h for role in EVIDENCE_ROLES for h in retrieve_for_role(self.knowledge_base, case, role, self.config.retrieval.top_k)]
        return list({h.evidence_id: h for h in hits}.values())

    async def _decide(self, session: _Session, case: CaseDossier, task: str, evidence: list[EvidenceSnippet], deliberation: str | None) -> CoordinatorOutput:
        parts = [f"Case:\n{task}"]
        if self.knowledge_base is not None:
            parts.append(f"Retrieved evidence:\n{render_evidence(evidence) or '(none found)'}")
        if deliberation is not None:
            parts.append(f"Your team's deliberation. Weigh it, then make the final decision yourself:\n{deliberation}")
        rules = EVIDENCE_RULES if self.knowledge_base is not None else NO_RAG_INSTRUCTIONS
        messages = [ChatMessage(role="system", content="\n\n".join([SINGLE_SYSTEM, PLAN_SCHEMA, rules])), ChatMessage(role="user", content="\n\n".join(parts))]

        def parse(payload: Any) -> CoordinatorOutput:
            output = CoordinatorOutput.model_validate(normalize_coordinator_output_payload(payload, case))
            if not output.final_plan or not output.final_answer.strip():
                raise ValueError("reply has no final_plan or final_answer")
            return output

        return (await session.call(messages, parse, "decision")).parsed

    # --- MedAgents --------------------------------------------------------------------------------------
    async def _medagents(self, session: _Session, task: str, trace: dict) -> str:
        n = self.settings.medagents_experts
        recruiter = _Chat(session, "You are a medical expert who sorts clinical scenarios into the relevant fields of medicine.")
        experts = await recruiter.ask(
            f"Case:\n{task}\n\nName the {n} medical fields most relevant to this case. Return JSON only: "
            '{"experts": [{"role": "<field>", "expertise": "<why it matters here>"}]}', lambda p: _experts(p, n), "domains")
        names = [e["role"] for e in experts]

        async def analyse(name: str) -> str:
            chat = _Chat(session, f"You are a medical expert in {name}.")
            return await chat.ask(f"Case:\n{task}\n\nFrom your field, interpret this case, point out what is most important or alarming, and say "
                                  'how it should be managed. Return JSON only: {"analysis": "<text>"}', _text("analysis"), "analysis")

        analyses = await asyncio.gather(*(analyse(name) for name in names))
        joined = "\n\n".join(f"[{name}]\n{text}" for name, text in zip(names, analyses))
        report = await _Chat(session, "You are a medical decision maker who combines reports from several domain experts.").ask(
            f"Case:\n{task}\n\nExpert reports:\n{joined}\n\nExtract the key knowledge, then write one combined analysis with a management "
            'recommendation. Return JSON only: {"report": "<text>"}', _text("report"), "report")

        async def vote(name: str, current: str) -> tuple[str, str | None]:
            chat = _Chat(session, f"You are a medical expert in {name}.")
            answer = await chat.ask(f"Case:\n{task}\n\nMedical report:\n{current}\n\nDo you, as an expert in {name}, agree with this report? "
                                    'Return JSON only: {"vote": "yes" or "no"}', _choice("vote", ("yes", "no")), "vote")
            if answer == "yes":
                return answer, None
            return answer, await chat.ask('Propose the revisions this report needs. Return JSON only: {"revisions": "<text>"}', _text("revisions"), "advice")

        votes = []
        for _ in range(self.settings.medagents_vote_rounds):
            ballots = await asyncio.gather(*(vote(name, report) for name in names))
            votes.append({name: ballot for name, (ballot, _) in zip(names, ballots)})
            advice = "\n\n".join(f"[{name}]\n{text}" for name, (_, text) in zip(names, ballots) if text)
            if not advice:
                break
            report = await _Chat(session, "You are a medical decision maker who revises reports on expert advice.").ask(
                f"Case:\n{task}\n\nOriginal report:\n{report}\n\nAdvice from experts:\n{advice}\n\nRewrite the report to take the advice into "
                'account. Return JSON only: {"report": "<text>"}', _text("report"), "revision")
        trace.update(experts=experts, votes=votes, consensus=all(v == "yes" for v in votes[-1].values()) if votes else None, report=report)
        return report

    # --- MDAgents ---------------------------------------------------------------------------------------
    async def _mdagents(self, session: _Session, task: str, trace: dict) -> str | None:
        triage = _Chat(session, "You are a medical expert who makes the initial assessment and decides how complex a medical query is.")
        level = await triage.ask(
            f"Case:\n{task}\n\nHow complex is this case? basic: one clinician can answer it. intermediate: several experts should discuss it. "
            'advanced: several teams from different departments must work together. Return JSON only: {"complexity": "basic|intermediate|advanced"}',
            _choice("complexity", ("basic", "intermediate", "advanced")), "complexity")
        trace["complexity"] = level
        if level == "basic":
            return None  # One clinician answers: the decision step alone.
        return await (self._debate(session, task, trace) if level == "intermediate" else self._teams(session, task, trace))

    async def _debate(self, session: _Session, task: str, trace: dict) -> str:
        cfg = self.settings
        experts = await _Chat(session, "You are an experienced clinician who recruits experts with different backgrounds for a case discussion.").ask(
            f"Case:\n{task}\n\nRecruit {cfg.mdagents_experts} experts with different specialties. Return JSON only: "
            '{"experts": [{"role": "<specialty>", "expertise": "<what they do>"}]}', lambda p: _experts(p, cfg.mdagents_experts), "recruit")
        roster = "\n".join(f"{i}. {e['role']} - {e['expertise']}" for i, e in enumerate(experts, 1))
        chats = [_Chat(session, f"You are a {e['role']}. {e['expertise']} You work with other medical experts in a team.") for e in experts]

        async def answer(chat: _Chat, prompt: str, step: str) -> str:
            return await chat.ask(f'{prompt} Return JSON only: {{"answer": "<your recommendation>"}}', _text("answer"), step)

        opinions = list(await asyncio.gather(*(answer(c, f"Case:\n{task}\n\nGive your management recommendation.", "opinion") for c in chats)))
        log = []
        for round_no in range(1, cfg.mdagents_rounds + 1):
            inbox = {i: "\n".join(f"Expert {j} ({experts[j - 1]['role']}): {o}" for j, o in enumerate(opinions, 1) if j != i) for i in range(1, len(chats) + 1)}
            sent_in_round = 0
            for turn in range(1, cfg.mdagents_turns + 1):
                # The reference code asks three questions here (speak? to whom? what?); this is the same choice in one call.
                sent = await asyncio.gather(*(
                    chat.ask(f"Messages from your team:\n{inbox[i] or '(none)'}\n\nTeam:\n{roster}\n\nYou are expert {i}. If you want to convince a "
                             'colleague of something, write to them with a short reason; otherwise send nothing. Return JSON only: '
                             '{"messages": [{"to": <expert number>, "message": "<text>"}]}', lambda p, i=i: _messages(p, i, len(chats)), "debate")
                    for i, chat in enumerate(chats, 1)))
                posts = [(i, to, text) for i, items in enumerate(sent, 1) for to, text in items]
                if not posts:
                    break
                sent_in_round += len(posts)
                log += [{"round": round_no, "turn": turn, "from": i, "to": to, "message": text} for i, to, text in posts]
                inbox = {k: "\n".join(f"Expert {i} ({experts[i - 1]['role']}): {text}" for i, to, text in posts if to == k) for k in inbox}
            if not sent_in_round:
                break
            opinions = list(await asyncio.gather(*(answer(c, "After this discussion, give your final management recommendation for the case.", "final_opinion") for c in chats)))
        trace.update(experts=experts, debate=log, opinions=opinions)
        return "\n\n".join(f"[{e['role']}]\n{o}" for e, o in zip(experts, opinions))

    async def _teams(self, session: _Session, task: str, trace: dict) -> str:
        cfg = self.settings
        teams = await _Chat(session, "You are an experienced clinician who organizes multidisciplinary teams for complex cases.").ask(
            f"Case:\n{task}\n\nOrganize {cfg.mdagents_teams} teams of {cfg.mdagents_team_size} clinicians. The first is the initial assessment team "
            "and the last is the final review and decision team. List each team's lead first. Return JSON only: "
            '{"teams": [{"goal": "<team name and purpose>", "members": [{"role": "<specialty>", "expertise": "<what they do>"}]}]}',
            lambda p: _teams(p, cfg.mdagents_teams, cfg.mdagents_team_size), "recruit_teams")

        async def work(team: dict, earlier: str) -> str:
            lead, *assistants = team["members"]
            chat = _Chat(session, f"You are a {lead['role']}. {lead['expertise']} You lead a medical team. Its goal: {team['goal']}.")
            context = f"Case:\n{task}" + (f"\n\nReports from earlier teams:\n{earlier}" if earlier else "")
            findings = ""
            if assistants:
                names = ", ".join(a["role"] for a in assistants)
                request = await chat.ask(f"{context}\n\nYour assistants: {names}. State briefly what each should investigate. "
                                         'Return JSON only: {"request": "<text>"}', _text("request"), "delegate")
                results = await asyncio.gather(*(
                    _Chat(session, f"You are a {a['role']}. {a['expertise']} You assist a medical team. Its goal: {team['goal']}.").ask(
                        f'{context}\n\nYour lead asks:\n{request}\n\nReturn your findings. Return JSON only: {{"findings": "<text>"}}', _text("findings"), "investigate")
                    for a in assistants))
                findings = "\n\n".join(f"[{a['role']}]\n{r}" for a, r in zip(assistants, results))
            prompt = f"Findings from your assistants:\n{findings}" if findings else context
            return await chat.ask(f'{prompt}\n\nWrite your team\'s report with a management recommendation. Return JSON only: {{"report": "<text>"}}', _text("report"), "team_report")

        reports: list[str] = []
        for team in teams:  # In order: each team reads the reports written before it.
            reports.append(await work(team, "\n\n".join(reports)))
        trace.update(teams=teams)
        return "\n\n".join(f"[{t['goal']}]\n{r}" for t, r in zip(teams, reports))
