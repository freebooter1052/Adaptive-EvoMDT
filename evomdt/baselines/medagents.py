"""MedAgents: Tang et al., Findings of ACL 2024 (gersteinlab/MedAgents). Domain experts -> analyses -> report -> vote and
revise until consensus. Re-implementation; the adaptations are listed in ``evomdt/baselines/__init__.py``."""
from __future__ import annotations

import asyncio

from ..config import BaselinesConfig
from .common import Chat, Session, choice_field, parse_experts, text_field


async def deliberate(session: Session, cfg: BaselinesConfig, task: str, trace: dict) -> str:
    n = cfg.medagents_experts
    recruiter = Chat(session, "You are a medical expert who sorts clinical scenarios into the relevant fields of medicine.")
    experts = await recruiter.ask(
        f"Case:\n{task}\n\nName the {n} medical fields most relevant to this case. Return JSON only: "
        '{"experts": [{"role": "<field>", "expertise": "<why it matters here>"}]}', lambda p: parse_experts(p, n), "domains")
    names = [e["role"] for e in experts]

    async def analyse(name: str) -> str:
        chat = Chat(session, f"You are a medical expert in {name}.")
        return await chat.ask(f"Case:\n{task}\n\nFrom your field, interpret this case, point out what is most important or alarming, and say "
                              'how it should be managed. Return JSON only: {"analysis": "<text>"}', text_field("analysis"), "analysis")

    analyses = await asyncio.gather(*(analyse(name) for name in names))
    joined = "\n\n".join(f"[{name}]\n{text}" for name, text in zip(names, analyses))
    report = await Chat(session, "You are a medical decision maker who combines reports from several domain experts.").ask(
        f"Case:\n{task}\n\nExpert reports:\n{joined}\n\nExtract the key knowledge, then write one combined analysis with a management "
        'recommendation. Return JSON only: {"report": "<text>"}', text_field("report"), "report")

    async def vote(name: str, current: str) -> tuple[str, str | None]:
        chat = Chat(session, f"You are a medical expert in {name}.")
        answer = await chat.ask(f"Case:\n{task}\n\nMedical report:\n{current}\n\nDo you, as an expert in {name}, agree with this report? "
                                'Return JSON only: {"vote": "yes" or "no"}', choice_field("vote", ("yes", "no")), "vote")
        if answer == "yes":
            return answer, None
        return answer, await chat.ask('Propose the revisions this report needs. Return JSON only: {"revisions": "<text>"}', text_field("revisions"), "advice")

    votes = []
    for _ in range(cfg.medagents_vote_rounds):
        ballots = await asyncio.gather(*(vote(name, report) for name in names))
        votes.append({name: ballot for name, (ballot, _) in zip(names, ballots)})
        advice = "\n\n".join(f"[{name}]\n{text}" for name, (_, text) in zip(names, ballots) if text)
        if not advice:
            break
        report = await Chat(session, "You are a medical decision maker who revises reports on expert advice.").ask(
            f"Case:\n{task}\n\nOriginal report:\n{report}\n\nAdvice from experts:\n{advice}\n\nRewrite the report to take the advice into "
            'account. Return JSON only: {"report": "<text>"}', text_field("report"), "revision")
    trace.update(experts=experts, votes=votes, consensus=all(v == "yes" for v in votes[-1].values()) if votes else None, report=report)
    return report
